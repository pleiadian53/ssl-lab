"""Transformer backbones: the tiny trunk the JEPA uses, and a full, configurable ViT.

The module has two parts.

**The tiny trunk** (:class:`PatchEmbed`, :class:`TransformerBlock`, :class:`TinyViT`)
is what every JEPA in the repository runs on. It operates on token tensors
``(B, N, token_dim)`` plus integer position indices ``(B, N)``, and there is nothing
image-specific in it. The same trunk serves the context encoder, the EMA target
encoder, and (a shallow instance) the predictor.

**The full Vision Transformer** (:class:`ViTConfig`, :class:`VisionTransformer` and
its parts) is the standard image model of Dosovitskiy et al. (2021), with the options
later work added: a class token or mean pooling, learned or fixed sine-cosine
positions, register tokens (Darcet et al., 2024), stochastic depth and layer scale
(Touvron et al., 2021), and a token subset for masked training as in MAE and I-JEPA.
None of the pipelines use it; it is a reference implementation that shows what the
tiny trunk simplifies away. The tiny JEPA encoder is a special case of it: the
configuration

    ViTConfig(img_size=28, patch_size=7, in_chans=1, embed_dim=128, depth=4, n_heads=4,
              class_token=False, pool="mean", n_classes=0)

computes exactly what :class:`ssllab.models.encoder.JEPAEncoder` computes on MNIST,
once the weights are copied across (``tests/test_vit.py`` checks this).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """Linear projection of flattened token vectors into the model dim."""

    def __init__(self, token_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(token_dim, embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.proj(tokens)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block (MHSA + MLP) with residual connections."""

    def __init__(self, embed_dim: int, n_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio) # E.g. 128 * 4 = 512 for the default TinyViT config.
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(), # GELU is used instead of ReLU for smoother activation and better gradient flow.
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )
        # NOTE: Why GELU? See https://arxiv.org/abs/1606.08415 and https://arxiv.org/abs/2002.05202.
        #      The original ViT paper used GELU, and it has been shown to perform better than 
        #      ReLU in many transformer architectures. GELU provides a smoother activation function 
        #      that can help with gradient flow during training.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class TinyViT(nn.Module):
    """Stack of pre-norm transformer blocks with a learned positional table.

    Parameters
    ----------
    embed_dim, depth, n_heads, mlp_ratio:
        Standard transformer hyper-parameters.
    n_positions:
        Size of the learned positional-embedding table. Positions are gathered
        by index so that context/target *subsets* of tokens still receive the
        correct absolute position embedding.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        depth: int = 4,
        n_heads: int = 4,
        mlp_ratio: float = 4.0,
        n_positions: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.pos_embed = nn.Parameter(torch.zeros(1, n_positions, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, n_heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def pos_for(self, idx: torch.Tensor) -> torch.Tensor:
        """Gather positional embeddings for integer indices ``(B, N)`` -> ``(B, N, D)``."""
        # pos_embed: (1, P, D) -> expand to batch, then gather along position axis.
        b = idx.shape[0]
        pos = self.pos_embed.expand(b, -1, -1)
        index = idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
        return torch.gather(pos, 1, index)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the transformer over already-embedded, position-added tokens ``(B, N, D)``."""
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


# ---------------------------------------------------------------------------
# The full, configurable Vision Transformer
# ---------------------------------------------------------------------------
#
# Reading order: the configuration first, then the parts from the bottom up (patch
# embedding, positions, attention, MLP, the two regularizers, one block), then the
# model that assembles them, then the named sizes from the literature.


@dataclass
class ViTConfig:
    """Every setting of :class:`VisionTransformer`, with the ViT-Base/16 defaults.

    Image and patches
        ``img_size`` is the training resolution (an int for square images, or
        ``(height, width)``); ``patch_size`` is the side of one square patch and must
        divide both sides; ``in_chans`` is the number of color channels (3 for RGB,
        1 for MNIST). The image becomes ``(img_size / patch_size) ** 2`` tokens.

    Width and depth
        ``embed_dim`` is the width D, the number of values each token carries;
        ``depth`` is the number of transformer blocks; ``n_heads`` splits D into that
        many attention heads of ``D / n_heads`` values each; ``mlp_ratio`` sets the
        hidden width of each block's MLP to ``mlp_ratio * D``; ``qkv_bias`` adds a bias
        to the query, key and value projections (on in ViT, DeiT and MAE).

    Summary and output
        ``class_token`` prepends one learned token whose final state summarizes the
        image. ``pool`` says how the summary is read: ``"cls"`` takes the class token,
        ``"mean"`` averages the patch tokens (I-JEPA, MAE fine-tuning and our tiny
        encoder do this). ``n_registers`` adds extra learned tokens with no position
        and no output; they give attention somewhere to park global information,
        which removes the high-norm artifact tokens large ViTs otherwise develop.
        ``n_classes`` sizes the final linear head; 0 means no head, and the model
        returns the pooled features.

    Positions
        ``pos_embed`` is ``"learned"`` (a trainable table, as in ViT) or ``"sincos"``
        (a fixed 2D sine-cosine pattern, as in MAE and I-JEPA).

    Regularization
        ``drop_rate`` is dropout after the positions are added and before the head;
        ``attn_drop`` drops attention weights; ``proj_drop`` drops the outputs of the
        attention and MLP projections; ``drop_path_rate`` is stochastic depth, the
        chance of skipping a whole block's update for an example, rising linearly
        from 0 at the first block to this value at the last; ``layer_scale_init``,
        when set (for example 1e-5), multiplies each block's update by a learned
        per-channel scale that starts at that value, so a deep stack begins close to
        the identity.

    Kernel
        ``fused_attn`` uses PyTorch's fused attention kernel. ``False`` runs the
        written-out formula instead; the two agree to rounding error.
    """

    img_size: int | tuple[int, int] = 224
    patch_size: int = 16
    in_chans: int = 3
    embed_dim: int = 768
    depth: int = 12
    n_heads: int = 12
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    class_token: bool = True
    pool: str = "cls"
    n_registers: int = 0
    n_classes: int = 1000
    pos_embed: str = "learned"
    drop_rate: float = 0.0
    attn_drop: float = 0.0
    proj_drop: float = 0.0
    drop_path_rate: float = 0.0
    layer_scale_init: float | None = None
    fused_attn: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.img_size, int):
            self.img_size = (self.img_size, self.img_size)
        h, w = self.img_size
        if h % self.patch_size or w % self.patch_size:
            raise ValueError(f"image {h}x{w} is not divisible by patch_size {self.patch_size}")
        if self.embed_dim % self.n_heads:
            raise ValueError(f"embed_dim {self.embed_dim} is not divisible by n_heads {self.n_heads}")
        if self.pool not in ("cls", "mean"):
            raise ValueError(f"pool must be 'cls' or 'mean', got {self.pool!r}")
        if self.pool == "cls" and not self.class_token:
            raise ValueError("pool='cls' needs class_token=True")
        if self.pos_embed not in ("learned", "sincos"):
            raise ValueError(f"pos_embed must be 'learned' or 'sincos', got {self.pos_embed!r}")
        if self.pos_embed == "sincos" and self.embed_dim % 4:
            raise ValueError(f"sincos positions need embed_dim divisible by 4, got {self.embed_dim}")
        if self.n_registers < 0:
            raise ValueError(f"n_registers must be >= 0, got {self.n_registers}")

    @property
    def grid(self) -> tuple[int, int]:
        """Patches along the height and the width at the training resolution."""
        h, w = self.img_size
        return h // self.patch_size, w // self.patch_size


class ImagePatchEmbed(nn.Module):
    """Cut an image into patches and project each to ``embed_dim`` values, in one step.

    A convolution whose kernel and stride both equal the patch size visits each patch
    exactly once, without overlap, and applies the same linear map to every patch.
    That is the same computation as :func:`ssllab.data.mnist.patchify` followed by
    :class:`PatchEmbed`: the convolution weight of shape ``(D, C, p, p)`` is the
    linear weight of shape ``(D, C * p * p)`` folded back into patch shape.
    ``(B, C, H, W)`` becomes ``(B, H/p * W/p, D)``, patches in row-major order.
    """

    def __init__(self, patch_size: int, in_chans: int, embed_dim: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.proj(images)                     # (B, D, H/p, W/p)
        return x.flatten(2).transpose(1, 2)       # (B, H/p * W/p, D)


def sincos_pos_embed_2d(embed_dim: int, grid: tuple[int, int]) -> torch.Tensor:
    """Fixed 2D sine-cosine positions, ``(gh * gw, embed_dim)``, as in MAE and I-JEPA.

    Half of the values encode the row and half the column. Within each half, a
    coordinate ``t`` is written as ``sin(t * w_i)`` and ``cos(t * w_i)`` for
    frequencies ``w_i = 10000 ** (-i / (D/4))``, ``i = 0 .. D/4 - 1``, so nearby
    patches get similar vectors and a fixed offset in position is a fixed rotation
    of the code. Nothing is learned, and the pattern exists for any grid size.
    """
    if embed_dim % 4:
        raise ValueError(f"embed_dim must be divisible by 4, got {embed_dim}")
    gh, gw = grid
    quarter = embed_dim // 4
    omega = 1.0 / 10000 ** (torch.arange(quarter, dtype=torch.float64) / quarter)

    def encode(coord: torch.Tensor) -> torch.Tensor:          # (n,) -> (n, D/2)
        angles = coord[:, None] * omega[None, :]
        return torch.cat([angles.sin(), angles.cos()], dim=1)

    rows = torch.arange(gh, dtype=torch.float64).repeat_interleave(gw)   # 0,0,..,1,1,..
    cols = torch.arange(gw, dtype=torch.float64).repeat(gh)              # 0,1,..,0,1,..
    return torch.cat([encode(rows), encode(cols)], dim=1).float()


def resample_patch_pos_embed(pos: torch.Tensor, old_grid: tuple[int, int], new_grid: tuple[int, int]) -> torch.Tensor:
    """Stretch a learned ``(1, gh * gw, D)`` position table to a new grid (bicubic).

    This is how a ViT trained at one resolution is run or fine-tuned at another: the
    table is treated as a small ``D``-channel image of size ``gh x gw`` and resized.
    """
    if tuple(old_grid) == tuple(new_grid):
        return pos
    d = pos.shape[-1]
    img = pos.reshape(1, old_grid[0], old_grid[1], d).permute(0, 3, 1, 2)
    img = F.interpolate(img, size=new_grid, mode="bicubic", align_corners=False)
    return img.permute(0, 2, 3, 1).reshape(1, new_grid[0] * new_grid[1], d)


class Attention(nn.Module):
    """Multi-head self-attention, written out so each step is visible.

    For tokens ``x`` of shape ``(B, N, D)``:

    1. One linear layer makes three versions of every token, the query ``q``, key
       ``k`` and value ``v``, each split into ``n_heads`` heads of ``D / n_heads``.
    2. In each head, token i scores every token j by the dot product ``q_i . k_j``,
       divided by ``sqrt(head_dim)`` so the scores do not grow with width.
    3. A softmax over j turns each token's scores into weights that sum to 1.
    4. Token i's output is the weighted sum of the values ``v_j``.
    5. The heads are put side by side again and mixed by one more linear layer.

    ``nn.MultiheadAttention``, used by the tiny trunk, computes the same thing with the
    same packed weight layout.
    """

    def __init__(self, dim: int, n_heads: int, qkv_bias: bool = True, attn_drop: float = 0.0,
                 proj_drop: float = 0.0, fused: bool = True) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.fused = fused
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        # (B, N, 3D) -> (3, B, heads, N, head_dim): split into q/k/v, then into heads.
        qkv = self.qkv(x).reshape(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self.fused:
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)
        else:
            attn = (q * self.scale) @ k.transpose(-2, -1)     # (B, heads, N, N) scores
            attn = self.attn_drop(attn.softmax(dim=-1))       # each row sums to 1
            x = attn @ v                                      # (B, heads, N, head_dim)
        x = x.transpose(1, 2).reshape(b, n, d)                # heads side by side again
        return self.proj_drop(self.proj(x))


class Mlp(nn.Module):
    """The per-token feed-forward network: ``D -> hidden -> D`` with a GELU between."""

    def __init__(self, dim: int, hidden: int, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class DropPath(nn.Module):
    """Stochastic depth: during training, skip a block's update for some examples.

    With probability ``p`` an example's residual update is replaced by zero, so that
    example passes through the block unchanged; the surviving updates are divided by
    ``1 - p`` so the expected output is unchanged. At evaluation it does nothing. A
    deep network trained this way behaves like an ensemble of shallower ones.
    """

    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class LayerScale(nn.Module):
    """Multiply each channel by a learned factor that starts small (CaiT, DeiT III)."""

    def __init__(self, dim: int, init: float) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class ViTBlock(nn.Module):
    """One pre-norm transformer block with the optional ViT regularizers.

    ``x = x + DropPath(LayerScale(Attention(LayerNorm(x))))``, then the same with the
    MLP. With no layer scale and no drop path this is :class:`TransformerBlock`.
    """

    def __init__(self, dim: int, n_heads: int, mlp_ratio: float = 4.0, qkv_bias: bool = True,
                 attn_drop: float = 0.0, proj_drop: float = 0.0, drop_path: float = 0.0,
                 layer_scale_init: float | None = None, fused_attn: bool = True) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, n_heads, qkv_bias, attn_drop, proj_drop, fused_attn)
        self.ls1 = LayerScale(dim, layer_scale_init) if layer_scale_init else nn.Identity()
        self.drop_path1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), proj_drop)
        self.ls2 = LayerScale(dim, layer_scale_init) if layer_scale_init else nn.Identity()
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


class VisionTransformer(nn.Module):
    """The standard Vision Transformer, configured by :class:`ViTConfig`.

    The forward pass, for images ``(B, C, H, W)``:

    1. **Patches.** :class:`ImagePatchEmbed` turns the image into ``N`` patch tokens
       of width ``D``.
    2. **Positions.** Each patch token gets its position vector added. A learned
       table is resized if the image is not at the training resolution.
    3. **Subset (optional).** ``keep_idx`` keeps only some patch tokens, for masked
       training: the context encoder of I-JEPA and the encoder of MAE see only the
       visible patches. Positions are added *before* the subset is taken, so each
       kept patch still knows where it came from.
    4. **Prefix tokens.** The class token (with its own position) and the register
       tokens (with none) are placed in front: ``[cls, reg_1..reg_R, patches]``.
    5. **Blocks.** Dropout, then ``depth`` :class:`ViTBlock` layers, then a final
       LayerNorm. This is :meth:`forward_features`: one vector per token.
    6. **Summary and head.** :meth:`pool` reads one vector per image (the class token,
       or the mean of the patch tokens; registers never count), and the linear head
       maps it to class scores. This is :meth:`forward_head`.
    """

    def __init__(self, cfg: ViTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.embed_dim
        self.grid = cfg.grid
        self.n_patches = self.grid[0] * self.grid[1]
        self.n_prefix = int(cfg.class_token) + cfg.n_registers

        self.patch_embed = ImagePatchEmbed(cfg.patch_size, cfg.in_chans, d)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d)) if cfg.class_token else None
        self.reg_tokens = nn.Parameter(torch.zeros(1, cfg.n_registers, d)) if cfg.n_registers else None
        n_pos = self.n_patches + int(cfg.class_token)          # registers carry no position
        if cfg.pos_embed == "learned":
            self.pos_embed = nn.Parameter(torch.zeros(1, n_pos, d))
        else:
            fixed = sincos_pos_embed_2d(d, self.grid)
            if cfg.class_token:                                 # the class token sits at "no place"
                fixed = torch.cat([torch.zeros(1, d), fixed], dim=0)
            self.register_buffer("pos_embed", fixed.unsqueeze(0), persistent=False)
        self.pos_drop = nn.Dropout(cfg.drop_rate)

        rates = torch.linspace(0, cfg.drop_path_rate, cfg.depth).tolist()   # deeper blocks drop more
        self.blocks = nn.ModuleList([
            ViTBlock(d, cfg.n_heads, cfg.mlp_ratio, cfg.qkv_bias, cfg.attn_drop, cfg.proj_drop,
                     rates[i], cfg.layer_scale_init, cfg.fused_attn)
            for i in range(cfg.depth)
        ])
        self.norm = nn.LayerNorm(d)
        self.head_drop = nn.Dropout(cfg.drop_rate)
        self.head = nn.Linear(d, cfg.n_classes) if cfg.n_classes > 0 else nn.Identity()
        self._init_weights()

    def _init_weights(self) -> None:
        """Truncated normal (std 0.02) for weights and tokens, zero biases, unit norms."""
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        for p in (self.cls_token, self.reg_tokens):
            if p is not None:
                nn.init.trunc_normal_(p, std=0.02)
        if isinstance(self.pos_embed, nn.Parameter):
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _patch_pos(self, grid: tuple[int, int]) -> torch.Tensor:
        """Position vectors for the patch tokens on ``grid``, ``(1, gh * gw, D)``."""
        pos = self.pos_embed[:, int(self.cfg.class_token):]
        if tuple(grid) == tuple(self.grid):
            return pos
        if self.cfg.pos_embed == "sincos":
            return sincos_pos_embed_2d(self.cfg.embed_dim, grid).to(pos).unsqueeze(0)
        return resample_patch_pos_embed(pos, self.grid, grid)

    def forward_features(self, images: torch.Tensor, keep_idx: torch.Tensor | None = None) -> torch.Tensor:
        """Every token's final vector, ``(B, n_prefix + M, D)``.

        ``keep_idx`` is an optional ``(B, M)`` tensor of patch indices to keep (row-major
        over the patch grid); without it all ``N`` patches are kept.
        """
        b, _, h, w = images.shape
        p = self.cfg.patch_size
        if h % p or w % p:
            raise ValueError(f"image {h}x{w} is not divisible by patch_size {p}")
        x = self.patch_embed(images) + self._patch_pos((h // p, w // p))
        if keep_idx is not None:
            x = torch.gather(x, 1, keep_idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        prefix = []
        if self.cls_token is not None:
            prefix.append((self.cls_token + self.pos_embed[:, :1]).expand(b, -1, -1))
        if self.reg_tokens is not None:
            prefix.append(self.reg_tokens.expand(b, -1, -1))
        x = self.pos_drop(torch.cat([*prefix, x], dim=1))
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def pool(self, feats: torch.Tensor) -> torch.Tensor:
        """One vector per image ``(B, D)``: the class token, or the mean patch token."""
        if self.cfg.pool == "cls":
            return feats[:, 0]
        return feats[:, self.n_prefix:].mean(dim=1)

    def forward_head(self, feats: torch.Tensor, pre_logits: bool = False) -> torch.Tensor:
        """Pool, then the head. ``pre_logits=True`` stops after pooling."""
        x = self.pool(feats)
        return x if pre_logits else self.head(self.head_drop(x))

    def forward(self, images: torch.Tensor, keep_idx: torch.Tensor | None = None) -> torch.Tensor:
        """Class scores ``(B, n_classes)``, or pooled features ``(B, D)`` when ``n_classes == 0``."""
        return self.forward_head(self.forward_features(images, keep_idx))


# The standard sizes. Ti and S are from DeiT (Touvron et al., 2021); B, L and H from
# the original ViT. The patch size is part of the name (ViT-B/16 uses 16x16 patches);
# ViT-H is most often used with 14x14 patches. With a 1000-class head at 224x224,
# ViT-Ti/16 has about 5.7M parameters, S/16 22.1M, B/16 86.6M and L/16 304M; the tiny
# trunk above, at width 128 and depth 4, has about 0.8M.
VIT_PRESETS: dict[str, dict] = {
    "tiny": dict(embed_dim=192, depth=12, n_heads=3),
    "small": dict(embed_dim=384, depth=12, n_heads=6),
    "base": dict(embed_dim=768, depth=12, n_heads=12),
    "large": dict(embed_dim=1024, depth=24, n_heads=16),
    "huge": dict(embed_dim=1280, depth=32, n_heads=16, patch_size=14),
}


def vit_preset(name: str, **overrides) -> VisionTransformer:
    """Build a standard size, e.g. ``vit_preset("small", n_classes=10, drop_path_rate=0.1)``.

    Any :class:`ViTConfig` field can be overridden.
    """
    if name not in VIT_PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(VIT_PRESETS)}")
    return VisionTransformer(ViTConfig(**{**VIT_PRESETS[name], **overrides}))
