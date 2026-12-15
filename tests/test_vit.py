"""Tests for the full Vision Transformer in ``ssllab.models.vit``.

Three kinds of check: the standard sizes have the parameter counts published for
them; the written-out pieces agree with the library ones they explain (fused versus
explicit attention, convolution versus patchify-then-linear); and the tiny JEPA
encoder is a special case of the full model once its weights are copied across.
"""

from __future__ import annotations

import pytest
import torch

from ssllab.data.mnist import patchify
from ssllab.models.encoder import JEPAEncoder
from ssllab.models.vit import (
    Attention,
    DropPath,
    ImagePatchEmbed,
    PatchEmbed,
    ViTConfig,
    VisionTransformer,
    resample_patch_pos_embed,
    sincos_pos_embed_2d,
    vit_preset,
)


def n_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


@pytest.mark.parametrize("name, expected", [("tiny", 5_717_416), ("small", 22_050_664), ("base", 86_567_656)])
def test_preset_parameter_counts_match_published(name, expected):
    # The counts of DeiT-Ti/16, DeiT-S/16 and ViT-B/16 with a 1000-class head at 224x224.
    assert n_params(vit_preset(name)) == expected


def test_shapes_through_the_model():
    cfg = ViTConfig(img_size=32, patch_size=8, in_chans=3, embed_dim=64, depth=2, n_heads=4,
                    n_registers=2, n_classes=10)
    vit = VisionTransformer(cfg).eval()
    x = torch.randn(5, 3, 32, 32)
    feats = vit.forward_features(x)
    assert feats.shape == (5, 1 + 2 + 16, 64)          # cls + 2 registers + 4x4 patches
    assert vit(x).shape == (5, 10)
    assert vit.forward_head(feats, pre_logits=True).shape == (5, 64)


def test_fused_and_written_out_attention_agree():
    torch.manual_seed(0)
    fused = Attention(48, 6, fused=True).eval()
    plain = Attention(48, 6, fused=False).eval()
    plain.load_state_dict(fused.state_dict())
    x = torch.randn(3, 11, 48)
    torch.testing.assert_close(fused(x), plain(x), atol=1e-5, rtol=1e-5)


def test_conv_patch_embed_equals_patchify_then_linear():
    torch.manual_seed(0)
    lin = PatchEmbed(49, 32)
    conv = ImagePatchEmbed(7, 1, 32)
    with torch.no_grad():
        conv.proj.weight.copy_(lin.proj.weight.view(32, 1, 7, 7))
        conv.proj.bias.copy_(lin.proj.bias)
    img = torch.randn(4, 1, 28, 28)
    torch.testing.assert_close(conv(img), lin(patchify(img)), atol=1e-5, rtol=1e-5)


def test_tiny_jepa_encoder_is_a_special_case():
    """Copy a JEPAEncoder's weights into the equivalent ViT: same outputs, token for token."""
    torch.manual_seed(0)
    enc = JEPAEncoder(token_dim=49, embed_dim=128, depth=4, n_heads=4, n_tokens=16).eval()
    vit = VisionTransformer(ViTConfig(img_size=28, patch_size=7, in_chans=1, embed_dim=128, depth=4,
                                      n_heads=4, class_token=False, pool="mean", n_classes=0)).eval()
    with torch.no_grad():
        vit.patch_embed.proj.weight.copy_(enc.patch_embed.proj.weight.view(128, 1, 7, 7))
        vit.patch_embed.proj.bias.copy_(enc.patch_embed.proj.bias)
        vit.pos_embed.copy_(enc.trunk.pos_embed)
        for src, dst in zip(enc.trunk.blocks, vit.blocks):
            dst.norm1.load_state_dict(src.norm1.state_dict())
            dst.norm2.load_state_dict(src.norm2.state_dict())
            dst.attn.qkv.weight.copy_(src.attn.in_proj_weight)     # q, k, v packed in the same order
            dst.attn.qkv.bias.copy_(src.attn.in_proj_bias)
            dst.attn.proj.load_state_dict(src.attn.out_proj.state_dict())
            dst.mlp.fc1.load_state_dict(src.mlp[0].state_dict())
            dst.mlp.fc2.load_state_dict(src.mlp[3].state_dict())
        vit.norm.load_state_dict(enc.trunk.norm.state_dict())

    img = torch.rand(6, 1, 28, 28)
    tokens = patchify(img)
    torch.testing.assert_close(vit.forward_features(img), enc(tokens), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(vit(img), enc.embed_pooled(tokens), atol=1e-5, rtol=1e-5)
    # The masked-training path: a subset of patches, positions kept.
    idx = torch.tensor([[0, 2, 5, 9, 15]]).expand(6, -1)
    torch.testing.assert_close(vit.forward_features(img, keep_idx=idx), enc(tokens, idx=idx),
                               atol=1e-5, rtol=1e-5)


def test_keep_idx_with_all_patches_is_the_full_pass():
    vit = VisionTransformer(ViTConfig(img_size=16, patch_size=4, embed_dim=32, depth=1, n_heads=2,
                                      n_classes=0)).eval()
    x = torch.randn(2, 3, 16, 16)
    idx = torch.arange(16).expand(2, -1)
    torch.testing.assert_close(vit.forward_features(x, keep_idx=idx), vit.forward_features(x))


def test_sincos_positions():
    pos = sincos_pos_embed_2d(64, (3, 5))
    assert pos.shape == (15, 64)
    # Patches in the same row share the row half; patches in the same column the column half.
    torch.testing.assert_close(pos[0, :32], pos[4, :32])
    torch.testing.assert_close(pos[0, 32:], pos[5, 32:])
    vit = VisionTransformer(ViTConfig(img_size=16, patch_size=4, embed_dim=32, depth=1, n_heads=2,
                                      pos_embed="sincos", n_classes=0))
    assert "pos_embed" not in dict(vit.named_parameters())     # fixed, not trained


@pytest.mark.parametrize("pos_embed", ["learned", "sincos"])
def test_runs_at_another_resolution(pos_embed):
    vit = VisionTransformer(ViTConfig(img_size=16, patch_size=4, embed_dim=32, depth=1, n_heads=2,
                                      pos_embed=pos_embed, n_classes=3)).eval()
    assert vit.forward_features(torch.randn(2, 3, 24, 20)).shape == (2, 1 + 6 * 5, 32)
    assert vit(torch.randn(2, 3, 24, 20)).shape == (2, 3)


def test_resample_is_identity_on_the_same_grid():
    pos = torch.randn(1, 12, 8)
    assert resample_patch_pos_embed(pos, (3, 4), (3, 4)) is pos
    assert resample_patch_pos_embed(pos, (3, 4), (6, 8)).shape == (1, 48, 8)


def test_drop_path_identity_at_eval_and_unbiased_in_training():
    dp = DropPath(0.3)
    x = torch.ones(20000, 4)
    dp.eval()
    assert torch.equal(dp(x), x)
    dp.train()
    y = dp(x)
    kept = y[:, 0][y[:, 0] != 0]
    torch.testing.assert_close(kept, torch.full_like(kept, 1 / 0.7))   # survivors scaled by 1/keep
    assert abs(y.mean().item() - 1.0) < 0.03
    assert torch.equal(y[:, 0], y[:, 1])                          # one decision per example


def test_layer_scale_and_drop_path_schedule():
    vit = VisionTransformer(ViTConfig(img_size=16, patch_size=4, embed_dim=32, depth=3, n_heads=2,
                                      drop_path_rate=0.2, layer_scale_init=1e-5, n_classes=0))
    assert [b.drop_path1.p for b in vit.blocks] == pytest.approx([0.0, 0.1, 0.2])
    assert torch.allclose(vit.blocks[0].ls1.gamma, torch.full((32,), 1e-5))


@pytest.mark.parametrize("bad", [
    dict(img_size=30, patch_size=16),
    dict(embed_dim=100, n_heads=12),
    dict(pool="cls", class_token=False),
    dict(pool="max"),
    dict(pos_embed="sincos", embed_dim=6, n_heads=2),
])
def test_config_rejects_inconsistent_settings(bad):
    with pytest.raises(ValueError):
        ViTConfig(**bad)
