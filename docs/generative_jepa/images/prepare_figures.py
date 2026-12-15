"""Compute what the Generative JEPA figures show, and write it to figure_data.json next to this file.

- Digits: from the models of examples/generative_jepa (output/jepa_mnist/checkpoints: encoder, decoder, prior and
  class-conditioned prior; see run_pod_pipeline.sh) and MNIST, as small PNG strips in base64.
- Real and generated digits on one shared map, with the contours of a smoothed count of each.
- A flow in two dimensions, trained here on two crescents.
- Possible evenings of the simulated body in examples/digital_phenotyping/03_simulate_habits.py, with and without a walk.
- One planned morning, from output/digital_phenotyping/plan_a_morning.json (05_plan_a_morning.py).

Usage: python docs/generative_jepa/images/prepare_figures.py        # CPU, about two minutes
"""
import base64
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ssllab.checkpoint import load_jepa  # noqa: E402
from ssllab.data.mnist import get_mnist_dataloaders, patchify  # noqa: E402
from ssllab.generative.flow import VelocityMLP, cfm_loss  # noqa: E402
from ssllab.models.decoder import LatentDecoder  # noqa: E402


def strip(images: torch.Tensor) -> str:
    """Digits side by side as one grayscale PNG."""
    a = (images.reshape(len(images), 28, 28).clamp(0, 1).numpy() * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(np.concatenate(list(a), 1)).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


@torch.no_grad()
def digits() -> dict:
    torch.manual_seed(0)
    ck = ROOT / "output/jepa_mnist/checkpoints"
    jepa = load_jepa(ck / "encoder.pt", "cpu")
    d = torch.load(ck / "decoder.pt", map_location="cpu")
    decoder = LatentDecoder(latent_dim=d["latent_dim"])
    decoder.load_state_dict(d["state"])
    decoder.eval()
    train, test = get_mnist_dataloaders(1000, str(ROOT / "data"))
    xs, ys = map(torch.cat, zip(*test))
    xt, yt = map(torch.cat, zip(*[b for _, b in zip(range(20), train)]))
    embed = lambda x: torch.cat([jepa.embed(patchify(b)) for b in x.split(500)])  # noqa: E731
    zs, zt = embed(xs), embed(xt)
    print("linear probe", LogisticRegression(max_iter=2000).fit(zt.numpy(), yt.numpy()).score(zs.numpy(), ys.numpy()))
    out = {}

    # The map: positions of 2,000 held-out digits, with about 170 of them drawn.
    pos = TSNE(2, random_state=0, init="pca").fit_transform(zs[:2000].numpy())
    pos = (pos - pos.min(0)) / (pos.max(0) - pos.min(0))
    drawn = []
    for i in range(2000):
        if all(abs(pos[i, 0] - pos[j, 0]) > .034 or abs(pos[i, 1] - pos[j, 1]) > .062 for j in drawn):
            drawn.append(i)
    out["map"] = {"points": pos.round(4).tolist(), "labels": ys[:2000].tolist(), "drawn": drawn, "strip": strip(xs[drawn])}

    # Held-out digits and what the decoder makes of their latents.
    some = [int((ys == k).nonzero()[5]) for k in range(10)]
    out["decoded"] = {"real": strip(xs[some]), "decoded": strip(decoder.decode_images(zs[some]))}

    # New digits, the moments of their journey, and the closest training digit of each.
    p = torch.load(ck / "prior.pt", map_location="cpu")
    prior = VelocityMLP(data_dim=p["dim"], hidden=p["hidden"], n_layers=p["n_layers"])
    prior.load_state_dict(p["state"])
    prior.eval()
    z0 = torch.randn(10, p["dim"])
    z, stops = z0.clone(), {}
    for k in range(101):
        if k % 20 == 0:
            stops[k / 100] = strip(decoder.decode_images(z * p["std"] + p["mean"])[:5])
        if k < 100:
            z = z + 0.01 * prior(z, torch.full((10,), k / 100))
    new = decoder.decode_images(z * p["std"] + p["mean"]).reshape(10, -1)
    flat = torch.cat([x.reshape(len(x), -1) for x, _ in train])
    out["new"] = {"generated": strip(new), "closest": strip(flat[torch.cdist(new, flat).argmin(1)]), "journey": stops}

    # The same noise, steered to each class in turn.
    c = torch.load(ck / "prior_cond.pt", map_location="cpu")
    cond = VelocityMLP(data_dim=c["dim"], hidden=c["hidden"], n_layers=c["n_layers"], cond_dim=c["cond_dim"])
    cond.load_state_dict(c["state"])
    cond.eval()
    emb = nn.Embedding(c["n_classes"], c["cond_dim"])
    emb.load_state_dict(c["class_embed"])
    rows = []
    for s in range(4):
        z = torch.randn(1, c["dim"], generator=torch.Generator().manual_seed(s)).repeat(10, 1)
        e = emb(torch.arange(10))
        for k in range(100):
            z = z + 0.01 * cond(z, torch.full((10,), k / 100), e)
        rows.append(strip(decoder.decode_images(z * c["std"] + c["mean"])))
    out["steered"] = rows

    # A digit on its way to noise.
    x, eps = xs[some[7]].reshape(1, -1), torch.randn(1, 784)
    abar = torch.tensor([1.0, .9, .7, .45, .2, .05, 0.0])[:, None]
    out["noised"] = strip(abar.sqrt() * x + (1 - abar).sqrt() * eps * .5 + (1 - abar).sqrt() * .25)

    # Real and generated digits on one shared map, with a smoothed count of each: the data's hills and the model's.
    z = torch.randn(600, p["dim"], generator=torch.Generator().manual_seed(11))
    for k in range(100):
        z = z + 0.01 * prior(z, torch.full((600,), k / 100))
    made = z * p["std"] + p["mean"]
    pos = TSNE(2, random_state=1, init="pca").fit_transform(torch.cat([zs[:1500], made]).numpy())
    pos = (pos - pos.min(0)) / (pos.max(0) - pos.min(0))
    real, new = pos[:1500], pos[1500:]
    out["landscape"] = {"real_hills": hills(real), "made_hills": hills(new),
                        "real": real.round(4).tolist(), "made": new.round(4).tolist(),
                        "pile": spaced(real, 46), "drawn": spaced(new, 30)}
    out["landscape"]["pile_strip"] = strip(xs[out["landscape"]["pile"]])
    out["landscape"]["drawn_strip"] = strip(decoder.decode_images(made[out["landscape"]["drawn"]]))
    return out


def spaced(pos: np.ndarray, n: int) -> list[int]:
    """Up to ``n`` points, picked in order, that keep a thumbnail's width apart."""
    keep = []
    for i in range(len(pos)):
        if all(np.abs(pos[i] - pos[j]).max() > .085 for j in keep):
            keep.append(i)
        if len(keep) == n:
            break
    return keep


def hills(pos: np.ndarray, levels=(.95, .8, .65, .5, .35, .2)) -> list[list[list[list[float]]]]:
    """Contours of a smoothed count of points, at the heights that enclose 95%, 80%, ... and 20% of them."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(pos.T, bw_method=.12)
    gx, gy = np.meshgrid(np.linspace(-.05, 1.05, 160), np.linspace(-.05, 1.05, 160))
    dens = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    at_points = np.sort(kde(pos.T))
    heights = [float(at_points[int((1 - q) * len(at_points))]) for q in levels]
    cs = plt.contour(gx, gy, dens, levels=heights)
    out = [[seg.round(4).tolist() for seg in level if len(seg) > 4] for level in cs.allsegs]
    plt.close("all")
    return out


def flow_2d() -> dict:
    """Points on their way from noise to two crescents, at five moments."""
    torch.manual_seed(0)

    def crescents(n):
        a, up = np.pi * torch.rand(n), torch.rand(n) < .5
        x = torch.stack([torch.where(up, torch.cos(a), 1 - torch.cos(a)) - .5, torch.where(up, torch.sin(a), -torch.sin(a) + .4) - .2], 1)
        return 1.5 * x + .09 * torch.randn(n, 2)

    model = VelocityMLP(data_dim=2, hidden=128, n_layers=3)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(4000):
        loss = cfm_loss(model, crescents(512))
        opt.zero_grad()
        loss.backward()
        opt.step()
    z, stops = torch.randn(500, 2), []
    with torch.no_grad():
        for k in range(101):
            if k % 25 == 0:
                stops.append(z.numpy().round(3).tolist())
            if k < 100:
                z = z + .01 * model(z, torch.full((500,), k / 100))
    return {"stops": stops, "data": crescents(500).numpy().round(3).tolist()}


def evenings() -> dict:
    """The same supper 400 times, each with its own unlogged influences, without and with a walk."""
    spec = importlib.util.spec_from_file_location("simulate_habits", ROOT / "examples/digital_phenotyping/03_simulate_habits.py")
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    n, rows, at = 400, 60, 6
    push = sim.base.unlogged_push(n, np.random.default_rng(0))[:, :rows]
    grams, walk, units = (np.zeros((n, rows)) for _ in range(3))
    grams[:, at], units[:, at] = 70, .8 * 70 / sim.GRAMS_PER_UNIT
    out = {}
    for name in ("sit", "walk"):
        walk[:, at + 4:at + 10] = name == "walk"
        g = sim.run("coupled", grams, walk, units, first_row=19 * 12, push=push)[:, 1:, 2]
        out[name] = {"bands": np.percentile(g, [10, 25, 50, 75, 90], axis=0).round(1).tolist(), "lines": g[:12].round(1).tolist(),
                     "peaks": np.percentile(g.max(1), [10, 50, 90]).round(0).tolist()}
    return out


def morning() -> dict:
    r = json.loads((ROOT / "output/digital_phenotyping/plan_a_morning.json").read_text())
    mean = lambda rows, key: float(np.mean([x[key] for x in rows]))  # noqa: E731
    shown = r["shown"]
    return {"meal": r["meals"][shown], "usual": r["usual"]["curve"],
            "summary": {"usual": float(np.mean(r["usual"]["cost"])),
                        **{k: {"cost": mean(r[k], "cost"), "expected": mean(r[k], "expected"),
                               "plan": np.mean([x["plan"] for x in r[k]], 0).tolist()} for k in ("body", "varied", "exact")}},
            **{k: next({f: x[f] for f in ("plan", "curve", "believed", "rounds")} for x in r[k] if "curve" in x) for k in ("varied", "exact")}}


def main() -> None:
    (HERE / "figure_data.json").write_text(json.dumps({"digits": digits(), "flow": flow_2d(), "evenings": evenings(), "morning": morning()}) + "\n")


if __name__ == "__main__":
    main()
