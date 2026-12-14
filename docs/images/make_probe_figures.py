"""Draw the figures of chapter 9a in docs/experimental-method, on probes.

  one-encoder-many-heads.svg   the same cell vectors used to build with and to ask questions of. A drawing.
  two-readers.svg              how much a linear map and a trained decoder read from five encoders and from principal components
  probe-floors.svg             two probes on trained and untrained vectors

The scores of the second figure are copied from rounds 12 to 17 of the results ledger. Those of the third sit in
probe_figure_data.json; `--prepare` rebuilds that file from the output of
examples/perturbation_response/31_probe_floors.py.

Usage: python docs/images/make_probe_figures.py [--prepare]
"""
import argparse
import json

from make_readme_figures import HERE, ROOT, W, line, o, rect, save, text

DATA = HERE / "probe_figure_data.json"


def dot(x, y, cls, r=7.5):
    o.append(f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="{r}"/>')


def many_heads():
    rect(0, 0, W, 452, "surface", 12)
    text(24, 34, "One encoder, several heads", "ink", 20, 650, "start")
    rect(24, 52, 330, 384, "card", 10)
    text(44, 82, "Trained once, then kept fixed", "ink", 17, 650, "start")
    for dx, dy in ((-17, -13), (14, -17), (-14, 16), (17, 13), (0, 0)):
        o.append(f'<circle class="soft" cx="{78 + dx}" cy="{240 + dy}" r="13"/><circle class="old" cx="{78 + dx}" cy="{240 + dy}" r="5"/>')
    text(78, 296, "a cell", "ink2", 13.5)
    line(114, 240, 128, 240)
    o.append('<path class="linef" d="M138,240 l-11,-6 v12 Z"/>')
    o.append('<path class="soft" d="M142,186 L236,212 V268 L142,294 Z"/>')
    text(189, 245, "encoder", "ink", 15, 600)
    line(240, 240, 254, 240)
    o.append('<path class="linef" d="M264,240 l-11,-6 v12 Z"/>')
    for k, shade in enumerate((.9, .35, .6, .2, .75, .45, 1, .3)):
        rect(272, 184 + 14 * k, 26, 12, "curvef", 2, f'opacity="{shade}"')
    text(285, 316, "the cell's vector", "ink2", 13.5)
    text(285, 334, "256 numbers", "ink2", 13.5)
    groups = [("Build with it", "genbg", "gent", [
                  ("Transition and decoder", "What will the cells look like after switching on two genes?"),
                  ("Classifier", "Which cell type is this?")]),
              ("Diagnose it", "walk", "walkt", [
                  ("Linear map to expression", "How much of the cell's gene activity do the numbers hold?"),
                  ("Linear map to a label", "Do the numbers show which genes were switched on?")])]
    y = 52
    for title, box, ink, heads in groups:
        rect(424, y, 512, 186, "card", 10)
        text(444, y + 30, title, ink, 17, 650, "start")
        for k, (name, question) in enumerate(heads):
            top = y + 46 + 68 * k
            rect(444, top, 472, 58, box, 8, 'stroke-width="1.2"')
            text(460, top + 24, name, ink, 15, 650, "start")
            text(460, top + 45, question, "ink", 13.5, 400, "start")
            o.append(f'<path class="line" d="M300,240 C372,240 366,{top + 29} 432,{top + 29}" fill="none" stroke-width="2"/>'
                     f'<path class="linef" d="M442,{top + 29} l-11,-6 v12 Z"/>')
        y += 198
    save("one-encoder-many-heads.svg", 452,
         "A cell passes through one fixed encoder, which gives a vector of 256 numbers. Four heads read the same vector. Two build with it: a transition and "
         "decoder that generate cells after a perturbation, and a classifier of cell types. Two diagnose it: a linear map to expression, and a linear map to a label.")


def axis(x0, x1, lo, hi, ticks, top, bottom, label):
    def px(v): return x0 + (x1 - x0) * (v - lo) / (hi - lo)
    for v in ticks:
        line(px(v), top, px(v), bottom, "grid", 1)
        text(px(v), bottom + 20, f"{v:g}", "ink2", 13)
    text((x0 + x1) / 2, bottom + 42, label, "ink2", 13.5)
    return px


def two_readers():
    rows = [("Co-adapted, from random weights", .951, .961, "both read a lot"),
            ("Principal components", .944, .955, "both read a lot"),
            ("Co-adapted, from JEPA", .916, .936, "both read a lot"),
            ("Geneformer, pretrained", .913, .908, "both read a lot"),
            ("JEPA, frozen", .852, .865, "both read less: improve the encoder"),
            ("Geneformer, random weights", .849, .708, "the decoder misses a part")]
    rect(0, 0, W, 479, "surface", 12)
    text(24, 34, "A simple reader and a trained one, on the same vectors", "ink", 20, 650, "start")
    rect(24, 52, 912, 411, "card", 10)
    dot(52, 80, "walkf")
    text(66, 85, "linear map", "ink", 14, 600, "start")
    dot(164, 80, "gen")
    text(178, 85, "trained decoder", "ink", 14, 600, "start")
    px = axis(296, 640, .68, 1.0, (.7, .8, .9, 1.0), 104, 401, "Δr on the 20 held-out gene pairs")
    for k, (name, linear, decoder, says) in enumerate(rows):
        y = 130 + 49 * k
        text(44, y + 5, name, "ink", 14, 600, "start")
        line(px(linear), y, px(decoder), y, "line", 2.5)
        dot(px(linear), y, "walkf")
        dot(px(decoder), y, "gen")
        low, high = sorted((linear, decoder))
        text(px(low) - 13, y + 5, f"{low:.3f}", "ink2", 13, 400, "end")
        text(px(high) + 13, y + 5, f"{high:.3f}", "ink2", 13, 400, "start")
        text(696, y + 5, says, "ink", 13.5, 400, "start")
    save("two-readers.svg", 479, "Effect-size correlation read from six sets of vectors by a linear map and by a trained decoder. "
         + " ".join(f"{n}: linear {a:.3f}, decoder {b:.3f}." for n, a, b, _ in rows))


def floors(d):
    v, f = d["vectors"], d["floors"]
    def mean(prefix, key): return [r[key] for n, r in v.items() if n.startswith(prefix)]
    rows = [("JEPA encoder", "pretrained", "gen"), ("Same encoder, untrained", "untrained", "old"),
            ("Random sums of genes", "random sums", "old"), ("Principal components", "256 principal", "old")]
    shuffled = v["pretrained encoder"]["effect_size_shuffled"]
    rect(0, 0, W, 396, "surface", 12)
    text(24, 34, "The same two probes on vectors nobody trained", "ink", 20, 650, "start")
    panels = [(24, 524, 246, 500, "accuracy", "Which genes were switched on?", "share of cells labeled correctly", 0, .3, (0, .1, .2, .3), "{:.1%}", "{:.0%}",
               f["most common perturbation"], "always the most common answer"),
              (560, 376, 592, 880, "effect_size", "What does switching them on do?", "Δr on the 20 held-out gene pairs", .7, 1, (.7, .8, .9, 1.0), "{:.2f}", "{:.1f}",
               shuffled, "the same change for every pair")]
    for x, w, x0, x1, key, title, unit, a, b, tk, fmt, tfmt, floor, says in panels:
        rect(x, 52, w, 328, "card", 10)
        text(x + 20, 82, title, "ink", 17, 650, "start")
        def px(u): return x0 + (x1 - x0) * (u - a) / (b - a)
        for u in tk:
            line(px(u), 122, px(u), 318, "grid", 1)
            text(px(u), 338, tfmt.format(u), "ink2", 13)
        text((x0 + x1) / 2, 362, unit, "ink2", 13.5)
        line(px(floor), 114, px(floor), 318, "curve", 1.8, 'stroke-dasharray="4 4"')
        text(px(floor) - 4, 107, f"{says}: {fmt.format(floor)}", "ink2", 13, 400, "start")
        for k, (name, prefix, cls) in enumerate(rows):
            y = 146 + 48 * k
            if key == "accuracy":
                text(44, y + 5, name, "ink", 14, 600, "start")
            vals = mean(prefix, key)
            m = sum(vals) / len(vals)
            line(px(floor), y, px(m), y, cls.replace("gen", "gens").replace("old", "line"), 2.5)
            dot(px(m), y, cls)
            text(px(m) + 13, y + 5, fmt.format(m), "ink", 13.5, 600, "start")
    save("probe-floors.svg", 396, "Two probes on four sets of vectors. " + " ".join(
        f"{n}: accuracy {sum(mean(p, 'accuracy')) / len(mean(p, 'accuracy')):.3f}, effect-size correlation "
        f"{sum(mean(p, 'effect_size')) / len(mean(p, 'effect_size')):.3f}." for n, p, _ in rows)
        + f" Always naming the most common perturbation scores {f['most common perturbation']:.3f}, and predicting the same change for every pair {shuffled:.3f}.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    if ap.parse_args().prepare:
        DATA.write_text(json.dumps(json.loads((ROOT / "output/probe_floors.json").read_text())) + "\n")
    many_heads()
    two_readers()
    if DATA.exists():
        floors(json.loads(DATA.read_text()))
