"""Draw the figures of the Generative JEPA series from figure_data.json, which prepare_figures.py writes.

Usage: python docs/generative_jepa/images/make_figures.py [name ...]        # all figures by default
"""
import base64
import io
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "images"))
import make_readme_figures as fig  # noqa: E402

D = json.loads((HERE / "figure_data.json").read_text())
REAL, MADE = (138, 136, 128), (106, 110, 243)


def title(s, x=24, y=34, size=20):
    fig.text(x, y, s, "ink", size, 650, "start")


def note(s, x, y, size=13.5, anchor="start", cls="ink2"):
    fig.text(x, y, s, cls, size, 400, anchor)


def digits(strip, x, y, size, gap=0.0, color=REAL, name=None, take=None, cls=None):
    """A strip of digits, drawn with transparent background so that it works on light and dark pages."""
    a = np.array(Image.open(io.BytesIO(base64.b64decode(strip))))
    if take is not None:
        a = a[:, 28 * take:28 * take + 28]
    for k in range(a.shape[1] // 28):
        rgba = np.zeros((28, 28, 4), np.uint8)
        rgba[..., :3], rgba[..., 3] = color, a[:, 28 * k:28 * k + 28]
        buf = io.BytesIO()
        Image.fromarray(rgba).resize((56, 56), Image.LANCZOS).save(buf, "PNG", optimize=True)
        fig.o.append(f'<image {f'class="{cls}" ' if cls else ""}x="{x + k * (size + gap):.1f}" y="{y:.1f}" width="{size}" height="{size}" href="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"/>')


def dot(x, y, r, cls, extra=""):
    fig.o.append(f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="{r}" {extra}/>')


def star(x, y, r=11, cls="real"):
    pts = " ".join(f"{x + (r if k % 2 == 0 else r * .45) * math.sin(k * math.pi / 5):.1f},{y - (r if k % 2 == 0 else r * .45) * math.cos(k * math.pi / 5):.1f}" for k in range(10))
    fig.o.append(f'<polygon class="{cls}" points="{pts}"/>')


def path(pts, cls, width=2.5, head=True, extra=""):
    fig.curve(pts, cls, width, f'style="fill:none" {extra}')
    if head:
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        a = math.atan2(y2 - y1, x2 - x1)
        fill = {"gens": "gen", "line": "linef", "reals": "real", "curve": "curvef"}[cls]
        fig.o.append(f'<path class="{fill}" {extra} d="M{x2:.1f},{y2:.1f} l{-10 * math.cos(a - .5):.1f},{-10 * math.sin(a - .5):.1f} L{x2 - 10 * math.cos(a + .5):.1f},{y2 - 10 * math.sin(a + .5):.1f} Z"/>')


def save(name, height, label):
    fig.save(os.path.relpath(HERE / f"{name}.svg", fig.HERE), height, label)


def cloud(x, y, w, h, n=2000, r=1.5, opacity=.45, every=3):
    for px, py in D["digits"]["map"]["points"][:n:every]:
        dot(x + w * px, y + h * py, r, "old", f'opacity="{opacity}"')


def three_uses():
    fig.rect(0, 0, fig.W, 452, "surface", 12)
    title("One map of the data, three ways to use it")
    pts, labels = np.array(D["digits"]["map"]["points"]), np.array(D["digits"]["map"]["labels"])
    cards = (("Make something new", "Part I", "Pick any point on the map"), ("Make what was asked for", "Part II", "Pick a point where the sevens are"),
             ("Choose what to do", "Part III", "Find the steps that lead to a goal"))
    for k, (name, part, how) in enumerate(cards):
        x = 24 + 308 * k
        fig.rect(x, 52, 296, 384, "card", 10)
        fig.text(x + 18, 81, name, "ink", 16, 650, "start")
        note(part, x + 278, 81, 13, "end")
        note(how, x + 18, 103)
        mx, my, mw, mh = x + 28, 122, 240, 180
        cloud(mx, my, mw, mh)
        at = lambda p: (mx + mw * p[0], my + mh * p[1])  # noqa: E731
        if k == 0:
            for j, i in enumerate((13, 402, 901, 1204, 1750)):
                dot(*at(pts[i]), 6, "gen")
            digits(D["digits"]["new"]["generated"], x + 20, 322, 50, 2, MADE, take=0)
            for j in range(1, 5):
                digits(D["digits"]["new"]["generated"], x + 20 + 52 * j, 322, 50, 2, MADE, take=j)
            note("five new digits", x + 148, 396, 13.5, "middle")
            note("nobody wrote them", x + 148, 415, 13.5, "middle")
        if k == 1:
            for p in pts[labels == 7][:60]:
                dot(*at(p), 2.6, "gen", 'opacity=".85"')
            for j, s in enumerate(D["digits"]["steered"]):
                digits(s, x + 46 + 52 * j, 322, 50, 2, MADE, take=7)
            note("the request: a seven", x + 148, 396, 13.5, "middle")
            note("the answer: many different ones", x + 148, 415, 13.5, "middle")
        if k == 2:
            s, g = (mx + 28, my + 150), (mx + 205, my + 34)
            for mid in (((mx + 70, my + 96), (mx + 96, my + 34), (mx + 140, my + 10)), ((mx + 100, my + 165), (mx + 160, my + 160), (mx + 214, my + 140))):
                path([s, *mid], "line", 2, True, 'opacity=".8"')
            best = [s, (mx + 88, my + 130), (mx + 142, my + 84), (g[0] - 13, g[1] + 10)]
            for a, b in zip(best, best[1:]):
                path([a, b], "gens", 3)
            for p in best[1:-1]:
                dot(*p, 5, "gen")
            dot(*s, 7, "curvef")
            star(*g, 13)
            for j, name in enumerate(("eat", "inject", "walk")):
                fig.rect(x + 40 + 76 * j, 330, 64, 32, "genbg", 16, 'stroke-width="1.5"')
                fig.text(x + 72 + 76 * j, 351, name, "gent", 14, 600)
            note("the answer: a sequence of actions", x + 148, 396, 13.5, "middle")
            note("in an order that matters", x + 148, 415, 13.5, "middle")
    save("three-uses", 452, "Three cards over the same map of points. Make something new: any points on the map are turned into five generated digits. "
         "Make what was asked for: points where the sevens are become four different sevens. Choose what to do: among several paths across the map, the one that reaches a goal, with the steps eat, inject and walk.")


def map_of_digits():
    fig.rect(0, 0, fig.W, 600, "surface", 12)
    title("A map of handwriting that nobody labelled")
    m = D["digits"]["map"]
    X = lambda p: (40 + 850 * p[0], 66 + 490 * p[1])  # noqa: E731
    for p in m["points"]:
        dot(X(p)[0] + 15, X(p)[1] + 15, 1.6, "line", 'style="fill:currentColor;stroke:none" opacity=".25" color="#8a8880"')
    for j, i in enumerate(m["drawn"]):
        digits(m["strip"], *X(m["points"][i]), 32, color=(96, 94, 88), take=j)
    save("map-of-digits", 600, "Two thousand handwritten digits placed by the similarity of their embeddings, about a hundred of them drawn. Digits of the same kind form neighborhoods.")


def landscape():
    L = D["digits"]["landscape"]
    fig.rect(0, 0, fig.W, 356, "surface", 12)
    title("What a generative model has to learn")
    fig.o.append("<style>@media (prefers-color-scheme: dark) { .thumb-real { filter: brightness(2.6); } .thumb-made { filter: brightness(2.1); } }</style>")
    cards = (("The data's distribution", "high where digits are common; never seen"),
             ("The training data", "a finite pile of examples drawn from it"),
             ("The model's distribution", "learned from the pile, and we can draw from it"))

    def hills(levels, P, cls, line):
        for level in levels:
            for seg in level:
                pts = " ".join(f"{u:.1f},{v:.1f}" for u, v in map(P, seg))
                fig.o.append(f'<polygon class="{cls}" opacity=".11" points="{pts}"/>')
                fig.o.append(f'<polygon class="{line}" style="fill:none" stroke-width=".8" opacity=".35" points="{pts}"/>')

    def outline(levels, P, opacity):
        for seg in levels[0]:
            pts = " ".join(f"{u:.1f},{v:.1f}" for u, v in map(P, seg))
            fig.o.append(f'<polygon class="line" style="fill:none" stroke-width="1.2" stroke-dasharray="3 4" opacity="{opacity}" points="{pts}"/>')

    for k, (head, sub) in enumerate(cards):
        x = 24 + 314 * k
        fig.rect(x, 52, 290, 288, "card", 10)
        fig.text(x + 16, 79, head, "ink", 15.5, 650, "start")
        note(sub, x + 16, 99, 12.5)
        P = lambda q, x=x: (x + 22 + 246 * q[0], 122 + 196 * q[1])  # noqa: E731
        if k == 0:
            hills(L["real_hills"], P, "old", "line")
        elif k == 1:
            outline(L["real_hills"], P, .45)
            for j, i in enumerate(L["pile"]):
                u, v = P(L["real"][i])
                digits(L["pile_strip"], u - 11, v - 11, 22, color=(80, 78, 72), take=j, cls="thumb-real")
        else:
            hills(L["made_hills"], P, "gen", "gens")
            outline(L["real_hills"], P, .6)
            for j, i in enumerate(L["drawn"]):
                u, v = P(L["made"][i])
                digits(L["drawn_strip"], u - 11, v - 11, 22, color=(55, 48, 163), take=j, cls="thumb-made")
        if k < 2:
            path([(x + 293, 226), (x + 311, 226)], "line", 2)
    save("landscape", 356, "Three panels on the same map of handwriting. Left: gray contour hills show where real digits are common. Middle: the only thing available, a pile of real digits scattered over those hills, whose outline is dashed. "
         "Right: after training, the model's own blue hills cover the same ground as the dashed outline of the real ones, and the digits drawn from the model are new.")


def hide_and_predict():
    random.seed(3)
    fig.rect(0, 0, fig.W, 344, "surface", 12)
    title("Hide a part, then predict what it means")
    x0, y0, s = 40, 92, 48
    fig.rect(x0, y0, 4 * s, 4 * s, "soft")
    digits(D["digits"]["decoded"]["real"], x0, y0, 4 * s, take=2, color=(96, 94, 88))
    hidden = [(1, 1), (2, 1), (1, 2), (2, 2), (3, 2)]
    for a, b in hidden:
        fig.rect(x0 + a * s + 1, y0 + b * s + 1, s - 2, s - 2, "genbg", 3, 'stroke-width="1.2"')
        fig.text(x0 + a * s + s / 2, y0 + b * s + 31, "?", "gent", 20, 600)
    for k in range(5):
        fig.line(x0 + k * s, y0, x0 + k * s, y0 + 4 * s, "grid", 1)
        fig.line(x0, y0 + k * s, x0 + 4 * s, y0 + k * s, "grid", 1)
    note("the encoder sees 11 of 16 patches", x0 + 2 * s, 308, 13.5, "middle")
    fig.arrow(250, 306, 188)
    for y, name, what, why in ((74, "A model that repaints", "predicts every pixel of the hidden part,", "including strokes that could go either way"),
                               (198, "JEPA", "predicts the embedding of the hidden part,", "a short array of numbers that says what is there")):
        fig.rect(322, y, 614, 112, "card", 10)
        fig.text(340, y + 30, name, "ink", 16, 650, "start")
        note(what, 340, y + 56)
        note(why, 340, y + 76)
    digits(D["digits"]["decoded"]["real"], 776, 82, 96, take=2, color=(96, 94, 88))
    for k in range(3):
        for row, cls in ((0, "gen"), (1, "old")):
            for j in range(5):
                h = [26, 12, 32, 18, 8, 14, 30, 10, 22, 28, 9, 24, 16, 30, 12][5 * k + j] + (3 if row and j % 2 else 0)
                fig.rect(752 + 62 * k + 11 * j, 246 - h + 50 * row, 8, h, cls, 2)
    note("predicted", 740, 240, 12.5, "end")
    note("target", 740, 290, 12.5, "end")
    save("hide-and-predict", 344, "A handwritten two cut into sixteen patches, five of them hidden. A model that repaints predicts every hidden pixel. JEPA predicts the embedding of each hidden patch, drawn as bars, and compares it with the target embedding.")


def noise_to_data():
    fig.rect(0, 0, fig.W, 284, "surface", 12)
    title("A cloud of noise flows into the shape of the data")
    f = D["flow"]
    for k, (t, pts) in enumerate(zip((0, .25, .5, .75, 1), f["stops"])):
        x = 24 + 185 * k
        fig.rect(x, 52, 172, 214, "card", 10)
        fig.text(x + 86, 76, f"t = {t:g}", "ink", 14.5, 600)
        P = lambda p: (x + 86 + 31 * p[0], 168 - 31 * p[1])  # noqa: E731
        for i, p in enumerate(pts):
            if abs(p[0]) < 2.6 and abs(p[1]) < 2.7:
                dot(*P(p), 2, "gen" if i >= 6 else "real", 'opacity=".55"' if i >= 6 else "")
        for i in range(6):
            fig.curve([P(s[i]) for s in f["stops"][:k + 1]] if k else [P(pts[i])] * 2, "reals", 2, 'style="fill:none"')
            dot(*P(pts[i]), 4, "real")
    save("noise-to-data", 284, "Five moments of a learned flow in two dimensions. At time zero the points form a round cloud of noise. They move along smooth curving paths and at time one they form two crescents. Six points are traced.")


def journey():
    fig.rect(0, 0, fig.W, 420, "surface", 12)
    title("The same journey in the space of digits")
    stops = D["digits"]["new"]["journey"]
    for k, (t, s) in enumerate(stops.items()):
        x = 130 + 136 * k
        fig.text(x + 32, 70, f"t = {float(t):g}", "ink", 14, 600)
        for j in range(5):
            digits(s, x, 80 + 64 * j, 64, color=MADE, take=j)
        if k < 5:
            for j in range(5):
                fig.arrow(x + 78, x + 122, 112 + 64 * j, 1.8)
    for j in range(5):
        note(f"draw {j + 1}", 34, 117 + 64 * j)
    save("journey", 420, "Five random draws, each decoded at six moments of the flow. At the start they are scribbles. Around the middle a shape appears, and at the end they read as five, seven, six, nine and one.")


def decoded_digits():
    fig.rect(0, 0, fig.W, 232, "surface", 12)
    title("What a frozen map remembers about a digit")
    for y, name, strip, color in ((52, "written", "real", (96, 94, 88)), (138, "decoded", "decoded", MADE)):
        note(name, 34, y + 46, 14.5)
        digits(D["digits"]["decoded"][strip], 116, y, 80, 2, color)
    save("decoded-digits", 232, "Ten handwritten digits the models never saw, and below each the image decoded from its embedding. The decoded digits keep identity, slant and size, and their strokes are softer.")


def new_digits():
    fig.rect(0, 0, fig.W, 232, "surface", 12)
    title("New digits, and the closest ones in the training data")
    for y, name, strip, color in ((52, "generated", "generated", MADE), (138, "closest", "closest", (96, 94, 88))):
        note(name, 34, y + 46, 14.5)
        digits(D["digits"]["new"][strip], 116, y, 80, 2, color)
    save("new-digits", 232, "Ten generated digits and, below each, the most similar of sixty thousand training digits. The pairs resemble each other and differ in their strokes. One of the ten generated digits is a blot that reads as no digit.")


def one_or_many():
    random.seed(1)
    rnd = np.random.default_rng(4)
    fig.rect(0, 0, fig.W, 388, "surface", 12)
    title("One question, many answers: switch on a gene in a dish of identical cells")
    names = (("What JEPA predicts", "one point on the map"), ("After closing the first gap", "a cloud of points on the map"), ("After closing the second gap", "a cloud of measured cells"))
    for k, (name, what) in enumerate(names):
        x = 24 + 308 * k
        fig.rect(x, 52, 296, 320, "card", 10)
        fig.text(x + 18, 81, name, "ink", 16, 650, "start")
        note(what, x + 18, 103)
        if k < 2:
            for p in rnd.normal(0, 1, (60, 2)):
                dot(x + 70 + 13 * p[0], 290 + 13 * p[1], 3, "old", 'opacity=".6"')
            note("untouched cells", x + 70, 350, 13, "middle")
            if k == 0:
                path([(x + 100, 264), (x + 196, 188)], "gens", 2.5)
                dot(x + 204, 182, 7, "gen")
                note("?", x + 226, 188, 18)
            else:
                path([(x + 100, 264), (x + 166, 212)], "gens", 2.5)
                for j, p in enumerate(rnd.normal(0, 1, (70, 2))):
                    c = (x + 182, 160) if j % 3 else (x + 238, 240)
                    dot(c[0] + 15 * p[0], c[1] + 12 * p[1], 3.2, "gen", 'opacity=".8"')
                note("most cells go here", x + 182, 128, 13, "middle")
                note("some go here", x + 232, 288, 13, "middle")
        else:
            genes = ("A", "B", "C", "D", "E")
            for j in range(4):
                y = 160 + 52 * j
                base = np.array([30, 10, 24, 6, 16]) if j != 2 else np.array([8, 32, 12, 26, 14])
                h = np.maximum(2, base + rnd.normal(0, 4, 5))
                fig.line(x + 96, y, x + 262, y, "line", 1.2)
                for g in range(5):
                    fig.rect(x + 102 + 33 * g, y - h[g], 20, h[g], "gen", 2)
                note(f"cell {j + 1}", x + 24, y - 8, 13)
            for g, n in enumerate(genes):
                note(n, x + 112 + 33 * g, 336, 13, "middle")
            note("activity of five genes", x + 179, 356, 13, "middle")
    save("one-or-many", 388, "Three cards. JEPA predicts a single point on the map for the perturbed cells. Closing the first gap gives a cloud of points, most in one place and some in another. Closing the second gap turns each point into a cell with measurable gene activity.")


def two_fates():
    rnd = np.random.default_rng(2)
    x = np.concatenate([rnd.normal(-2, .5, 6000), rnd.normal(2, .6, 4000)])
    fig.rect(0, 0, fig.W, 300, "surface", 12)
    title("Where the average cell is a cell that does not exist")
    n, edges = np.histogram(x, 60, (-4.5, 4.5), density=True)
    X, Y = lambda v: 60 + 840 * (v + 4.5) / 9, lambda d: 250 - 360 * d  # noqa: E731
    for d, a, b in zip(n, edges, edges[1:]):
        fig.rect(X(a) + 1, Y(d), X(b) - X(a) - 2, 250 - Y(d), "old", 1, 'opacity=".75"')
    grid, m, s = np.linspace(-4.5, 4.5, 121), x.mean(), x.std()
    fig.curve([(X(v), Y(math.exp(-(v - m) ** 2 / 2 / s**2) / s / math.sqrt(2 * math.pi))) for v in grid], "reals", 3, 'style="fill:none"')
    mix = lambda v: .6 * math.exp(-(v + 2) ** 2 / .5) / .5 / 2.5066 + .4 * math.exp(-(v - 2) ** 2 / .72) / .6 / 2.5066  # noqa: E731
    fig.curve([(X(v), Y(mix(v))) for v in grid], "gens", 3, 'style="fill:none"')
    fig.line(60, 250, 900, 250, "line", 1.5)
    note("fate X", X(-2), 272, 14, "middle")
    note("fate Y", X(2), 272, 14, "middle")
    fig.rect(424, 60, 16, 16, "old", 2, 'opacity=".75"')
    note("cells", 450, 73, 14, cls="ink")
    fig.line(520, 68, 546, 68, "reals", 3)
    note("one Gaussian", 554, 73, 14, cls="ink")
    fig.line(680, 68, 706, 68, "gens", 3)
    note("a distribution free to have two peaks", 714, 73, 13, cls="ink")
    save("two-fates", 300, "A histogram with two peaks, fate X and fate Y. A single Gaussian fitted to it has its center between the peaks, where almost no cell lies. A distribution with two peaks follows the histogram.")


def noised_digit():
    fig.rect(0, 0, fig.W, 236, "surface", 12)
    title("Destroying is easy, and the way back is learned")
    a = np.array(Image.open(io.BytesIO(base64.b64decode(D["digits"]["noised"]))))
    for k in range(7):
        buf = io.BytesIO()
        Image.fromarray(a[:, 28 * k:28 * k + 28]).resize((112, 112), Image.NEAREST).save(buf, "PNG", optimize=True)
        fig.o.append(f'<image x="{48 + 126 * k}" y="84" width="108" height="108" href="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"/>')
    fig.arrow(48, 912, 68, 2.5)
    fig.rect(364, 56, 232, 24, "surface")
    note("add a little noise, again and again", 480, 73, 13.5, "middle", "ink")
    path([(912, 208), (48, 208)], "gens", 2.5)
    fig.rect(336, 196, 288, 24, "surface")
    note("a network removes a little noise at a time", 480, 213, 13.5, "middle", "ink")
    save("noised-digit", 236, "A handwritten seven in seven stages, from clean to pure noise. An arrow to the right says that noise is added again and again. An arrow to the left says that a network removes a little noise at a time.")


def digits_on_request():
    fig.rect(0, 0, fig.W, 404, "surface", 12)
    title("Ask for a digit, and draw again for another version of it")
    for k in range(10):
        fig.text(116 + 82 * k + 40, 72, k, "gent", 17, 650)
    note("request", 34, 72, 14)
    for j, s in enumerate(D["digits"]["steered"]):
        digits(s, 116, 82 + 78 * j, 78, 4, MADE)
        note(f"draw {j + 1}", 34, 126 + 78 * j, 14)
    save("digits-on-request", 404, "A table of generated digits. Each column asks for one class from zero to nine, and each row starts from the same random noise. Rows differ in handwriting. Most of the forty digits match the request, and a few are blurred.")


def try_plans():
    rnd = np.random.default_rng(11)
    fig.rect(0, 0, fig.W, 400, "surface", 12)
    title("Planning is mostly imagining")
    fig.rect(24, 52, 596, 332, "card", 10)
    s, g = np.array([76, 300.0]), np.array([552, 122.0])
    ends = []
    for k in range(22):
        p, v, pts = s.copy(), np.array([1, rnd.uniform(-1.3, .55)]), [tuple(s)]
        for _ in range(4):
            v = v + rnd.normal(0, .38, 2)
            p = p + 106 * v / np.linalg.norm(v) * np.array([1, .72])
            p = np.clip(p, [60, 76], [596, 368])
            pts.append(tuple(p))
        ends.append((np.linalg.norm(np.array(pts[-1]) - g), pts))
    for _, pts in sorted(ends, key=lambda e: e[0])[1:]:
        fig.curve(pts, "line", 1.5, 'style="fill:none" opacity=".55"')
        dot(*pts[-1], 4, "old")
    best = [tuple(s), (186, 258), (300, 236), (418, 178), (538, 130)]
    for a, b in zip(best, best[1:]):
        path([a, b], "gens", 3.2)
    for p in best[1:-1]:
        dot(*p, 5.5, "gen")
    dot(*s, 9, "curvef")
    star(*g, 15)
    note("now", 76, 330, 14, "middle", "ink")
    note("goal", 552, 98, 14, "middle", "ink")
    note("map of states", 600, 374, 13, "end")
    for y, h, name, lines in ((52, 158, "Try hundreds of sequences", ("Each gray line is one sequence of four", "actions, rolled forward by the predictor.", "Nothing is decoded: the comparison with", "the goal happens on the map.")),
                              (226, 158, "Act on the best, then look again", ("Only the first action is carried out.", "The new situation is encoded, and the", "search starts over from there. Mistakes", "of the model are corrected on the way."))):
        fig.rect(636, y, 300, h, "card", 10)
        fig.text(654, y + 31, name, "ink", 15.5, 650, "start")
        for j, t in enumerate(lines):
            note(t, 654, y + 60 + 22 * j)
    save("try-plans", 400, "On a map of states, many gray paths of four steps start from the present state. One of them reaches the goal and is highlighted. Nothing is decoded while searching, only the first action is carried out, and the search then starts again.")


def plan_a_morning():
    m = D["morning"]
    fig.rect(0, 0, fig.W, 396, "surface", 12)
    title(f"A breakfast of {m['meal']:.0f} grams: choose the insulin and the walk")
    fig.rect(24, 52, 292, 328, "card", 10)
    fig.text(42, 81, "The search narrows", "ink", 15.5, 650, "start")
    X, Y = lambda v: 70 + 226 * v / 2, lambda v: 318 - 190 * (v + 60) / 150  # noqa: E731
    for k, cls, op in ((0, "old", .6), (2, "gens", .9), (7, "gen", .9)):
        for p in m["varied"]["rounds"][k]["plans"][:90]:
            dot(X(p[0]), Y(5 * p[1]), 3, cls, f'opacity="{op}"' + (' style="fill:none" stroke-width="1.3"' if cls == "gens" else ""))
    for v in (0, 1, 2):
        note(f"{v}×", X(v), 338, 12.5, "middle")
    for v in (-60, 0, 60):
        note(v, 62, Y(v) + 4, 12.5, "end")
    note("insulin, relative to the usual dose", 183, 360, 12.5, "middle")
    note("walk starts, minutes from the meal", 42, 103, 12.5)
    for j, (k, cls, name) in enumerate((("body", "curve", "what happened"), ("believed", "gens", "what the model expected"))):
        fig.line(344, 366 - 0, 344, 366, "grid", 0)
    for c, (who, head) in enumerate((("varied", "Learned from varied doses"), ("exact", "Learned from matched doses"))):
        x = 332 + 308 * c
        fig.rect(x, 52, 296, 328, "card", 10)
        fig.text(x + 18, 81, head, "ink", 15.5, 650, "start")
        p = m[who]["plan"]
        note(f"plan: {p[0]:.1f}× insulin, {5 * round(p[2])} min walk", x + 18, 103, 13)
        px, py = lambda i: x + 46 + 232 * i / 60, lambda v: 318 - 170 * (v + 20) / 170  # noqa: E731
        for v in (0, 50, 100):
            fig.line(px(0), py(v), px(60), py(v), "grid", 1)
            note(v, px(0) - 8, py(v) + 4.5, 12.5, "end")
        for h in range(6):
            note(h, px(12 * h), 338, 12.5, "middle")
        for key, cls, w in (("believed", "gens", 2.6), ("curve", "curve", 2.8)):
            fig.curve([(px(i + 1), py(v)) for i, v in enumerate(m[who][key])], cls, w, 'style="fill:none"' + (' stroke-dasharray="6 5"' if key == "believed" else ""))
        fig.line(x + 60, 356, x + 80, 356, "curve", 2.8)
        note("happens", x + 86, 360, 12.5)
        fig.line(x + 150, 356, x + 172, 356, "gens", 2.6, 'stroke-dasharray="6 5"')
        note("expected", x + 178, 360, 12.5)
        note("hours", px(60), 360, 12.5, "end")
    save("plan-a-morning", 396, f"Left: plans drawn by the search, spread widely in the first round and close together in the last. Middle: a model that learned from varied doses plans {m['varied']['plan'][0]:.1f} times "
         f"the usual insulin, and glucose peaks at {max(m['varied']['curve']):.0f} as it expected. Right: a model that learned from matched doses plans {m['exact']['plan'][0]:.1f} times the usual insulin and expects a peak of "
         f"{max(m['exact']['believed']):.0f}, while glucose climbs to {max(m['exact']['curve']):.0f} mg/dL above rest.")


def fan_of_evenings():
    e = D["evenings"]
    fig.rect(0, 0, fig.W, 356, "surface", 12)
    title("Four hundred possible evenings after the same supper")
    for c, (who, head) in enumerate((("sit", "Staying in"), ("walk", "A half-hour walk, 20 minutes after the meal"))):
        x = 24 + 462 * c
        fig.rect(x, 52, 450, 288, "card", 10)
        fig.text(x + 18, 81, head, "ink", 15.5, 650, "start")
        p = e[who]["peaks"]
        note(f"peak between {p[0]:.0f} and {p[2]:.0f} in eight evenings out of ten", x + 18, 103, 13.5)
        px, py = lambda i: x + 50 + 380 * i / 60, lambda v: 296 - 170 * (v + 10) / 120  # noqa: E731
        for v in (0, 50, 100):
            fig.line(px(0), py(v), px(60), py(v), "grid", 1)
            note(v, px(0) - 8, py(v) + 4.5, 12.5, "end")
        b = e[who]["bands"]
        for lo, hi, op in ((0, 4, .18), (1, 3, .3)):
            pts = [(px(i + 1), py(v)) for i, v in enumerate(b[lo])] + [(px(i + 1), py(v)) for i, v in reversed(list(enumerate(b[hi])))]
            fig.o.append(f'<polygon class="gen" opacity="{op}" points="{" ".join(f"{u:.1f},{v:.1f}" for u, v in pts)}"/>')
        for ln in e[who]["lines"][:5]:
            fig.curve([(px(i + 1), py(v)) for i, v in enumerate(ln)], "gens", 1, 'style="fill:none" opacity=".75"')
        fig.curve([(px(i + 1), py(v)) for i, v in enumerate(b[2])], "gens", 3.2, 'style="fill:none"')
        for h in range(6):
            note(h, px(12 * h), 315, 12.5, "middle")
        note("hours; glucose above rest in mg/dL", px(30), 332, 12.5, "middle")
    save("fan-of-evenings", 356, f"Two fans of glucose curves. Staying in, the peak lies between {e['sit']['peaks'][0]:.0f} and {e['sit']['peaks'][2]:.0f} in eight evenings out of ten. "
         f"With a walk after the meal it lies between {e['walk']['peaks'][0]:.0f} and {e['walk']['peaks'][2]:.0f}.")


FIGURES = {f.__name__: f for f in (three_uses, landscape, map_of_digits, hide_and_predict, noise_to_data, journey, decoded_digits, new_digits, one_or_many, two_fates,
                                   noised_digit, digits_on_request, try_plans, plan_a_morning, fan_of_evenings)}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
