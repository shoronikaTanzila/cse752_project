"""Diagrams (inline SVG) and charts (matplotlib SVG files) for the project guide."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/guide"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, GRAY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "svg.fonttype": "path", "text.color": INK, "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY,
                     "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID, "axes.titlesize": 9.5, "axes.titlelocation": "left"})


# ---------------------------------------------------------------- network diagram
STYLE = {"enc": ("#e3effc", BLUE), "dec": ("#dcf5ef", AQUA), "head": ("#f1f1f1", "#8a8a8a"), "io": ("#ffffff", INK), "new": ("#ffe6d8", ORANGE)}


def box(x, y, w, h, lines, kind, new=False):
    f, s = STYLE["new" if new else kind]
    n = len(lines); t = "".join(f'<text x="{x + w / 2}" y="{y + h / 2 + 3.2 + (i - (n - 1) / 2) * 10.5}" text-anchor="middle" font-size="{9.3 if i == 0 else 8.3}" font-weight="{600 if i == 0 else 400}" fill="{INK}">{l}</text>' for i, l in enumerate(lines))
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{f}" stroke="{s}" stroke-width="{1.8 if new else 1.1}"/>{t}'


def path(points, color="#8a8a8a", arrow=True, dash="", w=1.2):
    d = "M" + " L".join(f"{x},{y}" for x, y in points); m = {ORANGE: "o", AQUA: "a", "#8a8a8a": "g", INK: "k"}[color]
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}"' + (f' stroke-dasharray="{dash}"' if dash else "") + (f' marker-end="url(#{m})"' if arrow else "") + "/>"


def text(x, y, s, size=8.5, anchor="start", color=GRAY, weight=400, rot=None):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}"' + (f' transform="rotate({rot} {x} {y})"' if rot else "") + f">{s}</text>"


def net(heads=(), fine=False, film=False, att=False, source="pred", new=(), scale=1, above=None):
    """The U-Net with its helper heads and routing. `new` names the parts drawn in orange."""
    Y = [34 + 46 * i for i in range(6)]; H = 32; EX, DX, MX = 180, 500, 340; W = [116, 108, 98, 90, 82, 76]; s = []
    px = [256 * scale // 2 ** i for i in range(6)]; dim = lambda k: f"{px[k]} × {px[k]}"
    for i in range(1, 5): s.append(path([(EX + W[i] / 2, Y[i] + H / 2), (DX - W[i] / 2 - 3, Y[i] + H / 2)], dash="4 3")); s.append(text(MX, Y[i] + H / 2 - 4, "skip connection" if i == 1 else "", anchor="middle"))
    for i in range(4): s.append(path([(EX, Y[i] + H), (EX, Y[i + 1] - 3)])); s.append(path([(DX, Y[i + 1]), (DX, Y[i] + H + 3)]))
    s.append(path([(EX, Y[4] + H), (EX, Y[5] + H / 2), (MX - W[5] / 2 - 3, Y[5] + H / 2)])); s.append(path([(MX + W[5] / 2, Y[5] + H / 2), (DX, Y[5] + H / 2), (DX, Y[4] + H + 3)]))
    s.append(box(EX - W[0] / 2, Y[0], W[0], H, ["Input image", dim(0)], "io", "input" in new))
    for i, c in zip(range(1, 5), (64, 64, 128, 256)): s.append(box(EX - W[i] / 2, Y[i], W[i], H, [f"Encoder {i}", f"{c} maps, {dim(i)}"], "enc"))
    s.append(box(MX - W[5] / 2 - 8, Y[5], W[5] + 16, H, ["Encoder 5", f"512 maps, {dim(5)}"], "enc"))
    for i, c in zip(range(4, -1, -1), (256, 128, 64, 32, 16)): s.append(box(DX - W[i] / 2, Y[i], W[i], H, [f"Decoder {5 - i}", f"{c} maps, {dim(i)}"], "dec"))
    s.append(path([(DX - W[0] / 2, Y[0] + H / 2), (MX + 53, Y[0] + H / 2)])); s.append(box(MX - 50, Y[0], 100, H, ["Tumor mask", f"1 map, {dim(0)}"], "io"))
    if above: s.append(box(EX - 130, 0, 260, 22, [above], "head", True)); s.append(path([(EX, 22), (EX, Y[0] - 3)], ORANGE))
    hy, hh = Y[5] + H + 44, 40; bottom = Y[5] + H + 6
    col = lambda k: ORANGE if k in new else "#8a8a8a"
    if "T6" in heads:
        c = col("T6"); [s.append(path([(EX - W[i] / 2, Y[i] + H / 2), (40, Y[i] + H / 2)], c, False)) for i in (1, 2, 3)]
        s.append(path([(40, Y[1] + H / 2), (40, hy - 3)], c)); s.append(box(8, hy, 92, hh, ["T6 edges", f"{128 * scale} × {128 * scale} map"], "head", "T6" in new))
    if "T4" in heads:
        c = col("T4"); lv = (2, 3, 4) if fine else (3, 4); yy = bottom + 10
        [s.append(path([(EX - W[i] / 2, Y[i] + H / 2 + 5), (64, Y[i] + H / 2 + 5)], c, False)) for i in lv]
        s.append(path([(64, Y[lv[0]] + H / 2 + 5), (64, yy), (170, yy), (170, hy - 3)], c)); s.append(path([(320, Y[5] + H), (320, yy), (170, yy)], c, False))
        s.append(box(112, hy, 116, hh, ["T4 location", f"{64 * scale if fine else 32 * scale} × {64 * scale if fine else 32 * scale} heat map"], "head", "T4" in new or "T4fine" in new))
    cls = [k for k in ("T1", "T2", "T3", "T5") if k in heads]; xs = {"T1": 244, "T2": 325, "T3": 400, "T5": 478}
    if cls:
        yy = bottom + 20; c = ORANGE if any(k in new for k in cls) else "#8a8a8a"
        s.append(path([(360, Y[5] + H), (360, yy)], c, False)); s.append(text(366, yy - 6, "averaged to 512 numbers"))
        for k in cls:
            s.append(path([(360, yy), (xs[k] + 35, yy), (xs[k] + 35, hy - 3)], c)); s.append(box(xs[k], hy, 70, hh, {"T1": ["T1 tumor?", "yes / no"], "T2": ["T2 type", "4 classes"], "T3": ["T3 plane", "3 classes"], "T5": ["T5 size", "3 classes"]}[k], "head", k in new))
    height = hy + hh + 8 if heads else Y[5] + H + 8
    if film or att:
        cf, ca = (ORANGE if k in new else "#8a8a8a" for k in ("film", "att")); rf, ra = 584, 616; b = hy + hh
        if source == "pred":
            if film: [s.append(path([(xs[k] + 35, b), (xs[k] + 35, b + 12)], cf, False)) for k in ("T2", "T3", "T5")]; s.append(path([(xs["T2"] + 35, b + 12), (rf, b + 12), (rf, Y[0] + H / 2 - 5)], cf, False, w=1.5))
            if att: s.append(path([(170, b), (170, b + 24), (ra, b + 24), (ra, Y[0] + H / 2 + 5)], ca, False, w=1.5))
            height = b + 32
        else:
            lab = {"true": ["True answers", "from the labels and true mask"], "shuffled": ["Another tumor's answers", "location, type, plane, size"]}[source]
            s.append(box(556, hy, 156, hh, lab, "head", True))
            if film: s.append(path([(rf, hy), (rf, Y[0] + H / 2 - 5)], cf, False, w=1.5))
            if att: s.append(path([(ra, hy), (ra, Y[0] + H / 2 + 5)], ca, False, w=1.5))
        for i in range(5):
            r = DX + W[i] / 2
            if film: s.append(path([(rf, Y[i] + H / 2 - 5), (r + 3, Y[i] + H / 2 - 5)], cf))
            if att: s.append(path([(ra, Y[i] + H / 2 + 5), (r + 3, Y[i] + H / 2 + 5)], ca))
        if film: s.append(text(632, Y[1] + 4, "Inner line: FiLM", color=INK, weight=600)); s.append(text(632, Y[1] + 15, "class answers")); s.append(text(632, Y[1] + 26, "rescale features"))
        if att: s.append(text(632, Y[2] + 14, "Outer line: attention" if film else "Attention", color=INK, weight=600)); s.append(text(632, Y[2] + 25, "location brightens")); s.append(text(632, Y[2] + 36, "one area"))
    marks = "".join(f'<marker id="{i}" viewBox="0 0 8 8" refX="5" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0.8 L6.5,4 L0,7.2 z" fill="{c}"/></marker>' for i, c in (("g", "#8a8a8a"), ("o", ORANGE), ("a", AQUA), ("k", INK)))
    top = -4 if above else 26
    return f'<svg class="net" viewBox="0 {top} 730 {height - top}" xmlns="http://www.w3.org/2000/svg"><defs>{marks}</defs>{"".join(s)}</svg>'


ALL = ("T1", "T2", "T3", "T4", "T5", "T6")


# ---------------------------------------------------------------- charts
def save(fig, name):
    fig.savefig(OUT / f"c_{name}.svg", bbox_inches="tight", pad_inches=.03); plt.close(fig); return f"c_{name}.svg"


def class_counts(F):
    K = ["glioma", "meningioma", "pituitary", "no_tumor"]; fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.5), sharey=True, layout="constrained")
    for a, (p, t) in zip(axes, (("train", "Training"), ("val", "Validation"), ("test", "Test"), ("removed", "Removed from training"))):
        v = [F["counts"][p][k] for k in K]; a.barh(range(4), v, height=.62, color=BLUE if p != "removed" else "#9a9a9a"); a.set_title(f"{t}: {sum(v):,}"); a.set_yticks(range(4), ["Glioma", "Meningioma", "Pituitary", "Healthy"]); a.invert_yaxis() if p == "train" else None
        [a.text(x + max(v) * .03, i, f"{x:,}", va="center", fontsize=8) for i, x in enumerate(v)]; a.set_xlim(0, max(v) * 1.28); a.set_xticks([]); a.spines["bottom"].set_visible(False); a.tick_params(length=0)
    return save(fig, "counts")


def native(F):
    K = ["glioma", "meningioma", "pituitary", "no_tumor"]; fig, a = plt.subplots(figsize=(6.6, 1.75), layout="constrained"); y = np.arange(4)
    for off, s, c, n in ((-.19, "train", BLUE, "Official training set"), (.19, "test", ORANGE, "Test set")):
        v = [F["native"][s][k] for k in K]; a.barh(y + off, v, height=.34, color=c, label=n); [a.text(x + 1, i + off, f"{x:.0f}%", va="center", fontsize=8) for i, x in enumerate(v)]
    a.set_yticks(y, ["Glioma", "Meningioma", "Pituitary", "Healthy"]); a.invert_yaxis(); a.set_xlim(0, 100); a.set_xticks([]); a.spines["bottom"].set_visible(False); a.tick_params(length=0); a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .35), fontsize=8.5)
    a.set_title("Images whose original size is not 512 × 512"); return save(fig, "native")


def areas(F):
    fig, a = plt.subplots(figsize=(6.6, 1.9), layout="constrained"); v = np.array(F["areas"]); a.hist(v, bins=np.arange(0, 5900, 100), color=BLUE, rwidth=.9); top = a.get_ylim()[1]
    for c in F["cuts"]: a.axvline(c, color=INK, lw=1, ls=(0, (4, 3)))
    for x, t, ha in ((F["cuts"][0] - 40, "small", "right"), (sum(F["cuts"]) / 2, "medium", "center"), (F["cuts"][1] + 60, "large", "left")): a.text(x, top * 1.03, t, ha=ha, fontsize=8.5)
    a.set_xlabel("Tumor area in the 256 × 256 image, pixels"); a.set_ylabel("Training images"); a.set_xlim(0, 5800); return save(fig, "areas")


def curve(logs):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 1.95), layout="constrained")
    for d in logs: ax[0].plot(d.epoch + 1, d.loss_seg, color=BLUE, lw=1.4, alpha=.75); ax[1].plot(d.epoch + 1, d.val_dice * 100, color=BLUE, lw=1.4, alpha=.75)
    ax[0].set_title("Training mask loss (lower is better)"); ax[1].set_title("Validation Dice, % (higher is better)"); [(a.set_xlabel("Epoch"), a.grid(axis="y"), a.set_xlim(1, 30)) for a in ax]; ax[1].set_ylim(60, 88); return save(fig, "curve")


def scoreboard(name, rows, hi):
    """rows: (label, test, validation). The newest experiment is orange."""
    fig, a = plt.subplots(figsize=(7.2, .55 + .19 * len(rows)), layout="constrained"); n = len(rows)
    for i, (l, t, v, key) in enumerate(rows):
        c = ORANGE if key in hi else BLUE; a.plot([t, v], [i, i], color=GRID, lw=2, zorder=1); a.scatter(v, i, s=30, facecolor="white", edgecolor=c, lw=1.3, zorder=2); a.scatter(t, i, s=34, color=c, zorder=3)
        a.text(1.01, i, f"{t:.2f}%", transform=a.get_yaxis_transform(), va="center", fontsize=8.5, fontweight="bold" if key in hi else "normal")
    a.axvline(rows[0][1], color=AXIS, lw=1, zorder=0); a.set_yticks(range(n), [r[0] for r in rows], fontsize=8.5); a.invert_yaxis(); a.set_ylim(n - .4, -.6); lo = min(min(r[1], r[2]) for r in rows); up = max(max(r[1], r[2]) for r in rows); a.set_xlim(lo - .25, up + .25)
    a.grid(axis="x"); a.tick_params(length=0); a.set_title("Dice so far. Filled: test (number on the right). Open: validation. Orange: this step", fontsize=8.8, loc="right"); return save(fig, "score_" + name)


def intervals(name, rows, title):
    fig, a = plt.subplots(figsize=(7.2, .6 + .215 * len(rows)), layout="constrained")
    for i, (l, d, lo, hi) in enumerate(rows):
        c = BLUE if lo > 0 else ORANGE if hi < 0 else "#8a8a8a"; a.plot([lo, hi], [i, i], color=c, lw=2.2, solid_capstyle="round"); a.scatter(d, i, s=36, color=c, edgecolor="white", lw=1, zorder=3); a.text(1.01, i, f"{d:+.2f}".replace("-", "−"), transform=a.get_yaxis_transform(), va="center", fontsize=8.5)
    a.axvline(0, color=AXIS, lw=1, zorder=0); a.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5); a.set_ylim(len(rows) - .5, -.5); a.grid(axis="x"); a.tick_params(length=0); a.set_xlabel("Change in Dice, points (dot: mean, line: 95% interval)"); a.set_title(title); return save(fig, name)


def bars(name, rows, title, hi=(), fmt="{:.1f}", color=BLUE, width=7.2):
    fig, a = plt.subplots(figsize=(width, .35 + .21 * len(rows)), layout="constrained"); v = [r[1] for r in rows]; a.barh(range(len(v)), v, height=.64, color=[ORANGE if r[0] in hi else color for r in rows])
    [a.text(x + max(v) * .012, i, fmt.format(x), va="center", fontsize=8.5) for i, x in enumerate(v)]; a.set_yticks(range(len(v)), [r[0] for r in rows], fontsize=8.5); a.invert_yaxis(); a.set_xlim(0, max(v) * 1.1); a.set_xticks([]); a.spines["bottom"].set_visible(False); a.tick_params(length=0); a.set_title(title); return save(fig, name)


def cost(pts):
    """pts: (label, ms per image, test Dice, dx, dy, ha)"""
    fig, a = plt.subplots(figsize=(7.2, 2.7), layout="constrained")
    for l, x, y, dx, dy, ha in pts: c = ORANGE if l == "Final pipeline" else BLUE; a.scatter(x, y, s=42, color=c, zorder=3); a.annotate(l, (x, y), (dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=8.5)
    a.grid(); a.set_xlim(3.5, 14); a.set_ylim(84.1, 86.8); a.set_xlabel("Network time per image, milliseconds"); a.set_ylabel("Test Dice, %"); return save(fig, "cost")


def groups(rows):
    """rows: (group, M0, final)"""
    fig, a = plt.subplots(figsize=(7.2, .7 + .24 * len(rows)), layout="constrained")
    for i, (g, x, y) in enumerate(rows):
        a.plot([x, y], [i, i], color=AXIS, lw=2, zorder=1); a.scatter(x, i, s=40, color=BLUE, zorder=2); a.scatter(y, i, s=40, color=ORANGE, zorder=3); a.text(1.01, i, f"{y - x:+.1f}".replace("-", "−"), transform=a.get_yaxis_transform(), va="center", fontsize=8.5)
    a.set_yticks(range(len(rows)), [r[0] for r in rows]); a.set_ylim(len(rows) - .5, -.5); a.grid(axis="x"); a.tick_params(length=0); a.set_xlabel("Test Dice, %"); a.set_title("Blue: M0. Orange: final pipeline. Right: change in points"); return save(fig, "groups")


def focal():
    """Share of the location loss given to empty cells, old and new, as a function of distance from the center."""
    d = np.linspace(0, 64, 200); t = np.exp(-d ** 2 / (2 * 16 ** 2)); fig, a = plt.subplots(figsize=(4.4, 1.9), layout="constrained")
    a.plot(d, t, color=BLUE, lw=2); a.plot(d, (1 - t) ** 4, color=ORANGE, lw=2); a.text(20, .62, "target blob", fontsize=8.5); a.text(41, .68, "new loss: penalty\nweight for a wrong\n“yes” here", fontsize=8.5, va="top"); a.set_xlabel("Distance from the tumor center, pixels"); a.grid(axis="y"); a.set_xlim(0, 64); a.set_ylim(0, 1.05); return save(fig, "focal")


def steps(rows):
    fig, a = plt.subplots(figsize=(7.2, 2.5), layout="constrained"); x = np.arange(len(rows)); v = [r[1] for r in rows]; a.plot(x, v, color=AXIS, lw=1.5, zorder=1); a.scatter(x, v, s=60, color=[BLUE] * (len(v) - 1) + [ORANGE], zorder=3)
    for i, (l, y, m) in enumerate(rows): a.text(i, y + .18, f"{y:.2f}%", ha="center", fontweight="bold"); a.text(i, y - .2, f"{m:.1f} missed", ha="center", va="top", fontsize=8.5, color=GRAY)
    a.set_xticks(x, [r[0] for r in rows], fontsize=8.5); a.set_ylim(84.1, 86.95); a.set_xlim(-.5, len(v) - .5); a.grid(axis="y"); a.set_ylabel("Test Dice, %"); return save(fig, "steps")
