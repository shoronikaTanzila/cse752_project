"""Draws the report figures in results/figures from the saved tables and masks. No training, no model is run.

Run from the repo root after the notebook's evaluation: python results/make_figures.py
The training curves and the examples also need outputs/ (not in git), and are skipped without it.
"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent; TAB, FIG, OUT = HERE / "tables", HERE / "figures", HERE.parent / "outputs"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]; INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": "white"})
FINAL = "D-zoom@B-both-hints"
NAMES = {"M0": "M0: baseline", "M1": "M1: + type task", "M2": "M2: six helper tasks", "M3": "M3: helper answers routed", "B-both": "B-both: M3, better location", "B-M2": "B-M2: M2, better location", "D-zoom": "Zoom where M0's mask is", "D-zoom@M3-hints": "Zoom where M3 points", FINAL: "Final: zoom where B-both points", "M4": "M4: true answers (upper bound)", "D-zoom@true": "Zoom at true place (upper bound)"}

def save(fig, name): fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight"); plt.close(fig)

def val_and_test():
    v, t = (pd.read_csv(TAB / f).groupby("model").dice.mean() * 100 for f in ("validation_per_run.csv", "per_run.csv"))
    fig, a = plt.subplots(figsize=(8, 4.8)); y = np.arange(len(NAMES))[::-1]
    for i, m in zip(y, NAMES):
        a.plot([v[m], t[m]], [i, i], color=AXIS, lw=2, zorder=1); a.text(max(v[m], t[m]) + .2, i, f"{t[m]:.2f}%", va="center", fontsize=9, fontweight="bold" if m == FINAL else None)
    a.scatter([v[m] for m in NAMES], y, s=60, color="white", edgecolor=C[0], lw=2, label="validation", zorder=2); a.scatter([t[m] for m in NAMES], y, s=70, color=C[0], label="test (number shown)", zorder=3)
    a.set_yticks(y, NAMES.values()); a.set_xlim(83.5, 93); a.set_xlabel("Tumor Dice (%), mean over 3 seeds. The axis starts at 83.5%"); a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
    a.legend(loc="upper right"); a.set_title("Dice on validation and test"); save(fig, "dice_validation_and_test")

def gains():
    rows = {"D-zoom@B-both-hints − M0": "Final pipeline − baseline", "D-zoom@B-both-hints − M3": "Final pipeline − M3", "D-zoom − M0": "Zooming in − baseline", "M2 − M0": "Helper tasks − none", "A-512 − M0": "512 px input − 256 px", "B-M2 − M2": "Better location, no routing", "B-both − M3": "Better location, with routing", "M3 − M2": "Routing − no routing", "B-both − B-M2": "Routing − none, better location", "D-zoom@M3-hints − D-zoom@M2-hints": "Routing − none, when zooming", "C-hard-M0 − M0": "Hard images more often", "C-type − M0": "Gliomas more often", "M1 − M0": "Type task only − none"}
    t = pd.read_csv(TAB / "paired_comparisons.csv").set_index("comparison").loc[list(rows), ["diff", "low", "high"]] * 100
    fig, a = plt.subplots(figsize=(8, 5.2)); y = np.arange(len(t))[::-1]; clear = (t.low > 0).values
    for i, (d, lo, hi), c in zip(y, t.values, clear):
        col = C[0] if c else "#8a8a8a"; a.plot([lo, hi], [i, i], color=col, lw=2.5); a.scatter(d, i, s=60, color=col, edgecolor="white", lw=1.5, zorder=3); a.text(2.65, i, f"{d + 0.0 if abs(d) >= .005 else 0:+.2f}", va="center", fontsize=9)
    a.axvline(0, color=AXIS, lw=1); a.set_yticks(y, rows.values()); a.set_xlim(-1.1, 3); a.tick_params(length=0); a.grid(axis="x", color=GRID); a.set_axisbelow(True)
    a.set_xlabel("Change in tumor Dice, percentage points (95% interval over test images)"); a.set_title("What helped on the test set (blue: interval above zero)"); save(fig, "test_gains")

def breakdown():
    t = pd.read_csv(TAB / "dice_breakdown.csv", index_col=0) * 100; ms = {"M0": "M0 baseline", "M3": "M3 routed", FINAL: "Final pipeline", "M4": "M4 upper bound"}
    groups = {"Tumor type": ["type: glioma", "type: meningioma", "type: pituitary"], "Tumor size": ["size: small", "size: medium", "size: large"], "Scan plane": ["plane: axial", "plane: coronal", "plane: sagittal"]}
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for a, (g, ks) in zip(ax, groups.items()):
        for j, (m, l) in enumerate(ms.items()): a.scatter(np.arange(3) + (j - 1.5) * .17, t.loc[ks, m], s=65, color=C[j], label=l, zorder=3)
        a.set_xticks(range(3), [k.split(": ")[1] for k in ks]); a.set_title(g); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
    ax[0].set_ylabel("Mean tumor Dice (%), test"); fig.legend(*ax[0].get_legend_handles_labels(), ncol=4, loc="lower center", bbox_to_anchor=(.5, -.08)); fig.tight_layout(); save(fig, "test_dice_by_group")

def curves():
    ms = {"M0": "M0 baseline", "M2": "M2 helper tasks", "M3": "M3 routed", "B-both": "B-both", "M4": "M4 upper bound"}
    fig, a = plt.subplots(figsize=(7, 4))
    for c, (m, l) in zip(C, ms.items()):
        d = pd.concat([pd.read_csv(OUT / "runs" / f"{m}_s{s}" / "log.csv") for s in range(3)]).groupby("epoch").val_dice.mean() * 100; a.plot(d.index + 1, d, lw=2, color=c, label=l)
    a.set_ylim(60, 95); a.set_xlabel("Epoch"); a.set_ylabel("Validation Dice (%)"); a.grid(axis="y", color=GRID); a.legend(ncol=2, loc="lower right"); a.set_title("Validation Dice during training (mean over 3 seeds)"); save(fig, "validation_curves")

def examples(seed=0, n=4):
    """Fixed choice, seed 0: the n largest gains over M0, the n images closest to the pipeline's median Dice, the n largest losses."""
    z = np.load(OUT / "cache" / "brisc_256.npz"); img, true = z["images"], z["masks"]; T, P = {}, {}
    for m in ("M0", FINAL):
        T[m] = pd.read_csv(OUT / "eval" / f"{m}_s{seed}.csv"); e = np.load(OUT / "eval" / f"{m}_s{seed}.npz"); assert (e["stem"] == T[m].stem.values).all(); P[m] = np.unpackbits(e["masks"], axis=-1)
    a0, a1 = T["M0"], T[FINAL]; assert (a0.idx == a1.idx).all(); tum = np.flatnonzero(a1.tumor == 1); d0, d1 = a0.dice.values, a1.dice.values
    for r in tum[:50]: g = true[a1.idx[r]] > 0; p = P[FINAL][r] > 0; assert abs(2 * (g & p).sum() / max(g.sum() + p.sum(), 1) - d1[r]) < 1e-3
    gain = (d1 - d0)[tum]; o = np.argsort(gain, kind="stable"); med = np.argsort(np.abs(d1[tum] - np.median(d1[tum])), kind="stable")
    rows = {"Largest gains": tum[o[::-1][:n]], "Typical (median)": tum[med[:n]], "Largest losses": tum[o[:n]]}
    fig, ax = plt.subplots(3, n, figsize=(2.7 * n, 8.9))
    for k, (l, rs) in enumerate(rows.items()):
        for a, r in zip(ax[k], rs):
            i = a1.idx[r]; a.imshow(img[i], cmap="gray", vmin=0, vmax=255)
            for mask, c, s in ((true[i] > 0, C[2], "-"), (P["M0"][r] > 0, C[0], ":"), (P[FINAL][r] > 0, C[1], "--")):
                if mask.any(): a.contour(mask, [.5], colors=c, linestyles=s, linewidths=1.6)
            a.set_title(f"M0 {d0[r]:.0%}, final {d1[r]:.0%}", fontsize=9); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
        ax[k, 0].set_ylabel(l)
    fig.legend([plt.Line2D([], [], color=c, ls=s, lw=2) for c, s in ((C[2], "-"), (C[0], ":"), (C[1], "--"))], ["true outline", "M0 baseline", "final pipeline"], ncol=3, loc="lower center"); fig.tight_layout(rect=(0, .035, 1, 1)); save(fig, "test_examples")

if __name__ == "__main__":
    val_and_test(); gains(); breakdown()
    if (OUT / "eval").exists(): curves(); examples()
