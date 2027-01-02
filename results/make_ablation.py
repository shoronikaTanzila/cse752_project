"""Builds results/ABLATION.md and its CSV files from saved tables. Needs no GPU and runs no model.

.venv/Scripts/python.exe -X utf8 results/make_ablation.py
Reads the tracked tables in results/tables/ and the untracked per-image tables in outputs/. Runs of M5 that are not finished are listed as such.
"""
import json
from pathlib import Path

import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[1]; T = REPO / "results/tables"; RUNS = REPO / "outputs/runs"
EVAL = {"val": REPO / "outputs/smoke/eval_check/eval", "test": REPO / "outputs/eval"}
PER = {"val": pd.read_csv(T / "validation_per_run.csv"), "test": pd.read_csv(T / "per_run.csv")}
PAIRS = {"val": pd.read_csv(T / "validation_paired_comparisons.csv").set_index("comparison"), "test": pd.read_csv(T / "paired_comparisons.csv").set_index("comparison")}
BREAK = {"val": pd.read_csv(T / "validation_dice_breakdown.csv", index_col=0), "test": pd.read_csv(T / "dice_breakdown.csv", index_col=0)}
FINAL = "D-zoom@B-both-hints"
NAMES = {FINAL: "**Final pipeline**", "D-zoom": "D-zoom, box from M0's mask", "D-detail": "D-detail, box from M0's mask", "D-zoom@M2-hints": "D-zoom, box from M2's answers", "D-zoom@M3-hints": "D-zoom, box from M3's answers",
         "D-zoom@B-M2-hints": "D-zoom, box from B-M2's answers", "D-zoom@B-both-mask": "D-zoom, box from B-both's mask", "D-detail@M3-hints": "D-detail, box from M3's answers",
         "D-zoom@true": "*D-zoom, true box (upper bound)*", "D-detail@true": "*D-detail, true box (upper bound)*", "M4": "*M4, true answers routed (upper bound)*", "M6": "M6, M3 with shuffled answers"}


def name(m): return NAMES.get(m, m)


def md(rows, head):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)]) + "\n"


def scores(models):
    rows = []
    for m in models:
        r = [name(m)]
        for sp in ("val", "test"):
            g = PER[sp][PER[sp].model == m]
            r += [f"{g.dice.mean() * 100:.2f} ± {g.dice.std() * 100:.2f}%", f"{g.iou.mean() * 100:.2f}%", f"{g.dice_glioma.mean() * 100:.2f}%", f"{g.hd95.mean():.1f}", f"{g.missed.mean():.1f}", "–" if g.fpr.isna().all() else f"{g.fpr.mean() * 100:.2f}%"]
        rows.append(r)
    cols = ("Dice", "IoU", "Glioma Dice", "HD95", "Missed", "False alarms")
    return "".join(f"**{t}**\n\n" + md([[r[0], *r[1 + 6 * k:7 + 6 * k]] for r in rows], ["Model", *cols]) + "\n" for k, t in enumerate(("Validation (559 tumor images)", "Test (860 tumor images)")))


def pair(c, sp):
    r = PAIRS[sp].loc[c]; return f"{r['diff'] * 100:+.2f} ({r.low * 100:+.2f} to {r.high * 100:+.2f})"


def seeds(c, sp): return ", ".join(f"{float(x) * 100:+.2f}" for x in PAIRS[sp].loc[c].per_seed.split(","))


def changes(cs): return md([[f"{name(a)} − {name(b)}", pair(f"{a} − {b}", "val"), pair(f"{a} − {b}", "test"), seeds(f"{a} − {b}", "test")] for a, b in cs], ["Comparison, points of Dice", "Validation (95% interval)", "Test (95% interval)", "Test, per seed"]) + "\n"


def boot(d, draws=10_000):
    rng = np.random.default_rng(0); m = np.concatenate([d[rng.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(draws // 500)])
    return d.mean(), *np.percentile(m, [2.5, 97.5])


def m5():
    """Leave one helper out, seed 0, validation only: compared with M3 of the same seed on the same images."""
    what = {1: "Tumor or not", 2: "Type", 3: "Plane", 4: "Location", 5: "Size"}; base = pd.read_csv(RUNS / "M3_s0/val_images.csv").set_index("stem"); base = base[base.tumor == 1]; rec = []
    for k, w in what.items():
        d = RUNS / f"M5-T{k}_s0"
        if not (d / "done.json").exists(): rec.append(dict(model=f"M5-T{k}", left_out=w)); continue
        t = pd.read_csv(d / "val_images.csv").set_index("stem"); t = t[t.tumor == 1]; assert set(t.index) == set(base.index)
        diff, lo, hi = boot((t.dice - base.dice.reindex(t.index)).to_numpy()); rec.append(dict(model=f"M5-T{k}", left_out=w, dice=t.dice.mean(), dice_glioma=t.dice[t.type == 0].mean(), missed=int((t.pred_area == 0).sum()), diff=diff, low=lo, high=hi))
    rec = pd.DataFrame(rec); rec.to_csv(T / "validation_m5.csv", index=False, float_format="%.5f")
    rows = [["M3, nothing left out", f"{base.dice.mean() * 100:.2f}%", f"{base.dice[base.type == 0].mean() * 100:.2f}%", int((base.pred_area == 0).sum()), "–"]]
    for r in rec.itertuples(): rows.append([f"{r.model}, without {r.left_out.lower()}"] + (["not finished", "–", "–", "–"] if "dice" not in rec or pd.isna(r.dice) else [f"{r.dice * 100:.2f}%", f"{r.dice_glioma * 100:.2f}%", int(r.missed), f"{r.diff * 100:+.2f} ({r.low * 100:+.2f} to {r.high * 100:+.2f})"]))
    return md(rows, ["Model, seed 0, validation", "Dice", "Glioma Dice", "Missed", "Change from M3 (95% interval)"])


def hints():
    """Dice of each routed model when its own location or size answer is right or wrong, test tumors."""
    rows = []
    for m in ("M2", "M3", "R-film", "R-loc", "B-both", "B-M2", FINAL):
        src = "B-both" if m == FINAL else m; r = []
        for s in range(3):
            t = pd.read_csv(EVAL["test"] / f"{m}_s{s}.csv").set_index("stem"); h = pd.read_csv(EVAL["test"] / f"{src}_s{s}.csv").set_index("stem"); t = t[t.tumor == 1]; h = h.loc[t.index]
            far = h.T4_err > 8; bad = h[["T5_p0", "T5_p1", "T5_p2"]].to_numpy().argmax(1) != h["size"]; r.append([far.mean(), t.dice[~far].mean(), t.dice[far].mean(), bad.mean(), t.dice[~bad].mean(), t.dice[bad].mean()])
        rows.append([name(m), *(f"{v * 100:.1f}%" for v in np.mean(r, 0))])
    return md(rows, ["Model", "Location off by > 8 px", "Dice, location right", "Dice, location off", "Size answer wrong", "Dice, size right", "Dice, size wrong"])


def gate():
    rows = []
    for m in ("M2", "M3", "B-loss", "B-head", "B-both", "B-M2", "C-hard-M3", "R-film", "R-loc"):
        g = PER["test"][PER["test"].model == m]; rows.append([m, f"{g.dice.mean() * 100:.2f}%", f"{g.gated_dice.mean() * 100:.2f}%", f"{g.fpr.mean() * 100:.2f}%", f"{g.gated_fpr.mean() * 100:.2f}%", f"{g.tumors_emptied.mean():.1f}"])
    return md(rows, ["Model, test", "Dice", "Dice with gate", "False alarms", "False alarms with gate", "Tumor images the gate looks at as healthy"])


def breakdown(sp):
    ms = ["M0", "M2", "M3", "B-both", "B-M2", "A-512", "D-zoom", FINAL, "M4"]
    return md([[i.replace("no_tumor", "no tumor"), *(f"{BREAK[sp].loc[i, m] * 100:.1f}" for m in ms)] for i in BREAK[sp].index if "other" not in i or i.startswith("meningioma")], ["Group, Dice in %", *(name(m).strip("*") if m != FINAL else "Final" for m in ms[:-1]), "M4 (upper bound)"])


def runs_table():
    """Every training run, finished or not."""
    rec = []
    for d in sorted(RUNS.iterdir()):
        m, s = d.name.rsplit("_s", 1); done = d / "done.json"; ep = len(pd.read_csv(d / "log.csv")); r = dict(model=m, seed=int(s), epochs=ep, status="finished" if done.exists() else "unfinished")
        if done.exists(): j = json.loads(done.read_text()); r.update(best_epoch=j["best_epoch"] + 1, val_dice=j["val"]["dice"], minutes=j["minutes"], peak_training_memory_mb=j.get("peak_mb"))
        rec.append(r)
    pd.DataFrame(rec).to_csv(T / "all_runs.csv", index=False, float_format="%.5f")


def images_table():
    """One long per-image table for all models, seeds and splits. Large, so it stays in outputs/."""
    out = REPO / "outputs/ablation"; out.mkdir(exist_ok=True)
    pd.concat([pd.read_csv(f).assign(split=sp, model=f.stem.rsplit("_s", 1)[0], seed=int(f.stem.rsplit("_s", 1)[1])) for sp, d in EVAL.items() for f in sorted(d.glob("*.csv"))], ignore_index=True).to_csv(out / "images.csv", index=False)


def simple(f, cols):
    d = pd.read_csv(T / f); return md([[fn(r) for _, fn in cols] for r in d.to_dict("records")], [c for c, _ in cols])


def ci(r, a, lo, hi): return "–" if pd.isna(r[a]) else f"{r[a] * 100:+.2f} ({r[lo] * 100:+.2f} to {r[hi] * 100:+.2f})"


if __name__ == "__main__":
    runs_table(); images_table(); pc = lambda k: lambda r: f"{r[k] * 100:.2f}%"
    parts = dict(
        scores_main=scores(["M0", "M1", "M2", "M3", "M4"]), changes_main=changes([("M1", "M0"), ("M2", "M0"), ("M3", "M0"), ("M3", "M2"), ("M4", "M3")]), m5=m5(),
        changes_path=changes([("R-film", "M2"), ("R-loc", "M2"), ("M3", "M2")]), scores_path=scores(["M2", "R-film", "R-loc", "M3"]), changes_shuffle=changes([("M3", "M6")]),
        true_hints=simple("validation_true_hints.csv", [("Answer replaced by the truth in M3", lambda r: r["hint"]), ("Validation Dice", pc("dice")), ("Change (95% interval)", lambda r: ci(r, "diff", "low", "high"))]), hints=hints(), gate=gate(),
        scores_res=scores(["M0", "A-blur", "A-512"]), changes_res=changes([("A-blur", "M0"), ("A-512", "M0"), ("A-blur", "A-512")]), scores_loc=scores(["M3", "B-loss", "B-head", "B-both", "M2", "B-M2"]), changes_loc=changes([("B-loss", "M3"), ("B-head", "M3"), ("B-both", "M3"), ("B-M2", "M2"), ("B-both", "B-M2")]),
        scores_hard=scores(["M0", "C-type", "C-hard-M0", "M3", "C-hard-M3"]), changes_hard=changes([("C-type", "M0"), ("C-hard-M0", "M0"), ("C-hard-M3", "M3")]),
        scores_zoom=scores(["M0", "D-zoom", "D-detail", "D-zoom@M2-hints", "D-zoom@M3-hints", "D-detail@M3-hints", "D-zoom@B-M2-hints", "D-zoom@B-both-mask", FINAL, "D-zoom@true", "D-detail@true"]),
        changes_zoom=changes([("D-zoom", "M0"), ("D-detail", "M0"), ("D-zoom@M3-hints", "M0"), ("D-zoom@M3-hints", "D-zoom@M2-hints"), (FINAL, "D-zoom"), (FINAL, "D-zoom@M3-hints"), (FINAL, "D-zoom@B-M2-hints"), (FINAL, "D-zoom@B-both-mask"), (FINAL, "M0")]),
        two=simple("validation_two_networks.csv", [("Model, validation", lambda r: r["model"]), ("Dice", pc("dice")), ("Glioma Dice", pc("dice_glioma")), ("Missed", lambda r: f"{r['missed']:.1f}"), ("Final pipeline minus this (95% interval)", lambda r: ci(r, *(f"final_minus_this_{k}" for k in ("diff", "low", "high"))))]),
        cost=simple("model_cost.csv", [("Model", lambda r: name(r["model"])), ("Parameters (M)", lambda r: f"{r['params_m']:.1f}"), ("GFLOPs per image", lambda r: f"{r['gflops']:.1f}"), ("Time per image (ms)", lambda r: f"{r['ms_per_image']:.1f}"), ("Extra GPU memory (MB)", lambda r: f"{r['extra_memory_mb']:.0f}"), ("Training (min)", lambda r: f"{r['train_minutes']:.0f}")]),
        break_test=breakdown("test"), break_val=breakdown("val"))
    text = (REPO / "results/ablation_template.md").read_text(encoding="utf-8")
    for k, v in parts.items(): assert text.count(f"{{{{{k}}}}}") == 1, k; text = text.replace(f"{{{{{k}}}}}", v.strip())
    assert "{{" not in text; (REPO / "results/ABLATION.md").write_text(text, encoding="utf-8", newline="\n"); print("wrote results/ABLATION.md,", len(text.splitlines()), "lines")
