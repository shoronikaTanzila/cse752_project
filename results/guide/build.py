"""Builds results/PROJECT_GUIDE.pdf from the result tables, the panels of images.py and the diagrams of draw.py.

Run images.py first. Numbers in tables and charts are read from results/tables; the page is printed with headless Edge.
"""
import json, subprocess, sys, tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import draw as d
from text import chapters

ROOT, OUT, TAB = d.ROOT, d.OUT, d.ROOT / "results/tables"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FINAL = "D-zoom@B-both-hints"
F = json.loads((OUT / "facts.json").read_text())
read = lambda n, **k: pd.read_csv(TAB / f"{n}.csv", **k)
TEST, VAL = (read(n).groupby("model").mean(numeric_only=True) for n in ("per_run", "validation_per_run"))
SD = read("per_run").groupby("model").dice.std()
PT, PV = (read(n).set_index("comparison") for n in ("paired_comparisons", "validation_paired_comparisons"))
COST, GROUP, RUNS = read("model_cost").set_index("model"), read("dice_breakdown", index_col=0) * 100, read("all_runs")
num = lambda x, n=2: f"{x:.{n}f}".replace("-", "−")
sgn = lambda x, n=2: f"{x:+.{n}f}".replace("-", "−")


class N:
    """Number lookups used by the text."""
    t = staticmethod(lambda m: f"{TEST.dice[m] * 100:.2f}%")
    v = staticmethod(lambda m: f"{VAL.dice[m] * 100:.2f}%")
    miss = staticmethod(lambda m: f"{TEST.missed[m]:.1f}")
    g = staticmethod(lambda k, m: f"{GROUP.loc[k, m]:.1f}%")
    F, num, sgn = F, num, sgn

    @staticmethod
    def ci(c, val=False): r = (PV if val else PT).loc[c]; return f"{num(r.low * 100)} to {num(r.high * 100)}"
    @staticmethod
    def dt(c, val=False): r = (PV if val else PT).loc[c]; return f"{sgn(r['diff'] * 100)} points ({N.ci(c, val)})"
    @staticmethod
    def seeds(c): return ", ".join(sgn(float(x) * 100) for x in PT.loc[c].per_seed.split(","))


def train_minutes(m):
    if "@" in m: a, b = m.split("@"); b = b.rsplit("-", 1)[0]; return train_minutes(a) + train_minutes(b)
    return COST.train_minutes[m] if m in COST.index else RUNS[RUNS.model == m].minutes.mean()


def results(new, old, train=True, cost=True, label=None):
    """Result table of one experiment against the model it was added to."""
    L = label or {}; rows = []
    def row(n, a, b, f, better, unit=""):
        x, y = f(a), f(b); diff = float(f"{x:.4f}") - float(f"{y:.4f}"); k = 1 if "missed" in n or "HD95" in n else 2; good = "" if abs(diff) < .005 or not better else ("good" if diff * better > 0 else "bad")
        rows.append(f'<tr><td>{n}</td><td>{num(y, k)}{unit}</td><td><b>{num(x, k)}{unit}</b></td><td class="{good}">{sgn(diff, k) if abs(diff) >= 10 ** -k / 2 else "0"}</td></tr>')
    row("Dice, validation", new, old, lambda m: VAL.dice[m] * 100, 1, "%"); row("Dice, test", new, old, lambda m: TEST.dice[m] * 100, 1, "%"); row("IoU, test", new, old, lambda m: TEST.iou[m] * 100, 1, "%")
    row("Glioma Dice, test", new, old, lambda m: TEST.dice_glioma[m] * 100, 1, "%"); row("Boundary error (HD95), test, pixels", new, old, lambda m: TEST.hd95[m], -1); row("Tumors missed, test, of 860", new, old, lambda m: TEST.missed[m], -1)
    if TEST.fpr[[new, old]].notna().all(): row("False alarms on healthy, test", new, old, lambda m: TEST.fpr[m] * 100, -1, "%")
    if train: rows.append(f"<tr><td>Training time, minutes, typical run</td><td>{train_minutes(old):.0f}</td><td><b>{train_minutes(new):.0f}</b></td><td>{sgn(round(train_minutes(new)) - round(train_minutes(old)), 0) if round(train_minutes(new)) != round(train_minutes(old)) else '0'}</td></tr>")
    if cost and new in COST.index and old in COST.index:
        a, b = COST.loc[new], COST.loc[old]; rows.append(f"<tr><td>Parameters, millions</td><td>{b.params_m:.1f}</td><td><b>{a.params_m:.1f}</b></td><td>{sgn(a.params_m - b.params_m, 1) if abs(a.params_m - b.params_m) >= .05 else '+0.1' if a.params_m - b.params_m > .03 else '0'}</td></tr>")
        rows.append(f"<tr><td>Network time per image, milliseconds</td><td>{b.ms_per_image:.1f}</td><td><b>{a.ms_per_image:.1f}</b></td><td>{sgn(a.ms_per_image - b.ms_per_image, 1) if abs(a.ms_per_image - b.ms_per_image) >= .05 else '0'}</td></tr>")
    return f'<table class="res"><tr><th>Mean of 3 runs</th><th>{L.get(old, old)}</th><th>{L.get(new, new)}</th><th>Change</th></tr>{"".join(rows)}</table>'


def verdict(c, say, kind=None):
    r = PT.loc[c]; kind = kind or ("yes" if r.low > 0 else "no" if r.high < 0 else "flat"); word = {"yes": "Measurable gain", "no": "Measurable loss", "flat": "No measurable change"}[kind]
    return f'<div class="verdict {kind}"><b>{word} on test: {N.dt(c)}.</b> {say}</div>'


def img(name, cap="", w=100): return f'<figure><img src="{name}" style="width:{w}%"><figcaption>{cap}</figcaption></figure>' if cap else f'<img src="{name}" style="width:{w}%">'
def fig(svg, cap): return f"<figure>{svg}<figcaption>{cap}</figcaption></figure>"
def strip(m, cap): return img(f"strip_{m.replace('@', '_')}.png", cap)
def wl(wins, losses): li = lambda v: "".join(f"<li>{x}</li>" for x in v); return f'<div class="wl"><div><h4>Gains</h4><ul>{li(wins)}</ul></div><div><h4>Losses and costs</h4><ul>{li(losses)}</ul></div></div>'


SCORES = [("M0: plain U-Net", "M0"), ("M1: + type task", "M1"), ("M2: six helper tasks", "M2"), ("M3: answers routed", "M3"), ("R-film: class answers only", "R-film"), ("R-loc: location only", "R-loc"),
          ("A-512: 512 × 512 input", "A-512"), ("A-blur: enlarged input", "A-blur"), ("B-loss: new location loss", "B-loss"), ("B-head: finer location map", "B-head"), ("B-both: both", "B-both"), ("B-M2: both, no routing", "B-M2"),
          ("C-hard-M0: hard images more often", "C-hard-M0"), ("C-hard-M3: same, on M3", "C-hard-M3"), ("C-type: gliomas more often", "C-type"), ("D-zoom: second look", "D-zoom"), ("D-detail: sharper second look", "D-detail"), ("Final pipeline", FINAL)]


def score(upto, hi=None):
    hi = hi or [upto]; k = [m for _, m in SCORES].index(upto) + 1
    return img(d.scoreboard(upto.replace("@", "_"), [(l, TEST.dice[m] * 100, VAL.dice[m] * 100, m) for l, m in SCORES[:k]], hi))


def iv(name, pairs, title): return img(d.intervals(name, [(l, *(PT.loc[c, ["diff", "low", "high"]].astype(float) * 100)) for l, c in pairs], title))


CSS = """
@page { size: A4; margin: 15mm 15mm 16mm; @bottom-right { content: counter(page); font: 9pt 'Segoe UI'; color: #666 } @bottom-left { content: 'Decompose, Route, Segment: project guide'; font: 9pt 'Segoe UI'; color: #666 } }
* { box-sizing: border-box } body { font: 10.4pt/1.46 'Segoe UI', sans-serif; color: #191919; margin: 0; -webkit-print-color-adjust: exact }
h1 { font-size: 25pt; line-height: 1.15; margin: 0 0 3mm; font-weight: 600 } h2 { font-size: 18pt; line-height: 1.2; margin: 0 0 3mm; font-weight: 600; break-before: page; break-after: avoid }
h3 { font-size: 12.8pt; margin: 6mm 0 1.6mm; font-weight: 600; break-after: avoid } h4 { font-size: 10.4pt; margin: 0 0 1mm; break-after: avoid } p { margin: 0 0 2.6mm; orphans: 3; widows: 3 } ul, ol { margin: 0 0 2.6mm; padding-left: 5.5mm } li { margin-bottom: 1mm }
.q { font-size: 12pt; color: #444; margin-bottom: 4mm } figure { margin: 3mm 0 4mm; break-inside: avoid; text-align: center } figcaption { font-size: 8.8pt; line-height: 1.4; color: #555; text-align: left; margin-top: 1.4mm } img { display: block; margin: 0 auto } svg { display: block; width: 100%; font-family: 'Segoe UI' }
table { border-collapse: collapse; width: 100%; font-size: 9.4pt; line-height: 1.38; margin: 2mm 0 4mm } tr { break-inside: avoid } th { text-align: left; font-weight: 600; border-bottom: 1.2px solid #888; padding: 1.1mm 2mm 1.1mm 0; vertical-align: bottom } td { border-bottom: .6px solid #ddd; padding: 1.1mm 2mm 1.1mm 0; vertical-align: top }
.res { break-inside: avoid } .res td:not(:first-child), .res th:not(:first-child), .num td:not(:first-child), .num th:not(:first-child) { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums } .good { color: #00704f; font-weight: 600 } .bad { color: #b93a10; font-weight: 600 }
.verdict { background: #f1f1f1; padding: 2.6mm 3.6mm; margin: 2mm 0 4mm; break-inside: avoid; border-radius: 1.2mm } .verdict.yes { background: #dcf5ef } .verdict.no { background: #ffe6d8 } .note { background: #eef4fb; padding: 2.6mm 3.6mm; margin: 2mm 0 4mm; break-inside: avoid; border-radius: 1.2mm } .note p:last-child { margin: 0 }
.wl { display: grid; grid-template-columns: 1fr 1fr; gap: 7mm; margin: 1mm 0 3mm; break-inside: avoid } .wl ul { margin: 0 }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 7mm; align-items: start; break-inside: avoid } .stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5mm; margin: 5mm 0; break-inside: avoid } .stats b { display: block; font-size: 17pt; line-height: 1.2; font-weight: 600 } .stats span { font-size: 9pt; color: #555; display: block; line-height: 1.35 }
.pipe { display: grid; grid-template-columns: repeat(6, 1fr); gap: 5.5mm 6mm; margin: 2mm 0 } .pipe div { position: relative; font-size: 8.6pt; line-height: 1.32; text-align: left } .pipe img { width: 100%; border: 1px solid #bbb } .pipe div:not(:last-child)::after { content: '→'; position: absolute; right: -5.2mm; top: 8.5mm; font-size: 13pt; color: #555 } .pipe b { display: block; margin-top: 1mm }
.band { display: grid; grid-template-columns: 2fr 1fr 2fr 1fr; gap: 6mm; font-size: 9pt; font-weight: 600; text-align: center } .band span { padding: 1mm; border-radius: 1mm } a { color: inherit; text-decoration: none } .toc { columns: 3; column-gap: 6mm; font-size: 9.5pt } .toc p { margin: 0 0 1.2mm; break-inside: avoid }
"""


def main():
    kit = dict(N=N, d=d, img=img, fig=fig, strip=strip, wl=wl, score=score, iv=iv, results=results, verdict=verdict, FINAL=FINAL, TEST=TEST, VAL=VAL, SD=SD, PT=PT, PV=PV, COST=COST, GROUP=GROUP, RUNS=RUNS, train_minutes=train_minutes, read=read, ROOT=ROOT)
    page = OUT / "guide.html"; page.write_text(f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Decompose, Route, Segment: project guide</title><style>{CSS}</style><body>{chapters(**kit)}</body></html>', encoding="utf-8")
    pdf = ROOT / "results/PROJECT_GUIDE.pdf"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", f"--user-data-dir={tmp}", "--no-pdf-header-footer", "--generate-pdf-document-outline", f"--print-to-pdf={pdf}", page.as_uri()], check=True, timeout=100, capture_output=True)
    print(pdf, pdf.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
