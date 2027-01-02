"""Ablation measurements that need the trained checkpoints but no training. Validation images only.

Writes to results/tables/: model_cost.csv, routing_strength.csv, validation_true_hints.csv, validation_two_networks.csv.
Run with nothing else on the GPU, or the times are wrong: .venv/Scripts/python.exe -X utf8 results/measure_models.py
"""
import json, os, statistics, time
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
for k in ("DRS_RUN_TEST", "DRS_SMOKE_TEST", "DRS_RUN_IDS"): os.environ.pop(k, None)
REPO = Path(__file__).resolve().parents[1]; os.chdir(REPO); TABLES = REPO / "results/tables"

# The model and data code lives in the notebook. Only its definition cells run here, never training or the test evaluation.
NEED = ("import importlib.util", "TYPES = [", "def pad_square", "from scipy.sparse import", "from sklearn.model_selection", "G = dict(", "ALL = (1,", "def dice_loss", "DIAG =", "def to_frame", "MARGIN, MIN_SIDE")
cells = ["".join(c["source"]) for c in json.loads((REPO / "notebooks/decompose_route_segment.ipynb").read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
for start in NEED:
    hit = [c for c in cells if c.startswith(start)]; assert len(hit) == 1, start
    exec(compile(hit[0], start, "exec"), globals())
assert not RUN_TEST
from torch.utils.flop_counter import FlopCounterMode

VAL = IDX["val"]; TUM = df.tumor.values[VAL] == 1; PAIR = ("B-both", "D-zoom")


def boot(d, draws=10_000):
    rng = np.random.default_rng(0); m = np.concatenate([d[rng.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(draws // 500)])
    return dict(diff=d.mean(), low=np.percentile(m, 2.5), high=np.percentile(m, 97.5))


@torch.no_grad()
def cost():
    names = ["M0", "M1", "M2", "M3", "R-film", "R-loc", "B-loss", "B-head", "B-both", "B-M2", "D-zoom", "D-detail", "A-512", "A-blur"]
    rows = {n: dict(model=n) for n in names}; nets = {}; ms = {n: [] for n in names}
    for n in names:
        m = nets[n] = load_run(n, 0).eval(); o = m.opt
        b = get_batch(VAL[:1], opt=o, boxes=torch.tensor([[128., 128., 96.]], device=DEV) if o["crop"] else None)
        with FlopCounterMode(display=False) as fc: m(b)
        torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        with torch.autocast("cuda", dtype=torch.float16): m(b)
        done = [json.loads((RUNS / f"{n}_s{s}" / "done.json").read_text()) for s in SEEDS]
        rows[n].update(params_m=sum(p.numel() for p in m.parameters()) / 1e6, gflops=fc.get_total_flops() / 1e9, extra_memory_mb=(torch.cuda.max_memory_allocated() - base) / 2**20,
                       train_minutes=statistics.median(d["minutes"] for d in done), input=o["size"]); nets[n] = (m, b)
    for r in range(4):                                   # models take turns, so a change of GPU speed hits all of them; round 0 is warm-up
        for n, (m, b) in nets.items():
            for i in range(60):
                torch.cuda.synchronize(); t = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.float16): m(b)
                torch.cuda.synchronize()
                if r and i >= 10: ms[n].append((time.perf_counter() - t) * 1e3)
    for n in names: rows[n]["ms_per_image"] = statistics.median(ms[n])
    a, z = (rows[n] for n in PAIR); both = {k: a[k] + z[k] for k in ("params_m", "gflops", "train_minutes", "ms_per_image")}
    return pd.DataFrame([*rows.values(), dict(model="D-zoom@B-both-hints", input=256, extra_memory_mb=max(a["extra_memory_mb"], z["extra_memory_mb"]), **both)])


@torch.no_grad()
def routing_strength():
    """Learned attention weight per decoder stage, and how far FiLM moves the scale from 1, averaged over validation images."""
    rows = []
    for n in ("M3", "R-film", "R-loc", "B-both", "M4"):
        for s in SEEDS:
            m = load_run(n, s).eval(); r = dict(model=n, seed=s)
            if hasattr(m, "alpha"): r.update({f"attention_{i + 1}": float(a) for i, a in enumerate(m.alpha)})
            if m.film_heads:
                _, ans = predict(m, VAL, with_hd=False, keep_answers=True); film = m.film(torch.cat([ans[k].float() for k in m.film_heads], 1)).split([2 * d for d in DEC], 1)
                r.update({f"film_scale_{i + 1}": float(f.chunk(2, 1)[0].abs().mean()) for i, f in enumerate(film)})
            rows.append(r)
    return pd.DataFrame(rows)


@torch.no_grad()
def true_hints():
    """M3 with one routed answer at a time replaced by the truth. An upper bound per hint for the decoder as trained."""
    idx = VAL[TUM]; base, res = [], {k: [] for k in ("T2 type", "T3 plane", "T4 location", "T5 size", "all four")}
    for s in SEEDS:
        m = load_run("M3", s); t, ans = predict(m, idx, with_hd=False, keep_answers=True); base.append(t.dice)
        bs = [get_batch(idx[k:k + 64], opt=m.opt) for k in range(0, len(idx), 64)]
        true = {2: torch.cat([F.one_hot(b["type"], 4) for b in bs]).float(), 3: torch.cat([F.one_hot(b["plane"], 3) for b in bs]).float(), 5: torch.cat([F.one_hot(b["size"], 3) for b in bs]).float(), 4: torch.cat([b["heat"] for b in bs])}
        for name in res:
            ks = (2, 3, 4, 5) if name == "all four" else (int(name[1]),); res[name].append(predict(m, idx, with_hd=False, override={**ans, **{k: true[k] for k in ks}})[0].dice)
    b = np.mean(base, 0); return pd.DataFrame([dict(hint="none (M3)", dice=b.mean())] + [dict(hint=k, dice=np.mean(v), **boot(np.mean(v, 0) - b)) for k, v in res.items()])


@torch.no_grad()
def two_networks():
    """Is the final pipeline better than simply averaging two networks of the same kind? Each pair averages two seeds."""
    def prob(n, s):
        m = load_run(n, s).eval(); out = []
        for k in range(0, len(VAL), 64):
            b = get_batch(VAL[k:k + 64], opt=m.opt)
            with torch.autocast("cuda", dtype=torch.float16): out.append(m(b)["seg"])
        return torch.cat(out).float().sigmoid()[:, 0]
    truth = G["mask"][torch.as_tensor(VAL, device=DEV)] > 0
    def score(ps):
        d, a = [], []
        for p in ps: d.append(overlap(p > CFG["mask_threshold"], truth)[0].cpu().numpy()); a.append((p > CFG["mask_threshold"]).sum((1, 2)).cpu().numpy())
        return np.stack(d), np.stack(a)
    got = {}
    for n in ("M0", "M2", "B-both"):
        p = [prob(n, s) for s in SEEDS]; got[f"{n}, one network"] = score(p); got[f"{n}, two averaged"] = score([(p[i] + p[j]) / 2 for i, j in ((0, 1), (1, 2), (2, 0))])
    t = [look_twice("B-both", "D-zoom", s, VAL, "hints", with_hd=False) for s in SEEDS]; got["Final pipeline"] = (np.stack([x.dice for x in t]), np.stack([x.pred_area for x in t]))
    f = got["Final pipeline"][0][:, TUM].mean(0); g = df.type.values[VAL] == 0
    return pd.DataFrame([dict(model=k, networks=1 if "one" in k else 2, dice=d[:, TUM].mean(), dice_glioma=d[:, g].mean(), missed=(a[:, TUM] == 0).sum(1).mean(), fpr=(a[:, ~TUM] > 0).mean(),
                              **({f"final_minus_this_{q}": v for q, v in boot(f - d[:, TUM].mean(0)).items()} if k != "Final pipeline" else {})) for k, (d, a) in got.items()])


if __name__ == "__main__":
    for name, fn in (("model_cost", cost), ("routing_strength", routing_strength), ("validation_true_hints", true_hints), ("validation_two_networks", two_networks)):
        t0 = time.time(); r = fn(); r.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.5f"); print(f"\n== {name} ({time.time() - t0:.0f} s)"); print(r.round(4).to_string(index=False), flush=True); torch.cuda.empty_cache()
