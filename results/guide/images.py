"""Image panels and data facts for the project guide. Training and validation images only, no training, test set not touched.

Needs the dataset, the trained checkpoints and a GPU. Writes outputs/guide/*.png and facts.json, which build.py puts in the PDF.
Run: .venv/Scripts/python.exe -X utf8 results/guide/images.py
"""
import json, os
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
for k in ("DRS_RUN_TEST", "DRS_SMOKE_TEST", "DRS_RUN_IDS"): os.environ.pop(k, None)
REPO = Path(__file__).resolve().parents[2]; os.chdir(REPO); DEST = REPO / "outputs/guide"; DEST.mkdir(exist_ok=True)
# Only the notebook's definition cells run here, so every panel shows what the experiments really used.
NEED = ("import importlib.util", "TYPES = [", "def pad_square", "from scipy.sparse import", "from sklearn.model_selection", "G = dict(", "ALL = (1,", "def dice_loss", "DIAG =", "def to_frame", "MARGIN, MIN_SIDE")
cells = ["".join(c["source"]) for c in json.loads((REPO / "notebooks/decompose_route_segment.ipynb").read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
for start in NEED:
    hit = [c for c in cells if c.startswith(start)]; assert len(hit) == 1, start
    exec(compile(hit[0], start, "exec"), globals())
assert not RUN_TEST

TRUE, PRED, BOX = "#00b894", "#f47230", "#ffd23f"
VIEW = 110                                                 # side of the closer view in the comparison strips, pixels
VAL, EVAL = IDX["val"], OUT / "smoke/eval_check/eval"
plt.rcParams.update({"font.size": 9, "font.family": "Segoe UI", "figure.facecolor": "white"})
F_ = {}                                                    # facts for the text

def save(fig, name): fig.savefig(DEST / f"{name}.png", dpi=190, bbox_inches="tight", pad_inches=.04); plt.close(fig)
def tile(a, im, title="", **k): a.imshow(im, **{"cmap": "gray", **k}); a.set_xticks([]); a.set_yticks([]); a.set_title(title, fontsize=8.5); [s.set_visible(False) for s in a.spines.values()]
def line(a, m, c, lw=1.5, ls="-"):
    m = np.asarray(m, float)
    if m.any(): a.contour(m, [.5], colors=[c], linewidths=lw, linestyles=[ls])
def rect(a, b, c=BOX, lw=1.5, ls="-"): a.add_patch(plt.Rectangle((b[0] - b[2] / 2, b[1] - b[2] / 2), b[2], b[2], fill=False, ec=c, lw=lw, ls=ls))
def raw(p): return cv2.imdecode(np.fromfile(DATA / p, np.uint8), cv2.IMREAD_GRAYSCALE)
def table(name, seed=0): return pd.read_csv(EVAL / f"{name}_s{seed}.csv")
def drawn(name, seed=0): return np.unpackbits(np.load(EVAL / f"{name}_s{seed}.npz")["masks"], axis=-1).astype(bool)


def data_facts():
    d = df.assign(square=df.width == df.height, kind=df.type.map(dict(enumerate(TYPES))))
    F_.update(counts=pd.crosstab(d.part, d.kind).to_dict("index"), planes=pd.crosstab(d.part, d.plane.map(dict(enumerate(PLANES)))).to_dict("index"), not_square=int((~d.square).sum()),
              side_min=int(d[["width", "height"]].min().min()), side_max=int(d[["width", "height"]].max().max()), is512=int((d.native == "512x512").sum()), images=len(d),
              native=(d.native.ne("512x512").groupby([d.split, d.kind]).mean() * 100).unstack().to_dict("index"), cuts=[float(c) for c in SIZE_CUTS],
              dup_pairs=len(ii) // 2, leak=int(leak.sum()), leak_exact=int(exact), groups=int((df.groupby("group").size() > 1).sum()),
              area_share=float((df.area[df.tumor == 1] / CFG["size"] ** 2).median() * 100), areas=df.area[(df.part == "train") & (df.tumor == 1)].tolist())
    tr = (df.part == "train").values; F_["sides"] = [float(np.median(TRUE_BOX[tr & (df["size"].values == c), 2])) for c in range(3)]


def preprocessing():
    t = df[(df.part == "train")]; r = t.width / t.height; r = np.maximum(r, 1 / r)
    pick = [r[t.tumor == 1].idxmax(), t[(t.tumor == 1) & (t.native == "512x512")].index[0], t[(t.tumor == 0)].assign(s=t.width * t.height).s.idxmin()]
    fig, ax = plt.subplots(3, 4, figsize=(7.6, 5.9), layout="constrained")
    for row, i in zip(ax, pick):
        im = raw(df.path[i]); sq = pad_square(im); big = sq.shape[0]
        tile(row[0], im, f"1. original, {im.shape[1]} × {im.shape[0]}"); tile(row[1], sq, f"2. padded to square, {big} × {big}"); tile(row[2], IMAGES[i], "3. resized, 256 × 256")
        tile(row[3], IMAGES[i], "4. with its true mask" if df.tumor[i] else "4. healthy: empty mask"); line(row[3], MASKS[i], TRUE)
        for a, n in ((row[0], big), (row[1], big)): a.set_xlim(-.5 - (n - im.shape[1]) / 2 * (a is row[0]), n - .5 - (n - im.shape[1]) / 2 * (a is row[0])); a.set_ylim(n - .5 - (n - im.shape[0]) / 2 * (a is row[0]), -.5 - (n - im.shape[0]) / 2 * (a is row[0]))
    save(fig, "preprocessing")


def duplicates():
    lo = np.stack([cv2.resize(i, (64, 64), interpolation=cv2.INTER_AREA) for i in IMAGES]).reshape(len(df), -1).astype(np.float32); lo -= lo.mean(1, keepdims=True); lo /= np.linalg.norm(lo, axis=1, keepdims=True)
    k = (ii < jj) & ~is_test[ii] & ~is_test[jj]; a, b = ii[k], jj[k]; c = (lo[a] * lo[b]).sum(1); same = df.sha256.values[a] == df.sha256.values[b]
    order = np.argsort(c); near = order[len(order) // 20]; F_["near_corr"] = float(c[near])        # a near pair close to the limit
    fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.2), layout="constrained")
    for p, (q, n) in enumerate(((np.flatnonzero(same)[0], "exact copy"), (near, f"near copy, {c[near] * 100:.1f}% alike"))):
        tile(ax[2 * p], IMAGES[a[q]], f"{n}: image A"); tile(ax[2 * p + 1], IMAGES[b[q]], "image B")
    save(fig, "duplicates")


def augmentation(i):
    fig, ax = plt.subplots(1, 6, figsize=(7.6, 1.5), layout="constrained"); tile(ax[0], IMAGES[i], "stored image"); line(ax[0], MASKS[i], TRUE, 1)
    for s, a in enumerate(ax[1:]):
        b = get_batch([i], torch.Generator().manual_seed(s)); tile(a, (b["x"] * STD + MEAN)[0, 0].cpu(), f"epoch {s + 1}", vmin=0, vmax=1); line(a, b["mask"][0, 0].cpu(), TRUE, 1)
    save(fig, "augmentation")


def targets(i):
    b = get_batch([i]); fine = derived_targets(b["mask"], 4)[0][0, 0].cpu(); heat = b["heat"][0, 0].cpu()
    fig, ax = plt.subplots(1, 5, figsize=(7.6, 1.75), layout="constrained")
    tile(ax[0], IMAGES[i], "image"); tile(ax[1], MASKS[i], "mask: the main target"); tile(ax[2], heat, "T4 location, 32 × 32", cmap="Blues", vmin=0, vmax=1); tile(ax[3], fine, "T4 finer, 64 × 64", cmap="Blues", vmin=0, vmax=1); tile(ax[4], b["edge"][0, 0].cpu(), "T6 edges, 128 × 128")
    for a in ax[2:4]: [s.set_visible(True) for s in a.spines.values()]
    save(fig, "targets"); F_["target"] = dict(type=TYPES[df.type[i]], plane=PLANES[df.plane[i]], size=SIZES[df["size"][i]], area=int(df.area[i]))


def follow():
    """Five validation images followed through every experiment, chosen by rule from the seed 0 scores of M0 and the final pipeline."""
    a, z = table("M0"), table(HEADLINE); assert (a.idx == z.idx).all() and (a.idx.values == VAL).all(); t = a.tumor == 1; g = z.dice - a.dice
    med = (a.dice - a.dice[t].median()).abs() + (z.dice - z.dice[t].median()).abs()
    found = t & a.dice.between(.2, .7)
    return {"missed by M0": z.dice[t & (a.pred_area == 0)].idxmax(), "typical": med[t].idxmin(), "badly drawn by M0": g[found].idxmax(), "final is worse": g[t].idxmin(), "healthy, false alarm": a.pred_area[~t].idxmax()}


def strips(pos):
    F_["follow"] = {}
    for n in ("M0", "M1", "M2", "M3", "M4", "B-both", "C-hard-M3", "A-512", "D-zoom", HEADLINE):
        t, ms = table(n), drawn(n); fig, ax = plt.subplots(1, 5, figsize=(7.6, 1.78), layout="constrained"); F_["follow"][n] = {}
        for a, (why, p) in zip(ax, pos.items()):
            r = t.loc[p]; assert r.idx == VAL[p]; i = VAL[p]
            res = f"Dice {r.dice * 100:.0f}%" if r.tumor else ("no false alarm" if r.pred_area == 0 else f"false alarm, {int(r.pred_area)} px")
            if r.tumor and r.pred_area == 0: res = "missed, 0%"
            tile(a, IMAGES[i], f"{why}\n{res}"); line(a, MASKS[i], TRUE, 1.3)
            if r.tumor: c = np.clip(TRUE_BOX[i][:2], VIEW / 2, 255 - VIEW / 2); a.set_xlim(c[0] - VIEW / 2, c[0] + VIEW / 2); a.set_ylim(c[1] + VIEW / 2, c[1] - VIEW / 2)     # closer view, for reading only
            line(a, ms[p], PRED, 1.3, "-" if not r.tumor else (0, (3, 1.5))); F_["follow"][n][why] = res
        save(fig, "strip_" + n.replace("@", "_"))
    F_["follow_info"] = {w: dict(type=TYPES[df.type[VAL[p]]], plane=PLANES[df.plane[VAL[p]]], area=int(df.area[VAL[p]])) for w, p in pos.items()}


@torch.no_grad()
def features(p):
    """What each stage of the trained baseline responds to: mean absolute activation."""
    m = load_run("M0", 0).eval(); b = get_batch([VAL[p]]); got = []; hooks = [d.register_forward_hook(lambda _m, _i, o: got.append(o)) for d in m.dec]
    enc = m.encoder(b["x"]); out = m(b)["seg"].sigmoid()[0, 0].cpu(); [h.remove() for h in hooks]
    fig, ax = plt.subplots(2, 6, figsize=(7.6, 2.95), layout="constrained")
    tile(ax[0, 0], IMAGES[VAL[p]], "input\n256 × 256")
    for k, f in enumerate(enc[1:]): tile(ax[0, k + 1], f[0].abs().mean(0).cpu(), f"encoder {k + 1}\n{f.shape[1]} maps, {f.shape[-1]} × {f.shape[-1]}", cmap="magma")
    for k, f in enumerate(got): tile(ax[1, k], f[0].abs().mean(0).cpu(), f"decoder {k + 1}\n{f.shape[1]} maps, {f.shape[-1]} × {f.shape[-1]}", cmap="magma")
    tile(ax[1, 5], out, "output: tumor\nprobability", vmin=0, vmax=1); save(fig, "features")


@torch.no_grad()
def heatmaps(pos):
    keys = list(pos)[:4]; fig, ax = plt.subplots(2, 4, figsize=(7.6, 4.1), layout="constrained")
    for row, n in zip(ax, ("M3", "B-both")):
        m = load_run(n, 0).eval(); t = table(n)
        for a, w in zip(row, keys):
            i = VAL[pos[w]]; h = m(get_batch([i], opt=m.opt))["T4"].sigmoid()[0, 0].cpu().numpy(); c = mask_center(G["mask"][[i]][:, None].float())[0].cpu(); r = t.loc[pos[w]]
            tile(a, IMAGES[i], f"{w}\noff by {r.T4_err:.0f} px"); a.imshow(h / h.max(), cmap="inferno", alpha=.55, extent=(-.5, 255.5, 255.5, -.5)); a.plot(*c, "o", ms=7, mfc="none", mec=TRUE, mew=2); a.plot(r.T4_x, r.T4_y, "x", ms=6, color="white", mew=2)
        row[0].set_ylabel({"M3": "M3: 32 × 32 map", "B-both": "B-both: 64 × 64 map"}[n])
    save(fig, "heatmaps")


def crop_training(i):
    fig, ax = plt.subplots(1, 5, figsize=(7.6, 1.75), layout="constrained"); tb = box_around(TRUE_BOX[[i]]); tile(ax[0], IMAGES[i], "true box (yellow)\nand 4 shifted ones"); rect(ax[0], tb[0]); line(ax[0], MASKS[i], TRUE, 1)
    for s, a in enumerate(ax[1:]):
        bx = train_boxes(np.array([i]), torch.Generator().manual_seed(s + 3)); rect(ax[0], bx[0].cpu().numpy(), PRED, .9); b = get_batch([i], opt=VARIANTS["D-zoom"], boxes=bx)
        tile(a, (b["x"] * STD + MEAN)[0, 0].cpu(), f"training crop {s + 1}\n{bx[0, 2]:.0f} px → 256 px", vmin=0, vmax=1); line(a, b["mask"][0, 0].cpu(), TRUE, 1)
    save(fig, "crop_training")
    b1, b2 = (get_batch([i], opt=VARIANTS[n], boxes=torch.tensor(tb, device=DEV, dtype=torch.float32)) for n in ("D-zoom", "D-detail")); fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.5), layout="constrained")
    for a, b, n in zip(ax, (b1, b2), ("D-zoom: cut from the 256 image", "D-detail: cut from the 512 image")): tile(a, (b["x"] * STD + MEAN)[0, 0].cpu(), n, vmin=0, vmax=1)
    save(fig, "zoom_detail"); e = box_errors(); F_["box_err"] = dict(shift=float(np.median(np.hypot(e[:, 0], e[:, 1])) * 100), ratio=[float(x) for x in np.exp(np.percentile(e[:, 2], [10, 90]))])


@torch.no_grad()
def walkthrough(pos):
    keys = ["missed by M0", "typical", "final is worse"]; m1, m2 = load_run("B-both", 0).eval(), load_run("D-zoom", 0).eval(); z, ms = table(HEADLINE), drawn(HEADLINE); t, _ = predict(m1, VAL, with_hd=False); bx = hint_boxes(0, VAL, "B-both"); F_["walk"] = {}
    fig, ax = plt.subplots(3, 5, figsize=(7.6, 5.15), layout="constrained")
    for row, w in zip(ax, keys):
        p = pos[w]; i = VAL[p]; r = t.loc[p]; b = bx[p]; one = torch.tensor(b[None], device=DEV, dtype=torch.float32); h = m1(get_batch([i], opt=m1.opt))["T4"].sigmoid()[0, 0].cpu().numpy()
        c = get_batch([i], opt=m2.opt, boxes=one); q = m2(c)["seg"].sigmoid()[0, 0].cpu().numpy() > .5; view = (c["x"] * STD + MEAN)[0, 0].cpu()
        tile(row[0], IMAGES[i], "1. image"); row[0].set_ylabel(w); tile(row[1], IMAGES[i], f"2. tumor {r.T1_p * 100:.0f}%, location map"); row[1].imshow(h / h.max(), cmap="inferno", alpha=.55, extent=(-.5, 255.5, 255.5, -.5))
        tile(row[2], IMAGES[i], f"3. box, side {b[2]:.0f} px"); rect(row[2], b); line(row[2], MASKS[i], TRUE, 1); tile(row[3], view, "4. zoomed in, mask drawn", vmin=0, vmax=1); line(row[3], c["mask"][0, 0].cpu(), TRUE, 1.2); line(row[3], q, PRED, 1.2, (0, (3, 1.5)))
        tile(row[4], IMAGES[i], f"5. pasted back, Dice {z.dice[p] * 100:.0f}%"); line(row[4], MASKS[i], TRUE, 1.2); line(row[4], ms[p], PRED, 1.2, (0, (3, 1.5)))
        F_["walk"][w] = dict(T1=float(r.T1_p), x=float(r.T4_x), y=float(r.T4_y), size=[float(r[f"T5_p{k}"]) for k in range(3)], box=[float(v) for v in b], dice=float(z.dice[p]), off=float(r.T4_err))
    save(fig, "walkthrough")
    p = pos["missed by M0"]; i = VAL[p]; r = t.loc[p]                                # small pictures for the pipeline diagram
    one = torch.tensor(bx[p][None], device=DEV, dtype=torch.float32); c = get_batch([i], opt=m2.opt, boxes=one); h = m1(get_batch([i], opt=m1.opt))["T4"].sigmoid()[0, 0].cpu().numpy(); q = m2(c)["seg"].sigmoid()[0, 0].cpu().numpy() > .5
    for n in ("image", "heat", "box", "crop", "cropmask", "final"):
        fig = plt.figure(figsize=(1.6, 1.6)); a = fig.add_axes((0, 0, 1, 1)); a.axis("off"); a.imshow((c["x"] * STD + MEAN)[0, 0].cpu() if n.startswith("crop") else IMAGES[i], cmap="gray")
        if n == "heat": a.imshow(h / h.max(), cmap="inferno", alpha=.6, extent=(-.5, 255.5, 255.5, -.5))
        if n == "box": rect(a, bx[p], lw=2)
        if n == "cropmask": line(a, q, PRED, 2)
        if n == "final": line(a, ms[p], PRED, 2)
        a.set_xlim(-.5, 255.5); a.set_ylim(255.5, -.5); fig.savefig(DEST / f"mini_{n}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    pos = follow(); print({k: (int(v), df.stem[VAL[v]]) for k, v in pos.items()})
    tr = df[(df.part == "train") & (df.tumor == 1) & (df["size"] == 1) & (df.type == 1)].index[0]
    big = df[(df.part == "train") & (df.tumor == 1) & (df["size"] == 2) & (df.type == 1)].index[1]
    data_facts(); preprocessing(); duplicates(); augmentation(tr); targets(tr); strips(pos); features(pos["typical"]); heatmaps(pos); crop_training(big); walkthrough(pos)
    (DEST / "facts.json").write_text(json.dumps(F_, indent=1)); print({k: v for k, v in F_.items() if k != "areas"})
