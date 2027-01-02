"""Where the encoder looks: plain U-Net against the final pipeline. Validation images only, no training, test set not touched.

Three maps per encoder stage. Grad-CAM averages each gradient over the image, which loses position. HiResCAM multiplies gradient and feature
cell by cell, which keeps it. "features" is the plain strength of the feature maps. The first two explain the TOP pixels with the network's own
highest tumor score, so they never use the true mask and also work when nothing was marked.
Run both parts: .venv/Scripts/python.exe -X utf8 results/guide/cams.py measure   (writes results/tables/encoder_maps_validation.csv)
                .venv/Scripts/python.exe -X utf8 results/guide/cams.py hirescam features   (writes results/figures/encoder_maps_*.png)
"""
import sys
from images import *

TOP, NEAR, FIG = 200, 16, REPO / "results/figures"         # pixels explained; how close to the tumor counts as a hit, pixels
NETS = ("M0", "M2", "B-M2", "B-both")


KINDS = ("gradcam", "hirescam", "features")


def cams(m, b):
    """All maps, kind -> [stage 3, 4, 5], each B x H x W in the input frame, not normalized."""
    with torch.enable_grad():
        keep = []; h = m.encoder.register_forward_hook(lambda _m, _i, o: keep.extend(o)); out = m(b)["seg"]; h.remove()
        g = torch.autograd.grad(out.flatten(1).topk(TOP, 1).values.sum(), keep[3:6])
    up = lambda c: F.interpolate(c.clamp(min=0), b["x"].shape[-2:], mode="bilinear", align_corners=False)[:, 0].detach(); fs = list(zip(keep[3:6], g))
    return dict(gradcam=[up((f * d.mean((2, 3), keepdim=True)).sum(1, keepdim=True)) for f, d in fs], hirescam=[up((f * d).sum(1, keepdim=True)) for f, d in fs], features=[up(f.pow(2).mean(1, keepdim=True).sqrt()) for f, _ in fs])


def measure():
    """Over all validation tumors: does the map peak near the tumor, and what share of it lies near the tumor?"""
    idx = VAL[df.tumor.values[VAL] == 1]; rows, per = [], {}; near = lambda m: F.max_pool2d(m, 2 * NEAR + 1, 1, NEAR)[:, 0].flatten(1) > 0
    def score(c, z): c = c.flatten(1); return torch.stack([z.gather(1, c.argmax(1, keepdim=True))[:, 0].float() * (c.amax(1) > 0), (c * z).sum(1) / c.sum(1).clamp(min=1e-12)])
    for n in NETS:
        for s in SEEDS:
            m = load_run(n, s).eval(); got = []
            for k in range(0, len(idx), 64): b = get_batch(idx[k:k + 64], opt=m.opt); z = near(b["mask"]); c = cams(m, b); got.append(torch.stack([torch.stack([score(x, z) for x in c[w]]) for w in KINDS]).cpu())
            per.setdefault(n, []).append(torch.cat(got, 3).numpy())
    area = float(torch.cat([near(get_batch(idx[k:k + 64])["mask"]).float().mean(1) for k in range(0, len(idx), 64)]).mean())
    draw = np.random.default_rng(0).multinomial(len(idx), np.full(len(idx), 1 / len(idx)), 10_000) / len(idx)      # bootstrap weights over images
    for w, kind in enumerate(KINDS):
        for j, st in enumerate((3, 4, 5)):
            for q, what in enumerate(("peak near tumor", "share near tumor")):
                for n in NETS:
                    v = np.mean(per[n], 0)[w, j, q]; d = v - np.mean(per["M0"], 0)[w, j, q]; lo, hi = np.percentile(draw @ d, [2.5, 97.5])
                    rows.append(dict(map=kind, encoder_stage=st, measure=what, model=n, value=v.mean(), diff_to_M0=d.mean(), low=lo, high=hi, per_seed=", ".join(f"{p[w, j, q].mean():.3f}" for p in per[n]), if_spread_evenly=area))
    t = pd.DataFrame(rows); t.to_csv(REPO / "results/tables/encoder_maps_validation.csv", index=False); return t


def show(a, c, **k): c = c / max(float(c.max()), 1e-12); a.imshow(c, cmap="inferno", alpha=.15 + .5 * np.clip(c, 0, 1), vmin=0, vmax=1, **k)


def panel(places, name, kind, stage, labels):
    """One row per image: image, encoder map of M0, of network 1, network 1's location answer with the box, network 2 inside the box, both masks. Seed 0."""
    nets = [load_run(n, 0).eval() for n in ("M0", "B-both", "D-zoom")]; bx = hint_boxes(0, VAL, "B-both"); t0, tz, m0, mz = table("M0"), table(HEADLINE), drawn("M0"), drawn(HEADLINE)
    fig, ax = plt.subplots(len(places), 6, figsize=(11.4, 1.86 * len(places) + .65), layout="constrained")
    heads = ("Image", "Plain U-Net (M0)\nencoder", "Final, network 1\nencoder", "Final, network 1\nlocation answer and box", "Final, network 2\nencoder, sees only the box", "Masks")
    for r, (p, lab) in enumerate(zip(places, labels)):
        i = VAL[p]; row = ax[r]; one = torch.tensor(bx[p][None], device=DEV, dtype=torch.float32); x, y, w = bx[p]; assert not np.isnan(w)
        for a, h in zip(row, heads): tile(a, IMAGES[i], h if r == 0 else "")
        row[0].set_ylabel(lab, fontsize=9)
        for a, m in zip(row[1:3], nets): show(a, cams(m, get_batch([i], opt=m.opt))[kind][stage - 3][0].cpu().numpy())
        with torch.no_grad(): show(row[3], nets[1](get_batch([i], opt=nets[1].opt))["T4"].sigmoid()[0, 0].cpu().numpy(), extent=(-.5, 255.5, 255.5, -.5))
        show(row[4], cams(nets[2], get_batch([i], opt=nets[2].opt, boxes=one))[kind][stage - 3][0].cpu().numpy(), extent=(x - w / 2, x + w / 2, y + w / 2, y - w / 2))
        for a in row[3:5]: rect(a, bx[p], lw=1.2)
        for a in row: line(a, MASKS[i], TRUE, 1.1); a.set_xlim(-.5, 255.5); a.set_ylim(255.5, -.5)
        line(row[5], m0[p], "#4da3ff", 1.2); line(row[5], mz[p], PRED, 1.2); row[5].set_xlabel(f"Dice {t0.dice[p] * 100:.0f}% → {tz.dice[p] * 100:.0f}%", fontsize=8.5)
    fig.legend(handles=[plt.Line2D([], [], color=c, label=l) for c, l in ((TRUE, "true outline"), ("#4da3ff", "M0 mask"), (PRED, "final mask"), (BOX, "zoom box"))], loc="outside lower center", ncols=4, frameon=False, fontsize=8.5)
    fig.savefig(FIG / f"{name}.png", dpi=180); plt.close(fig)


if __name__ == "__main__":
    if "measure" in sys.argv: print(measure().drop(columns="if_spread_evenly").round(3).to_string())
    for k, st in (("hirescam", 4), ("features", 5)):
        if k not in sys.argv: continue
        pos = follow(); four = list(pos)[:4]; tum = np.flatnonzero(df.tumor.values[VAL] == 1); rnd = list(np.random.default_rng(0).choice(tum, 6, replace=False))
        panel([pos[w] for w in four], f"encoder_maps_followed_{k}_{st}", k, st, four); panel(rnd, f"encoder_maps_random_{k}_{st}", k, st, [f"random {j + 1}" for j in range(6)])
