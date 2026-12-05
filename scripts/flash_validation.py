"""
Does our retina model predict responses to FLASHED photos in retinas it never saw?

Every stimulation study feeds the encoder flashed photos (grey, then the photo),
but the encoder was trained and tested only on gaze-shifted movies (audit
2026-09-23, docs/phase0_audit.md 4.C). Karamanlis et al. 2024 recorded three
marmoset retinas (different animals from our training data) responding to 300
flashed images (220 natural), 7-8 repeats each, 200 ms flashes on grey at 85 Hz
-- the same frame rate as our encoder -- and the lab labelled cell types,
including ON midget.

TEST (standard transfer test): keep the encoder's core FROZEN; fit only a new
Gaussian readout per recorded cell (position, feature weights, offset) on the
natural images, 5-fold cross-validated over images. Score each cell by the
correlation between predicted and trial-averaged counts on held-out images,
and as a share of what the data allow (r / sqrt(split-half reliability,
Spearman-Brown)). Baseline: a linear (LN-style) ridge model from image pixels
to counts, same folds. Cells: the lab's quality criteria as in
scripts/karamanlis_quality.py (grade 1-2, <= 1% refractory violations, split-half
reliability >= 0.5, not a duplicate).

TWO MORE CHECKS with readouts fitted on all natural images:
  types   do the lab-labelled cells land nearest the matching channel of our
          whole-field code (cosine similarity of readout feature vectors with
          the mean of our member cells per type, outputs/type_members.npz)? In
          particular, do the lab's ON midget cells land on our ON midget
          channel, which was identified from receptive-field size?
  sizes   in the encoder, do the lab's midget cells prefer smaller disks than
          its parasol cells (audit item L)?

Responses are the lab's own trialCounts (their counting window could not be
reproduced exactly from the raw trial pulses; its mean count matches a ~200 ms
window from flash onset). Images are shown at 30 um per pixel (the encoder's
scale), grey background = 0. Full-data readouts of every good cell are saved to
outputs/flash_readouts_<session>.npz (used to build channels from lab-labelled
cells, scripts/compare_on_midget_channels.py).

Usage:
    python scripts/flash_validation.py
    python scripts/flash_validation.py --ckpt outputs/sridhar_encoder_multisession_fullres.pt --scale 2 --tag fullres
"""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

from karamanlis_quality import MAX_VIOLATION, RELIABLE, mat_str, refractory_and_duplicates  # noqa: E402
from realretina import config  # noqa: E402
from realretina.nerve.encoder_code import AVG_FROM, flash_movies, load_encoder  # noqa: E402
from realretina.nerve.stimulation import TYPES  # noqa: E402
from realretina.neural.movie_encoder import GaussianReadout  # noqa: E402

SESSIONS = ("20220208_252MEA_marmoset_right_s4", "20220301_252MEA_marmoset_left_n1",
            "20220329_60MEA_marmoset_right_i1")
ROOT = Path("data/karamanlis_2024/sessions")
CKPT = "outputs/sridhar_encoder_multisession.pt"
SCALE = 1                      # 2 for the 15 um retrain (--scale 2)
PX = 128                       # 3.84 mm at 30 um per pixel (x SCALE)
UM_PER_PX = 30.0
FOLDS = 5
LAB_TO_TYPE = {"ON midget": "ON_midget", "OFF midget": "OFF_midget", "ON parasol": "ON_parasol",
               "OFF parasol": "OFF_parasol"}
OUT = Path("outputs/flash_validation.json")
TAG = ""


def _configure():
    """--ckpt PATH --scale S --tag NAME: validate another encoder (e.g. the 15 um retrain)."""
    global CKPT, SCALE, PX, UM_PER_PX, OUT, TAG
    a = sys.argv
    if "--ckpt" in a:
        CKPT = a[a.index("--ckpt") + 1]
    if "--scale" in a:
        SCALE = int(a[a.index("--scale") + 1])
    if "--tag" in a:
        TAG = "_" + a[a.index("--tag") + 1]
    PX, UM_PER_PX = 128 * SCALE, 30.0 / SCALE
    OUT = Path(f"outputs/flash_validation{TAG}.json")


def load_session(name):
    e = h5py.File(ROOT / name / "expdata.mat", "r")
    f = h5py.File(ROOT / name / "imagesequence_data.mat", "r")
    fs = float(e["fs"][()].item())
    units = np.array(e["units"]).T
    n_units = units.shape[0]
    grade = units[:, 3].astype(int)
    labels = [mat_str(e[r]) for r in np.array(e["typelabels"]).ravel()]
    clus = np.array(e["cellclus_id"]).ravel().astype(int)
    cell_label = [labels[k - 1] if k > 0 else "unclassified" for k in clus]
    tc = np.array(f["trialCounts"])
    tc = tc if tc.shape[1] == n_units else tc.T
    order = np.array(f["presentOrder"]).ravel().astype(int) - 1
    art = np.array(f["isartificial"]).ravel().astype(bool)
    imgs = np.array(f["imageEnsemble"]).astype(np.float32)
    violation, _, dups = refractory_and_duplicates(np.array(f["rawdata/spiketimes"]), n_units, fs)
    nat = np.flatnonzero(~art)
    # trial-averaged responses and odd/even halves per natural image
    mean, h0, h1 = (np.zeros((len(nat), n_units)) for _ in range(3))
    for j, img in enumerate(nat):
        tr = np.flatnonzero(order == img)
        mean[j], h0[j], h1[j] = tc[tr].mean(0), tc[tr[0::2]].mean(0), tc[tr[1::2]].mean(0)
    a, b = h0 - h0.mean(0), h1 - h1.mean(0)
    r = (a * b).sum(0) / (np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)) + 1e-12)
    sb = np.clip(2 * r / (1 + r), -1, 1)
    in_dup = {i for i, j, _ in dups} | {j for i, j, _ in dups}
    good = (violation <= MAX_VIOLATION) & (grade <= 2) & (sb >= RELIABLE) & \
        np.array([k not in in_dup for k in range(n_units)])
    return {"imgs": imgs[nat], "resp": mean, "sb": sb, "good": good, "label": np.array(cell_label)}


def render(imgs):
    x = torch.as_tensor(imgs)[:, None]
    x = F.interpolate(x, size=(PX, PX), mode="area")[:, 0]
    return (x - 127.5) / x.std()                         # grey background (0.5 intensity) -> 0


@torch.no_grad()
def core_features(model, x, dev, batch=None):
    batch = batch or max(1, 20 // SCALE ** 2)            # finer pixels: fewer photos per pass
    out = []
    for i in range(0, len(x), batch):
        f = model.core(flash_movies(x[i:i + batch].to(dev))[:, None])
        out.append(f[:, :, AVG_FROM:].float().mean(2))
    return torch.cat(out)                                # (N, C, H, W)


def sta_mu(x, resp):
    """Initial readout positions: peak of each cell's natural-image STA, in [-1, 1] grid coords."""
    X = x.reshape(len(x), -1)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    R = torch.as_tensor(resp, dtype=torch.float32)
    sta = ((R - R.mean(0)).T @ X).reshape(-1, PX, PX)
    sta = F.avg_pool2d(sta.abs()[:, None], 5, 1, 2)[:, 0]
    idx = sta.flatten(1).argmax(1)
    yy, xx = idx // PX, idx % PX
    return torch.stack([(2 * xx.float() + 1) / PX - 1, (2 * yy.float() + 1) / PX - 1], 1)


def fit_readout(feats, resp, mu0, dev, steps=1500, l1=1e-3):
    n_cells = resp.shape[1]
    ro = GaussianReadout(n_cells, feats.shape[1], init_mu=mu0).to(dev)
    ro.log_sigma.requires_grad_(False)
    y = torch.as_tensor(resp, dtype=torch.float32, device=dev)
    with torch.no_grad():
        ro.bias.copy_(torch.log(torch.expm1(y.mean(0).clamp(min=1e-3))))
    opt = torch.optim.Adam(ro.parameters(), lr=0.01)
    f5 = feats[:, :, None]                                        # (N, C, 1, H, W): one "frame"
    ro.eval()                                                     # no position jitter
    for _ in range(steps):
        pred = ro(f5)[:, 0]
        loss = (pred - y * torch.log(pred + 1e-8)).mean() + l1 * ro.features.abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return ro


def predict(ro, feats):
    with torch.no_grad():
        return ro(feats[:, :, None])[:, 0].cpu().numpy()


def ridge_ln(Xtr, Ytr, Xte, alphas=(1e1, 1e2, 1e3, 1e4, 1e5)):
    """Linear pixel model with one ridge strength chosen on an inner split (dual form, N << pixels)."""
    n = len(Xtr)
    k = int(0.8 * n)
    best = (-np.inf, None)
    for a in alphas:
        W = _ridge(Xtr[:k], Ytr[:k], a)
        p = Xtr[k:] @ W[0] + W[1]
        r = _colcorr(p, Ytr[k:])
        if np.nanmean(r) > best[0]:
            best = (np.nanmean(r), a)
    W = _ridge(Xtr, Ytr, best[1])
    return Xte @ W[0] + W[1]


def _ridge(X, Y, a):
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    K = Xc @ Xc.T
    W = Xc.T @ np.linalg.solve(K + a * np.eye(len(K)), Yc)
    return W, ym - xm @ W


def _colcorr(p, y):
    p, y = p - p.mean(0), y - y.mean(0)
    return (p * y).sum(0) / (np.sqrt((p ** 2).sum(0) * (y ** 2).sum(0)) + 1e-12)


@torch.no_grad()
def disk_optimum(model, ro, dev, radii=None):
    radii = np.arange(0.5, 7.01, 0.5) * SCALE if radii is None else radii
    """Each cell's preferred flashed-disk radius (um), centred on its readout position."""
    mu = ro.mu.detach().clamp(-1, 1)
    cx, cy = ((mu[:, 0] + 1) * PX - 1) / 2, ((mu[:, 1] + 1) * PX - 1) / 2
    yy, xx = torch.meshgrid(torch.arange(PX, device=dev, dtype=torch.float32),
                            torch.arange(PX, device=dev, dtype=torch.float32), indexing="ij")
    c = PX // 2
    d = torch.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    st = [s * 1.5 * torch.clamp(r + 0.5 - d, 0, 1) for r in radii for s in (1.0, -1.0)] + [torch.zeros(PX, PX, device=dev)]
    f = core_features(model, torch.stack(st), dev)                       # (S, C, H, W), disks at the centre
    ro_c = GaussianReadout(len(mu), f.shape[1]).to(dev)
    ro_c.load_state_dict(ro.state_dict())
    with torch.no_grad():
        ro_c.mu.zero_()                                                  # read every cell at the disk centre
    ro_c.eval()
    rate = ro_c(f[:, :, None])[:, 0]
    drive = (rate[:-1] - rate[-1]).reshape(len(radii), 2, -1)
    on = drive[:, 0].amax(0) > drive[:, 1].amax(0)
    pref = torch.where(on[None], drive[:, 0], drive[:, 1])
    return (radii[pref.argmax(0).cpu().numpy()] * UM_PER_PX), on.cpu().numpy()


def main():
    _configure()
    if torch.cuda.is_available() and SCALE > 1:
        torch.cuda.set_per_process_memory_fraction(0.85)  # avoid silent spill into system RAM on Windows
    dev = torch.device(config.resolve_device())
    torch.manual_seed(0)
    model, _ = load_encoder(CKPT, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    mem = np.load("outputs/type_members.npz", allow_pickle=True)
    unit = lambda v: v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    cent = torch.stack([unit(torch.stack([model.readouts[str(s)].features[int(i)]
                                          for s, i, t in zip(mem["session"], mem["index"], mem["type"]) if t == k])).mean(0)
                        for k in range(4)])
    cent = unit(cent)

    out = {"sessions": {}}
    all_rows = []
    for name in SESSIONS:
        d = load_session(name)
        good = np.flatnonzero(d["good"])
        x = render(d["imgs"])
        feats = core_features(model, x, dev)
        resp = d["resp"][:, good]
        mu0 = sta_mu(x, resp).to(dev)
        n = len(x)
        folds = np.array_split(np.random.default_rng(0).permutation(n), FOLDS)
        pred_cnn, pred_ln = np.zeros_like(resp), np.zeros_like(resp)
        Xpix = F.interpolate(x[:, None], size=(64, 64), mode="area")[:, 0].reshape(n, -1).numpy().astype(np.float64)
        for k, te in enumerate(folds):
            tr = np.setdiff1d(np.arange(n), te)
            ro = fit_readout(feats[tr], resp[tr], mu0, dev)
            pred_cnn[te] = predict(ro, feats[te])
            pred_ln[te] = ridge_ln(Xpix[tr], resp[tr], Xpix[te])
        r_cnn, r_ln = _colcorr(pred_cnn, resp), _colcorr(pred_ln, resp)
        ceil = np.sqrt(np.clip(d["sb"][good], 1e-6, 1))
        lab = d["label"][good]

        # full-data readouts for the type and size checks
        ro_all = fit_readout(feats, resp, mu0, dev)
        sim = (unit(ro_all.features.detach()) @ cent.T).cpu().numpy()      # (cells, 4)
        nearest = np.array(TYPES)[sim.argmax(1)]
        radius, on = disk_optimum(model, ro_all, dev)
        np.savez(f"outputs/flash_readouts_{name}{TAG}.npz", unit=good, label=lab,
                 features=ro_all.features.detach().cpu().numpy(), bias=ro_all.bias.detach().cpu().numpy(),
                 mu=ro_all.mu.detach().cpu().numpy())

        rows = []
        for j in range(len(good)):
            rows.append({"session": name, "unit": int(good[j]), "label": str(lab[j]),
                         "r_cnn": float(r_cnn[j]), "r_ln": float(r_ln[j]), "ceiling": float(ceil[j]),
                         "frac_cnn": float(r_cnn[j] / ceil[j]), "frac_ln": float(r_ln[j] / ceil[j]),
                         "nearest_channel": str(nearest[j]), "model_on": bool(on[j]),
                         "optimal_disk_um": float(radius[j])})
        all_rows += rows
        fc, fl = np.array([r["frac_cnn"] for r in rows]), np.array([r["frac_ln"] for r in rows])
        out["sessions"][name] = {"good_cells": len(good), "images": n,
                                 "median_frac_cnn": float(np.median(fc)), "median_frac_ln": float(np.median(fl)),
                                 "median_r_cnn": float(np.median(r_cnn)), "median_r_ln": float(np.median(r_ln)),
                                 "cnn_beats_ln": int((fc > fl).sum())}
        print(f"{name}: {len(good)} good cells, {n} natural images | encoder {100 * np.median(fc):.1f}% of ceiling "
              f"(r {np.median(r_cnn):.3f}) vs linear {100 * np.median(fl):.1f}% (r {np.median(r_ln):.3f}); "
              f"encoder better on {(fc > fl).sum()}/{len(good)}", flush=True)
        OUT.write_text(json.dumps({**out, "cells": all_rows}, indent=1))
        del feats, x, ro_all                             # full-resolution features are ~2 GB per retina
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # pooled summaries
    fc = np.array([r["frac_cnn"] for r in all_rows])
    fl = np.array([r["frac_ln"] for r in all_rows])
    out["pooled"] = {"cells": len(all_rows), "median_frac_cnn": float(np.median(fc)),
                     "median_frac_ln": float(np.median(fl)), "cnn_beats_ln": int((fc > fl).sum())}
    print(f"\nALL: {len(all_rows)} cells | encoder {100 * np.median(fc):.1f}% of ceiling vs linear "
          f"{100 * np.median(fl):.1f}%; encoder better on {(fc > fl).sum()}/{len(all_rows)}")
    per_type, confusion, sizes = {}, {}, {}
    for labname, t in LAB_TO_TYPE.items():
        rows = [r for r in all_rows if r["label"] == labname]
        if not rows:
            continue
        per_type[t] = {"n": len(rows), "median_frac_cnn": float(np.median([r["frac_cnn"] for r in rows])),
                       "median_frac_ln": float(np.median([r["frac_ln"] for r in rows]))}
        confusion[t] = {c: sum(r["nearest_channel"] == c for r in rows) for c in TYPES}
        sizes[t] = float(np.median([r["optimal_disk_um"] for r in rows]))
        print(f"  lab {labname:11s} n={len(rows):3d}: encoder {100 * per_type[t]['median_frac_cnn']:.1f}% of ceiling; "
              f"nearest channel {confusion[t]}; model polarity ON {sum(r['model_on'] for r in rows)}/{len(rows)}; "
              f"optimal disk {sizes[t]:.0f} um")
    out.update({"per_type": per_type, "type_confusion": confusion, "optimal_disk_um": sizes, "cells": all_rows})
    OUT.write_text(json.dumps(out, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
