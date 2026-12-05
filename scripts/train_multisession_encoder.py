"""
Train ONE encoder on all four Sridhar retinas: a shared convolutional core
with a separate Gaussian readout per session.

Why: (1) the shared core sees four times the data; (2) every session's cells
end up in the same feature space, so the authors' cell-type labels -- OFF
midget and OFF parasol in session 01, ON parasol and OFF parasol in session 04
(scripts/gnode_sridhar_crosscheck.py) -- can be used to build the type
templates the whole-field retina code needs.

Data and splits as in scripts/train_sridhar_encoder.py: leaked test-clip
frames dropped from the loss, the last trial of each stimulus-seed block held
out for validation, the test clip touched once at the end. An epoch is a fixed
number of batches sampled across sessions, so epochs stay a constant size.

The best weights so far are written to outputs/sridhar_encoder_multisession.pt
after every epoch, so the run can be stopped at any time and picked up with
--resume (training continues from the saved epoch).

Usage:
    python scripts/train_multisession_encoder.py [--epochs N] [--batches N] [--resume]

Full-resolution retrain (audit item L; needs scripts/prepare_fullres_sridhar.py first):
    python scripts/train_multisession_encoder.py --scale 2 --spatial 11,5 --dilation 1,2         --tag fullres [--batch 4] [--benchmark 20]
  --scale 2     15 um pixels (160x180 frames) instead of 30 um (80x90)
  --spatial / --dilation   per-layer spatial kernel size and dilation of the core
  --tag NAME    writes outputs/sridhar_encoder_multisession_NAME.pt (never overwrites
                the default model)
  --benchmark N run N training batches, report seconds per batch and GPU memory, exit
  --lr X        learning rate (default 2e-3 for training from scratch; 5e-4 for a warm start)
  --gpu-mem-fraction F  cap PyTorch's share of GPU memory (0.85 recommended at 15 um; also
                set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
  --init-from CKPT  warm start from a 30 um model: layer-1 spatial kernels are upsampled
                2x (21x21 at 15 um covers what 11x11 did at 30 um), layer 2 with
                dilation 2 samples the same retinal spacing so its weights copy
                unchanged, temporal kernels, batch norms and readouts copy as is. At
                start the model matches the old one on the same movie; training then
                only has to learn the finer detail.
Full-resolution configuration:
    python scripts/train_multisession_encoder.py --scale 2 --spatial 21,5 --dilation 1,2         --batch 3 --batches 1800 --epochs 8 --init-from outputs/sridhar_encoder_multisession.pt --tag fullres
"""

import json
import sys
import time

import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

from movie_metrics import split_half_ceiling, smooth  # noqa: E402
from realretina import config  # noqa: E402
from realretina.datasets import sridhar_movie as sm  # noqa: E402
from realretina.neural.movie_encoder import MultiSessionEncoder  # noqa: E402

CHUNK, BATCH = 100, 8
LR, WD = 2e-3, 1e-4
SMOOTH_W, L1_W = 1e-4, 1e-5
VAL_TRIALS = {"01": (9, 19), "02": (9,), "03": (9, 19), "04": (9, 19)}
PATIENCE = 5
RELIABLE, SMOOTH = 0.5, 5
CKPT_PATH = "outputs/sridhar_encoder_multisession.pt"


def arg(name, default, cast=str):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def per_cell_r(p, t):
    p, t = p - p.mean(0), t - t.mean(0)
    return (p * t).sum(0) / (np.sqrt((p ** 2).sum(0) * (t ** 2).sum(0)) + 1e-12)


def warm_start(model, path, scale, dev):
    """Load a 30 um model into a finer-pixel model so both compute the same thing at start."""
    import torch.nn.functional as F
    old = torch.load(path, map_location=dev)["state"]
    new = model.state_dict()
    copied, resized = 0, 0
    for k, v in old.items():
        if k not in new:
            continue
        if new[k].shape == v.shape:
            new[k] = v.clone()
            copied += 1
        elif v.dim() == 5 and v.shape[2] == 1 and new[k].shape[:3] == v.shape[:3]:
            # spatial kernel (out, in, 1, s, s) -> (out, in, 1, S, S): resample onto the finer grid and
            # divide by the pixel-area ratio so the summed drive is unchanged
            out_hw = new[k].shape[-2:]
            w = F.interpolate(v[:, :, 0], size=out_hw, mode="bilinear", align_corners=True)
            new[k] = (w / scale ** 2)[:, :, None].to(new[k].dtype)
            resized += 1
    model.load_state_dict(new)
    print(f"warm start from {path}: {copied} tensors copied, {resized} kernels resampled", flush=True)


def main():
    global CKPT_PATH, BATCH
    max_epochs = arg("--epochs", 40, int)
    n_batches = arg("--batches", 900, int)
    scale = arg("--scale", 1, int)
    BATCH = arg("--batch", BATCH, int)
    tag = arg("--tag", "")
    bench = arg("--benchmark", 0, int)
    core_kw = {}
    if "--spatial" in sys.argv:
        core_kw["spatial"] = tuple(int(v) for v in arg("--spatial", "").split(","))
    if "--dilation" in sys.argv:
        core_kw["dilation"] = tuple(int(v) for v in arg("--dilation", "").split(","))
    suffix = f"_{tag}" if tag else ""
    frac = arg("--gpu-mem-fraction", 0.0, float)
    if frac:
        # On Windows the driver silently spills past the card's memory into system RAM and
        # training slows several-fold (seen on the first 15 um run: 7.1 GB on the GPU + 2.1 GB
        # shared). Capping PyTorch's share makes it free its cache instead.
        torch.cuda.set_per_process_memory_fraction(frac)
    CKPT_PATH = f"outputs/sridhar_encoder_multisession{suffix}.pt"
    print(f"scale {scale} ({30 / scale:g} um pixels), core {core_kw or 'default'}, batch {BATCH}, "
          f"checkpoint {CKPT_PATH}", flush=True)
    dev = config.resolve_device()
    torch.manual_seed(0)
    np.random.seed(0)
    rng = np.random.default_rng(0)

    t0 = time.time()
    video, _ = sm.render_video(device=dev, scale=scale)
    if scale == 1:
        video = np.asarray(video)                    # 3.7 GB fits in RAM; the 15 um video (15 GB) stays on disk
    sessions = {}
    for name in sm.SESSIONS:
        s = sm.load_session(name)
        sessions[name] = s
        print(f"  session {name}: {s.n_cells} cells, {s.train_counts.shape[0]} trials", flush=True)
    model = MultiSessionEncoder({k: v.n_cells for k, v in sessions.items()}, **core_kw).to(dev)
    init_from = arg("--init-from", "")
    if init_from:
        warm_start(model, init_from, scale, dev)
    W, span = model.warmup, CHUNK + model.warmup

    data = {}
    for name, s in sessions.items():
        mask = s.train_mask.copy()
        bad = ~mask
        for k in range(1, W + 1):
            mask[:, k:] &= ~bad[:, :-k]
        starts = np.arange(0, sm.TRIAL_FRAMES - span, CHUNK)
        val = [t for t in VAL_TRIALS[name] if t < s.train_counts.shape[0]]
        data[name] = {
            "counts": torch.as_tensor(s.train_counts), "mask": torch.as_tensor(mask),
            "train": [(t, st) for t in range(s.train_counts.shape[0]) if t not in val for st in starts],
            "val": [(t, st) for t in val for st in starts[::3]],
        }
    v_sample = video[sessions["01"].train_lines[:, ::50]].astype(np.float32)
    v_mean, v_std = float(v_sample.mean()), float(v_sample.std())
    print(f"loaded in {time.time() - t0:.0f}s; batches/epoch {n_batches}", flush=True)

    def batch(name, items):
        s, d = sessions[name], data[name]
        lines = np.stack([s.train_lines[t, st:st + span] for t, st in items])
        x = torch.as_tensor(video[lines], device=dev).float().sub_(v_mean).div_(v_std)
        y = torch.stack([d["counts"][t, st + W:st + span] for t, st in items]).to(dev)
        m = torch.stack([d["mask"][t, st + W:st + span] for t, st in items]).to(dev)
        return x, y, m

    def nll(pred, y, m):
        return ((pred - y * torch.log(pred + 1e-8)) * m[..., None]).sum() / (m.sum() * pred.shape[-1] + 1e-9)

    opt = torch.optim.AdamW(model.parameters(), lr=arg("--lr", LR, float), weight_decay=WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=1)
    names = list(sessions)
    weights = np.array([len(data[n]["train"]) for n in names], float)
    weights /= weights.sum()
    best, best_state, stale, history = np.inf, None, 0, []
    start_epoch = 0
    if "--resume" in sys.argv and Path(CKPT_PATH).exists():
        ck = torch.load(CKPT_PATH, map_location=dev)
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["optimiser"])
        best, stale, history = ck["best_val_nll"], ck["stale"], ck["history"]
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        start_epoch = len(history)
        print(f"resumed from {CKPT_PATH} at epoch {start_epoch} (best val {best:.4f})", flush=True)
    if bench:
        torch.cuda.reset_peak_memory_stats()
        model.train()
        times = []
        for k in range(bench):
            tb = time.time()
            name = names[rng.choice(len(names), p=weights)]
            items = [data[name]["train"][i] for i in rng.choice(len(data[name]["train"]), BATCH, replace=False)]
            x, y, m = batch(name, items)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x, name)
            loss = nll(pred.float(), y, m) + SMOOTH_W * model.regulariser()[0] + L1_W * model.regulariser()[1]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            times.append(time.time() - tb)
        per = float(np.median(times[2:])) if len(times) > 4 else float(np.mean(times))
        res = {"scale": scale, "core_kw": {k: list(v) for k, v in core_kw.items()}, "batch": BATCH,
               "seconds_per_batch": per, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
               "epoch_minutes_at_900_batches": per * 900 / 60}
        print(f"BENCHMARK {json.dumps(res)}", flush=True)
        return
    def validate():
        model.eval()
        vl, per_session = 0.0, {}
        with torch.no_grad():
            for name in names:
                tot, n = 0.0, 0
                for b in range(0, len(data[name]["val"]), BATCH):
                    x, y, m = batch(name, data[name]["val"][b:b + BATCH])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = model(x, name).float()
                    tot += float(((pred - y * torch.log(pred + 1e-8)) * m[..., None]).sum())
                    n += int(m.sum()) * pred.shape[-1]
                per_session[name] = tot / max(n, 1)
                vl += per_session[name]
        return vl / len(names), per_session

    if init_from and start_epoch == 0:
        # the warm-started model is the bar to beat: keep only epochs that improve on it
        v0, ps0 = validate()
        best, best_state = v0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"  warm start before training: val {v0:.4f} "
              f"({' '.join(f'{k}:{v:.4f}' for k, v in ps0.items())})", flush=True)
    for epoch in range(start_epoch, max_epochs):
        model.train()
        te, tl = time.time(), 0.0
        for _ in range(n_batches):
            name = names[rng.choice(len(names), p=weights)]
            items = [data[name]["train"][i] for i in rng.choice(len(data[name]["train"]), BATCH, replace=False)]
            x, y, m = batch(name, items)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x, name)
            loss_nll = nll(pred.float(), y, m)
            sm_reg, l1 = model.regulariser()
            loss = loss_nll + SMOOTH_W * sm_reg + L1_W * l1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += float(loss_nll)
            done_b = _ + 1
            if done_b % 300 == 0:
                print(f"    epoch {epoch} batch {done_b}/{n_batches}: {(time.time() - te) / done_b:.2f} s/batch, "
                      f"train nll {tl / done_b:.4f}", flush=True)
        vl, per_session = validate()
        sched.step(vl)
        history.append({"epoch": epoch, "train_nll": tl / n_batches, "val_nll": vl,
                        "val_per_session": per_session, "seconds": time.time() - te})
        print(f"  epoch {epoch:2d} train {tl / n_batches:.4f} val {vl:.4f} "
              f"({' '.join(f'{k}:{v:.4f}' for k, v in per_session.items())}) "
              f"lr {opt.param_groups[0]['lr']:.1e} ({time.time() - te:.0f}s, "
              f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)
        if vl < best - 1e-5:
            best, stale = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        torch.save({"state": best_state, "optimiser": opt.state_dict(), "v_mean": v_mean, "v_std": v_std,
                    "cells_per_session": {k: v.n_cells for k, v in sessions.items()},
                    "core_kw": core_kw, "scale": scale,
                    "best_val_nll": best, "stale": stale, "history": history}, CKPT_PATH)
        if stale >= PATIENCE:
            break

    model.load_state_dict(best_state)
    model.eval()
    res = {"epochs_run": len(history), "best_val_nll": best, "batches_per_epoch": n_batches,
           "v_mean": v_mean, "v_std": v_std, "sessions": {}}
    for name, s in sessions.items():
        test_video = torch.as_tensor(video[s.test_lines], device=dev).float().sub_(v_mean).div_(v_std)
        preds = []
        with torch.no_grad():
            step = 1000 // scale ** 2                    # shorter clips at finer pixels to stay inside 8 GB
            for st in range(0, sm.TEST_FRAMES - W, step):
                clip = test_video[st:min(st + step + W, sm.TEST_FRAMES)][None]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    preds.append(model(clip, name)[0].float().cpu().numpy())
        pred = np.concatenate(preds)
        reps = s.test_counts[:, W:W + len(pred)]
        ceil = split_half_ceiling(reps, SMOOTH)
        r = per_cell_r(smooth(pred, SMOOTH), smooth(reps.mean(0), SMOOTH))
        rel = ceil >= RELIABLE
        res["sessions"][name] = {"cells": s.n_cells, "reliable_cells": int(rel.sum()),
                                 "test_r_median_reliable": float(np.median(r[rel])),
                                 "ceiling_median_reliable": float(np.median(ceil[rel])),
                                 "pct_of_ceiling_reliable": float(100 * np.mean(r[rel] / ceil[rel]))}
        np.save(f"outputs/multisession_test_pred_{name}{suffix}.npy", pred.astype(np.float32))
        print(f"TEST session {name}: r {np.median(r[rel]):.3f}, "
              f"{res['sessions'][name]['pct_of_ceiling_reliable']:.1f}% of ceiling over {rel.sum()} reliable cells",
              flush=True)
    res["history"] = history
    torch.save({"state": best_state, "v_mean": v_mean, "v_std": v_std,
                "cells_per_session": {k: v.n_cells for k, v in sessions.items()},
                "core_kw": core_kw, "scale": scale,
                "best_val_nll": best, "stale": stale, "history": history, "finished": True}, CKPT_PATH)
    with open(f"outputs/sridhar_encoder_multisession{suffix}.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"saved {CKPT_PATH}")


if __name__ == "__main__":
    main()
