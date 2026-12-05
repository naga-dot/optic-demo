"""
Are the key 24x24 results properties of the model, or of one random nerve?

Every stimulation row so far used ONE nerve anatomy, ONE electrode layout and
ONE draw of the patient's reports (audit 2026-09-23, docs/phase0_audit.md 4.E).
This repeats the key 24x24, 512-electrode conditions over 5 independent random
nerves (anatomy seed, electrode-layout seed and report-error seed all change
together) and reports means, spreads and paired comparisons.

Conditions (percept goal, scored on the TRUE nerve, hard all-or-none):
  naive    brightness -> current, aimed with patient reports
  single   engine on one belief built from patient reports
  ens4     engine across 4 beliefs consistent with the same reports
  exact    engine given the true fibre map (upper bound)

Scores per row: identification out of 280 on the whole photo and on coarse
layout (5x5 blur), brightness r, contrast r, fine-detail r (the high-pass band)
and the finest delivered spatial frequency (scripts/resolution_transfer.py).
Seed 0 reproduces the existing rows (naive 10.4%, single 50.7%, ens4 46.4%,
exact 100%) as a consistency check.

Resumable: every finished row goes to outputs/seed_replication.json and its
percepts to outputs/seed_replication_s<seed>_<cond>.npz; rows also checkpoint
every 10 minutes. Rerun the same command to continue.

Usage:
    python scripts/seed_replication.py [--seeds 5]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

import stimulation_model_study as sms  # noqa: E402
from realretina import config  # noqa: E402
from realretina.nerve.delivery import batch_for, deliver  # noqa: E402
from realretina.nerve.ensemble import belief_ensemble  # noqa: E402
from realretina.nerve.stimulation import (FibrePopulation, Stimulator,  # noqa: E402
                                          anatomy_for_grid, penetrating)
from resolution_transfer import rings, spectra, transfer  # noqa: E402

GRID, N_EL, STEPS = 24, 512, 300
CONDS = {"naive": ("naive", 1), "single": ("percept", 1), "ens4": ("percept", 4), "exact": ("percept", "exact")}
OUT = Path("outputs/seed_replication.json")


def arg(name, default, cast=str):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def zrows(x):
    x = x - x.mean(1, keepdim=True)
    return x / (x.norm(dim=1, keepdim=True) + 1e-12)


def blur(x):
    x = x.reshape(-1, 1, GRID, GRID)
    return F.avg_pool2d(F.pad(x, [2] * 4, mode="reflect"), 5, 1).flatten(1)


def scores(pm, small, rng):
    pm, small = pm.cpu().double(), small.cpu().double()
    n = len(pm)
    hit_whole = ((zrows(pm) @ zrows(small).T).argmax(1) == torch.arange(n))
    hit_coarse = ((zrows(blur(pm)) @ zrows(blur(small)).T).argmax(1) == torch.arange(n))
    fine_p, fine_t = pm - blur(pm), small - blur(small)
    bright = sms.per_image_r(pm, small)
    fine = sms.per_image_r(fine_p, fine_t)
    P, T, k = spectra(pm), spectra(small), rings()
    r = transfer(P, T, k)
    nulls = []
    for _ in range(20):
        perm = rng.permutation(n)
        while (perm == np.arange(n)).any():
            perm = rng.permutation(n)
        nulls.append(transfer(P, T[perm], k))
    nulls = np.array(nulls)
    ok = r > nulls.mean(0) + 3 * nulls.std(0)
    cut = 0
    while cut < len(ok) and ok[cut]:
        cut += 1
    cpd = np.arange(1, GRID // 2 + 1) / 30.0
    return {"identify_whole": float(hit_whole.float().mean()), "identify_coarse": float(hit_coarse.float().mean()),
            "brightness_r": float(bright.nan_to_num().mean()), "fine_r": float(fine.nan_to_num().mean()),
            "cutoff_cpd": float(cpd[cut - 1]) if cut else 0.0,
            "hits_whole": hit_whole.int().tolist(), "hits_coarse": hit_coarse.int().tolist(),
            "brightness_per_image": bright.nan_to_num().float().tolist()}


def main():
    n_seeds = arg("--seeds", 5, int)
    dev = torch.device(config.resolve_device())
    out = json.loads(OUT.read_text()) if OUT.exists() else {"rows": {}}
    out.update({"grid": GRID, "electrodes": N_EL, "steps": STEPS})
    _, test = sms.load_images(dev, 2 * GRID)
    if len(test) != 280:
        raise RuntimeError("The five-nerve benchmark requires the full 280-image evaluation pool.")
    small = F.avg_pool2d(test[:, None], 2)[:, 0].flatten(1)
    rng = np.random.default_rng(0)
    t_all = time.time()
    for seed in range(n_seeds):
        a = anatomy_for_grid(GRID, seed=seed)
        fibres, el, stim = None, None, None
        for cond, (goal, nb) in CONDS.items():
            key = f"seed {seed} | {cond}"
            if key in out["rows"]:
                continue
            if stim is None:
                fibres = FibrePopulation(a, device=dev)
                el = penetrating(N_EL, a, seed=seed)
                stim = Stimulator(fibres, el)
            t0 = time.time()
            beliefs = stim if nb == "exact" else belief_ensemble(stim, el, nb, seed=1 + seed)
            batch = batch_for(GRID, pairs=len(stim.thr), pair_budget=41e6)
            part = Path(f"outputs/seed_replication_partial_s{seed}_{cond}.npz")
            _, pm = deliver(stim, beliefs, goal, None, test, a, STEPS, batch, checkpoint=part,
                            save_every=600, verbose=False, seed=seed, cond=cond, grid=GRID, electrodes=N_EL)
            np.savez(f"outputs/seed_replication_s{seed}_{cond}.npz", pm=pm.cpu().numpy().astype(np.float32))
            s = scores(pm, small, rng)
            s["contrast_r"] = sms.percept_score(pm, test)["percept_contrast_r"]
            s["seconds"] = time.time() - t0
            out["rows"][key] = s
            OUT.write_text(json.dumps(out))
            part.unlink(missing_ok=True)
            print(f"  {key:20s} whole {100 * s['identify_whole']:5.1f}%  coarse {100 * s['identify_coarse']:5.1f}%  "
                  f"bright {s['brightness_r']:.3f}  fine {s['fine_r']:.3f}  cutoff {s['cutoff_cpd']:.3f}  "
                  f"({s['seconds'] / 60:.1f} min, total {(time.time() - t_all) / 60:.0f} min)", flush=True)
            del beliefs, pm
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        del fibres, el, stim
    print("done", flush=True)


if __name__ == "__main__":
    main()
