"""
How fine a detail can each calibration deliver? A spatial-frequency answer.

The uncertainty-engine follow-up (2026-09-22) found realistic percepts carry
coarse layout but "no fine detail" (fine-band r ~0.02, exact fibre map 0.73).
This turns that into a number: the finest spatial frequency at which the
percept still reproduces the photo, per condition.

METHOD
Each percept and its photo (24x24 grid over the 30-degree window, so one grid
cell = 1.25 deg) are Hann-windowed and Fourier transformed. Frequencies are
grouped into rings of equal radial frequency, k = 1..12 cycles per window
(0.033 to 0.4 cycles/degree; 0.4 is the grid's own limit). Per ring, over all
280 test photos:
    transfer r = Re(sum P conj(T)) / sqrt(sum |P|^2 * sum |T|^2)
i.e. the correlation between percept and photo restricted to that ring.
Null: the same with each percept paired to a DIFFERENT photo (20 random
pairings); a ring counts as delivered when its r exceeds the null mean + 3 sd.

The cutoff is the highest ring that is delivered with every ring below it also
delivered. Reported as cycles/degree, the smallest feature (half a cycle) in
degrees, and a Snellen-style equivalent (20/20 = 30 cycles/degree). The grid
caps everything at 0.4 cycles/degree (20/1500), so an exact-map percept that
reaches the cap is limited by the grid, not by calibration.

Runs on the CPU from outputs/percept_metric_g24_pen512_<cond>.npz
(scripts/percept_metric_check.py). Usage:
    python scripts/resolution_transfer.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

import stimulation_model_study as sms  # noqa: E402

GRID, WINDOW_DEG = 24, 30.0
CONDS = ("naive", "single", "wide", "ens4", "exact")
NULL_PAIRINGS = 20
OUT = Path("outputs/resolution_transfer.json")


def spectra(x):
    """(N, 24*24) -> (N, 24, 24) complex spectra of the mean-removed, Hann-windowed maps."""
    x = x.reshape(-1, GRID, GRID).double()
    x = x - x.mean((1, 2), keepdim=True)
    w = torch.hann_window(GRID, periodic=False, dtype=torch.float64)
    return torch.fft.fft2(x * (w[:, None] * w[None, :]))


def rings():
    f = torch.fft.fftfreq(GRID) * GRID                     # cycles per window
    k = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2).round().long()
    return k                                               # 0 .. 17; rings 1..12 are inside the grid limit


def transfer(P, T, k):
    out = []
    for ring in range(1, GRID // 2 + 1):
        m = k == ring
        p, t = P[:, m], T[:, m]
        num = (p * t.conj()).real.sum()
        den = torch.sqrt((p.abs() ** 2).sum() * (t.abs() ** 2).sum()) + 1e-12
        out.append(float(num / den))
    return np.array(out)


def main():
    _, test = sms.load_images(torch.device("cpu"), 2 * GRID)
    small = F.avg_pool2d(test[:, None], 2)[:, 0].flatten(1)
    T = spectra(small)
    k = rings()
    cpd = np.arange(1, GRID // 2 + 1) / WINDOW_DEG
    rng = np.random.default_rng(0)
    out = {"cycles_per_degree": cpd.tolist(), "grid_limit_cpd": GRID / 2 / WINDOW_DEG, "rows": {}}

    print(f"rings: {cpd[0]:.3f} .. {cpd[-1]:.3f} cycles/degree (grid limit {GRID / 2 / WINDOW_DEG:.2f})")
    header = " ".join(f"{c:5.2f}" for c in cpd)
    print(f"{'cond':7s} cpd:  {header}")
    for cond in CONDS:
        pm = torch.as_tensor(np.load(f"outputs/percept_metric_g24_pen512_{cond}.npz")["pm"])
        P = spectra(pm)
        r = transfer(P, T, k)
        nulls = []
        for _ in range(NULL_PAIRINGS):
            perm = rng.permutation(len(P))
            while (perm == np.arange(len(P))).any():       # every percept gets a different photo
                perm = rng.permutation(len(P))
            nulls.append(transfer(P, T[perm], k))
        nulls = np.array(nulls)
        thr = nulls.mean(0) + 3 * nulls.std(0)
        ok = r > thr
        cut = 0
        while cut < len(ok) and ok[cut]:
            cut += 1
        cutoff = float(cpd[cut - 1]) if cut else 0.0
        row = {"transfer_r": r.tolist(), "null_mean": nulls.mean(0).tolist(), "null_sd": nulls.std(0).tolist(),
               "delivered": ok.tolist(), "cutoff_cpd": cutoff,
               "smallest_feature_deg": (0.5 / cutoff) if cutoff else None,
               "snellen_denominator": (20 * 30 / cutoff) if cutoff else None,
               "at_grid_limit": bool(cut == len(ok))}
        out["rows"][cond] = row
        marks = " ".join(f"{v:5.2f}" + ("" if o else "") for v, o in zip(r, ok))
        print(f"{cond:7s} r:    {marks}")
        print(f"{'':7s} ok:   " + " ".join(f"{'  yes' if o else '   - '}" for o in ok))
    print()
    for cond, row in out["rows"].items():
        if row["cutoff_cpd"]:
            lim = " (the grid's own limit)" if row["at_grid_limit"] else ""
            print(f"  {cond:7s} delivers up to {row['cutoff_cpd']:.3f} cycles/degree{lim}: smallest feature "
                  f"~{row['smallest_feature_deg']:.1f} deg, Snellen ~20/{row['snellen_denominator']:.0f}")
        else:
            print(f"  {cond:7s} delivers no band reliably")
    OUT.write_text(json.dumps(out, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
