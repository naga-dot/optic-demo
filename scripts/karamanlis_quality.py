"""
Quality audit of Karamanlis et al. 2024 flashed-natural-image sessions.

More cells only help if the cells are real, clean and reliable. For every
session with an `imagesequence` stimulus this checks:

  sort grade     the lab's manual curation grade per unit (1 best .. 3 worst)
  refractory     share of inter-spike intervals under 1.5 ms. A real neuron
                 cannot fire again that fast, so violations mean the unit mixes
                 spikes from more than one cell.
  duplicates     unit pairs whose spikes coincide within 1 ms far more than
                 chance -- likely one cell split into two units
  reliability    split-half correlation of spike counts across images between
                 odd and even repeats, Spearman-Brown corrected (noise ceiling)
  stability      firing in the first vs second half of the session
  coverage       receptive fields from the natural-image spike-triggered
                 average; share of the image covered by localized fields
  data volume    distinct images, natural vs artificial, repeats per image

Usage:
    python scripts/karamanlis_quality.py
Writes outputs/karamanlis_quality.json and prints a per-session table.
"""

import json
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage, sparse

RAW = Path("data/karamanlis_2024/raw")
EXTRACT = Path("data/karamanlis_2024/sessions")
ISI_LIMIT_S = 0.0015
RELIABLE = 0.5          # Spearman-Brown split-half r a cell must reach to count as reliable
MAX_VIOLATION = 0.01    # at most 1% of inter-spike intervals under the refractory limit
DUP_FRACTION = 0.3      # share of the smaller unit's spikes coinciding within 1 ms
STA_SIDE = 64


def mat_str(ds):
    return "".join(chr(c) for c in np.array(ds).ravel())


def extract(zip_path):
    out = EXTRACT / zip_path.stem
    with zipfile.ZipFile(zip_path) as z:
        wanted = [n for n in z.namelist()
                  if n.endswith(("expdata.mat", "imagesequence_data.mat"))]
        if not any(n.endswith("imagesequence_data.mat") for n in wanted):
            return None
        for n in wanted:
            target = EXTRACT / n
            if not target.exists():
                z.extract(n, EXTRACT)
    return out


def refractory_and_duplicates(spiketimes, n_units, fs):
    t = spiketimes[0].astype(np.int64)
    u = spiketimes[1].astype(np.int64) - 1          # MATLAB 1-based unit index
    violation = np.zeros(n_units)
    counts = np.bincount(u, minlength=n_units)
    for k in range(n_units):
        st = np.sort(t[u == k])
        if len(st) > 1:
            violation[k] = np.mean(np.diff(st) < ISI_LIMIT_S * fs)

    # coincident spikes within +/-1 ms, via 1 ms bins dilated by one bin
    bins = (t / fs * 1000).astype(np.int64)
    n_bins = bins.max() + 2
    S = sparse.csr_matrix((np.ones(len(bins)), (u, bins)), shape=(n_units, n_bins))
    S.data[:] = 1
    Sd = S + sparse.csr_matrix((S.data, S.indices + 1, S.indptr), shape=(n_units, n_bins))
    Sd.data[:] = 1
    C = (S @ Sd.T).toarray()
    np.fill_diagonal(C, 0)
    frac = C / np.maximum(np.minimum.outer(counts, counts), 1)
    pairs = [(i, j, float(frac[i, j])) for i in range(n_units) for j in range(i + 1, n_units)
             if max(frac[i, j], frac[j, i]) > DUP_FRACTION and min(counts[i], counts[j]) > 50]
    return violation, counts, pairs


def reliability(trial_counts, order, n_images):
    """Split-half (odd vs even repeat) correlation across images, per unit."""
    half = [np.zeros((n_images, trial_counts.shape[1])), np.zeros((n_images, trial_counts.shape[1]))]
    ok = np.zeros(n_images, bool)
    for img in range(1, n_images + 1):
        trials = np.flatnonzero(order == img)
        if len(trials) < 2:
            continue
        half[0][img - 1] = trial_counts[trials[0::2]].mean(0)
        half[1][img - 1] = trial_counts[trials[1::2]].mean(0)
        ok[img - 1] = True
    a, b = half[0][ok], half[1][ok]
    a, b = a - a.mean(0), b - b.mean(0)
    r = (a * b).sum(0) / (np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)) + 1e-12)
    return np.clip(2 * r / (1 + r), -1, 1)


def coverage(images, trial_counts, order, cells):
    """Natural-image STA per cell, localized RF share and union coverage of the frame."""
    n_img = images.shape[0]
    small = np.stack([ndimage.zoom(images[i].astype(np.float32), STA_SIDE / images.shape[1], order=1)
                      for i in range(n_img)])
    X = small.reshape(n_img, -1)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    resp = np.zeros((n_img, trial_counts.shape[1]))
    for img in range(1, n_img + 1):
        tr = np.flatnonzero(order == img)
        if len(tr):
            resp[img - 1] = trial_counts[tr].mean(0)
    R = resp[:, cells]
    sta = ((R - R.mean(0)).T @ X) / n_img                  # (cells, pixels)

    covered = np.zeros(STA_SIDE * STA_SIDE, bool)
    localized = 0
    for field in np.abs(sta):
        snr = field.max() / (np.median(field) * 1.4826 + 1e-12)
        if snr < 6:                                         # no clear receptive field
            continue
        localized += 1
        m = field.reshape(STA_SIDE, STA_SIDE)
        mask = m > np.median(m) + 0.5 * (m.max() - np.median(m))
        lab, _ = ndimage.label(mask)
        peak = np.unravel_index(m.argmax(), m.shape)
        covered |= (lab == lab[peak]).ravel()
    return localized, float(covered.mean())


def audit(session_dir):
    name = session_dir.name
    exp = h5py.File(session_dir / "expdata.mat", "r")
    img = h5py.File(session_dir / "imagesequence_data.mat", "r")

    animal = mat_str(exp["animal"])
    fs = float(exp["fs"][()].item())
    units = np.array(exp["units"]).T
    n_units = units.shape[0]
    grade = units[:, 3].astype(int)
    labels = [mat_str(exp[r]) for r in np.array(exp["typelabels"]).ravel()]
    clus = np.array(exp["cellclus_id"]).ravel().astype(int)

    tc = np.array(img["trialCounts"])
    tc = tc if tc.shape[1] == n_units else tc.T
    order = np.array(img["presentOrder"]).ravel().astype(int)
    art = np.array(img["isartificial"]).ravel().astype(bool)
    n_images = art.size
    reps = np.bincount(order, minlength=n_images + 1)[1:]

    violation, spikes, dup_pairs = refractory_and_duplicates(np.array(img["rawdata/spiketimes"]), n_units, fs)
    ceiling = reliability(tc, order, n_images)

    half = len(order) // 2
    early, late = tc[:half].mean(0), tc[half:].mean(0)
    active = (early + late) > 0.1
    drift = np.abs(late - early) / np.maximum((late + early) / 2, 1e-9)

    in_dup = {i for i, j, _ in dup_pairs} | {j for i, j, _ in dup_pairs}
    clean = (violation <= MAX_VIOLATION) & (grade <= 2)
    good = clean & (ceiling >= RELIABLE) & np.array([k not in in_dup for k in range(n_units)])

    images = np.array(img["imageEnsemble"])                  # (n_images, H, W)
    localized, covered = coverage(images, tc, order, np.flatnonzero(good)) if good.any() else (0, 0.0)

    pixel_um = float(exp["projector/pixelsize"][()].item()) * 1e6
    spacing_um = float(exp["array/distelectrodes"][()].item()) * 1e6

    return {
        "session": name, "animal": animal, "units": n_units,
        "grade_counts": {int(g): int((grade == g).sum()) for g in (1, 2, 3)},
        "types": {("unclassified" if k == 0 else labels[k - 1]): int((clus == k).sum()) for k in np.unique(clus)},
        "median_violation_pct": float(100 * np.median(violation)),
        "units_over_violation_limit": int((violation > MAX_VIOLATION).sum()),
        "duplicate_pairs": len(dup_pairs),
        "median_ceiling": float(np.median(ceiling[active])) if active.any() else float("nan"),
        "reliable_units": int((ceiling >= RELIABLE).sum()),
        "median_drift_pct": float(100 * np.median(drift[active])) if active.any() else float("nan"),
        "good_units": int(good.sum()),
        "good_localized_rf": int(localized),
        "coverage_pct": float(100 * covered),
        "images": int(n_images), "natural_images": int((~art).sum()),
        "repeats_median": float(np.median(reps)),
        "image_mm": float(images.shape[1] * pixel_um / 1000), "electrode_spacing_um": spacing_um,
    }


def main():
    zips = sorted(RAW.glob("*.zip"))
    if not zips:
        sys.exit("no sessions in data/karamanlis_2024/raw -- run scripts/download_karamanlis.py")

    results = []
    for z in zips:
        d = extract(z)
        if d is None:
            print(f"  {z.stem}: no imagesequence stimulus, skipped", flush=True)
            continue
        print(f"  auditing {z.stem} ...", flush=True)
        results.append(audit(d))

    with open("outputs/karamanlis_quality.json", "w") as fh:
        json.dump(results, fh, indent=2)

    hdr = (f"\n{'session':42s} {'units':>5s} {'g1/g2/g3':>10s} {'refr>1%':>7s} {'dups':>4s} "
           f"{'ceil':>5s} {'reliab':>6s} {'drift%':>6s} {'GOOD':>5s} {'RF':>4s} {'cover%':>6s} "
           f"{'imgs(nat)':>10s} {'reps':>4s}")
    print(hdr + "\n" + "-" * len(hdr))
    for r in results:
        g = r["grade_counts"]
        print(f"{r['session']:42s} {r['units']:5d} {g[1]:>3d}/{g[2]:>2d}/{g[3]:>2d} "
              f"{r['units_over_violation_limit']:7d} {r['duplicate_pairs']:4d} {r['median_ceiling']:5.2f} "
              f"{r['reliable_units']:6d} {r['median_drift_pct']:6.1f} {r['good_units']:5d} "
              f"{r['good_localized_rf']:4d} {r['coverage_pct']:6.1f} "
              f"{r['images']:>4d}({r['natural_images']:>3d}) {r['repeats_median']:4.0f}")
    print("\nGOOD = sort grade 1-2, <=1% refractory violations, split-half ceiling >= 0.5, not in a duplicate pair")
    print("saved outputs/karamanlis_quality.json")


if __name__ == "__main__":
    main()
