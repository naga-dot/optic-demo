"""
Whole-field optic nerve stimulation: calibration and electrode comparison.

Uses realretina.nerve.stimulation. Natural images are the Goldin 2022 van
Hateren photos, downsampled to 48x48 to fill a 30-degree camera window.

1. CALIBRATION against the two human optic nerve implants
   AV-DONE   penetrating wires in the optic disc; phosphene thresholds 5-70 uA.
             Reported: current an electrode needs to activate 100 and 1,000
             real axons.
   MiViP     4-contact spiral cuff; localized phosphenes spread across the
             visual field. Reported: for each contact at a current activating
             ~1% of all axons, where in the camera window the activated fibres
             point (centroid) and how spread out they are.

2. STIMULATION WITH A NAIVE STRATEGY
   Each electrode is assigned the visual location of the fibres it reaches
   most easily; its amplitude runs from the current that first activates ~100
   axons to the current that activates ~3,000, in proportion to local
   brightness. This is roughly how existing implants map images to current.
   ON and OFF fibres near an electrode are activated together.

   Scored on 280 held-out images in two ways, because they answer different
   questions:

   NATURAL CODE -- does stimulation reproduce the retina's own code?
     A linear decoder of the modelled retina code, trained on 2,600 other
     images, reads the evoked activity.
       code match       correlation between evoked and intended population code
       brightness r     reconstruction vs image
       contrast r       local 3x3 contrast of reconstruction vs image
       identification   top-1 among the 280 test images (chance 0.36%)

   PERCEPT -- what would a patient see?
     Phosphene map (Stimulator.phosphene_map): light wherever fibres fired,
     whatever their type, on the 24x24 visual grid. This is the standard model
     of prosthetic vision and matches what human optic nerve implants produced.
       percept brightness r / contrast r / identification, against the image
       at the same 24x24 resolution

   ON and OFF fibres sit intermixed, so any electrode activates both. A decoder
   of the natural code reads that as cancelling out; the percept does not.

   A cuff with tight retinotopy (jitter 0-100 um) produces no percept inside
   the camera window: central-field fibres sit in the inner disc (radius
   ~1,060 um), at least ~540 um from a contact, where thresholds are ~550 uA
   (midget) and ~280 uA (parasol) -- far above the currents that activate the
   outer fibres. Only looser retinotopy brings some of them near the surface.
   This matches MiViP's mostly peripheral phosphenes.

RESULTS (2026-09-14; 280 test images, chance identification 0.36%)
   Natural-code decoding is at chance for every design. Percept identification:
   cuff 4/16/64: 2.5/7.9/5.7%; penetrating 16/64/256/512: 7.9/12.9/13.2/11.8%
   at jitter 300 um. Penetrating 256 by jitter 0/100/300/1000 um:
   66.8/52.9/13.2/2.1%. Percept brightness r 0.42 (256) vs mean-image floor
   0.22; percept contrast r ~0 everywhere.

Usage:
    python scripts/stimulation_model_study.py
"""

import json
import sys
import time
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")

from realretina import config  # noqa: E402
from realretina.decoding import fit_ridge  # noqa: E402
from realretina.datasets.goldin import Goldin2022RetinaDataset  # noqa: E402
from realretina.nerve.stimulation import (  # noqa: E402
    Anatomy, FibrePopulation, RetinaCode, Stimulator, cuff, evoke, naive_amplitudes, penetrating,
)

N_FIT = 2600
BATCH = 12
ALPHAS = np.logspace(-3, 3, 13)
AXONS_ON, AXONS_CAP = 100, 3000


def load_images(dev, size):
    h5 = config.goldin_h5()
    imgs = [Goldin2022RetinaDataset(h5, split=s).stimulus for s in ("train", "val", "test")]
    x = torch.tensor(np.concatenate(imgs), dtype=torch.float32, device=dev)[:, None]
    x = F.interpolate(x, size=(size, size), mode="area")[:, 0]
    return x[:2910], x[2910:]                      # fit+select pool, held-out test (280)


def per_image_r(P, T):
    P = P - P.mean(1, keepdim=True)
    T = T - T.mean(1, keepdim=True)
    return (P * T).sum(1) / (torch.sqrt((P ** 2).sum(1) * (T ** 2).sum(1)) + 1e-12)


def contrast(imgs, size):
    x = imgs.reshape(-1, 1, size, size)
    m = F.avg_pool2d(F.pad(x, [1] * 4, mode="reflect"), 3, 1)
    m2 = F.avg_pool2d(F.pad(x * x, [1] * 4, mode="reflect"), 3, 1)
    return (m2 - m * m).clamp(min=0).sqrt().reshape(len(imgs), -1)


def fit_decoder(codes, imgs, codes_sel, imgs_sel):
    """
    Ridge decoder codes -> images, strength tuned on the selection split.
    Delegates to realretina.decoding.fit_ridge, which solves in whichever of
    feature space or image-count space is smaller -- identical answers, but it
    keeps working when finer grids make the code far longer than the image set.
    """
    decode, _ = fit_ridge(codes, imgs, codes_sel, imgs_sel, alphas=ALPHAS)
    return decode


def score(decode, codes, target_codes, imgs, size):
    rec = decode(codes)
    truth = imgs.reshape(len(imgs), -1)
    Rn = (rec - rec.mean(1, keepdim=True)) / (rec.std(1, keepdim=True) + 1e-9)
    Tn = (truth - truth.mean(1, keepdim=True)) / (truth.std(1, keepdim=True) + 1e-9)
    sim = Rn @ Tn.T / Rn.shape[1]
    top1 = float((sim.argmax(1) == torch.arange(len(imgs), device=imgs.device)).float().mean())
    return {
        "code_r": float(per_image_r(codes, target_codes).nanmean()),
        "brightness_r": float(per_image_r(rec, truth).mean()),
        "contrast_r": float(per_image_r(contrast(rec, size), contrast(truth, size)).mean()),
        "identify_top1": top1,
    }


def percept_score(pm, imgs):
    small = F.avg_pool2d(imgs[:, None], 2)[:, 0].flatten(1)
    g = int(round(small.shape[1] ** 0.5))
    Pn = (pm - pm.mean(1, keepdim=True)) / (pm.std(1, keepdim=True) + 1e-9)
    Tn = (small - small.mean(1, keepdim=True)) / (small.std(1, keepdim=True) + 1e-9)
    top1 = float(((Pn @ Tn.T).argmax(1) == torch.arange(len(imgs), device=imgs.device)).float().mean())
    return {"percept_brightness_r": float(torch.nan_to_num(per_image_r(pm, small)).mean()),
            "percept_contrast_r": float(torch.nan_to_num(per_image_r(contrast(pm, g), contrast(small, g))).mean()),
            "percept_identify_top1": top1}


def calibrate(fibres, a):
    res = {}
    stim = Stimulator(fibres, penetrating(64, a))
    for n in (100, 1000):
        q = stim.threshold_quantile(n).cpu().numpy()
        res[f"penetrating_uA_for_{n}_axons"] = [float(np.nanpercentile(q, p)) for p in (25, 50, 75)]
    c = Stimulator(fibres, cuff(4, a))
    k = int(0.01 * a.n_sim)
    contacts = []
    for e in range(4):
        t = c.thr[c.e_idx == e]
        if len(t) < k:
            contacts.append(None)
            continue
        amp = torch.kthvalue(t, k).values.item()
        amps = torch.zeros(1, 4, device=t.device)
        amps[0, e] = amp
        act = c.activate(amps)[0] > 0
        vis = fibres.vis[act]
        vis = vis[torch.isfinite(vis[:, 0])]
        contacts.append({"uA": amp, "window_share": float(len(vis) / act.sum()),
                         "centroid_deg": vis.mean(0).tolist(), "spread_deg": vis.std(0).tolist()})
    res["cuff4_contacts_at_1pct"] = contacts
    return res


def run_config(label, a, electrodes, codes_t, imgs_t, decode, size, fibres=None):
    fibres = fibres or FibrePopulation(a, device=imgs_t.device)
    stim = Stimulator(fibres, electrodes)
    amps = naive_amplitudes(stim, imgs_t, a)
    ev, pm = evoke(stim, amps)
    s = score(decode, ev, codes_t, imgs_t, size)
    s.update(percept_score(pm, imgs_t))
    s["mean_uA"] = float(amps[amps > 0].mean()) if (amps > 0).any() else 0.0
    s["usable_electrodes"] = int((amps.max(0).values > 0).sum())
    s["share_of_axons_active"] = float((ev.mean()))
    print(f"  {label:30s} NATURAL code {s['code_r']:5.3f} bright {s['brightness_r']:6.3f} id "
          f"{100 * s['identify_top1']:4.1f}% | PERCEPT bright {s['percept_brightness_r']:5.3f} contrast "
          f"{s['percept_contrast_r']:5.3f} id {100 * s['percept_identify_top1']:5.1f}% | "
          f"{s['usable_electrodes']:3d} el, mean {s['mean_uA']:5.1f} uA", flush=True)
    return s


def main():
    dev = config.resolve_device()
    a = Anatomy()
    size = 2 * a.grid
    pool, test = load_images(dev, size)
    fit, sel = pool[:N_FIT], pool[N_FIT:]
    code = RetinaCode(a.grid, device=dev).fit(fit)
    decode = fit_decoder(code(fit), fit.flatten(1), code(sel), sel.flatten(1))
    codes_t = code(test)
    out = {"anatomy": {k: v for k, v in a.__dict__.items()}, "test_images": len(test)}

    perfect = score(decode, codes_t, codes_t, test, size)
    floor_rec = decode(torch.zeros_like(codes_t)) * 0 + fit.flatten(1).mean(0)
    truth = test.flatten(1)
    floor = {"brightness_r": float(per_image_r(floor_rec, truth).mean()),
             "contrast_r": float(per_image_r(contrast(floor_rec, size), contrast(truth, size)).mean()),
             "identify_top1": 1 / len(test)}
    small = F.avg_pool2d(test[:, None], 2)[:, 0].flatten(1)
    mean_small = F.avg_pool2d(fit[:, None], 2)[:, 0].flatten(1).mean(0).expand(len(test), -1)
    floor["percept_brightness_r"] = float(per_image_r(mean_small, small).mean())
    floor["percept_contrast_r"] = float(per_image_r(contrast(mean_small, a.grid), contrast(small, a.grid)).mean())
    out["perfect"], out["floor"] = perfect, floor
    print(f"perfect delivery: {perfect}\nfloor: {floor}")

    t0 = time.time()
    fibres = FibrePopulation(a, device=dev)
    print(f"\nfibres: {a.n_sim} simulated ({a.axons_per_fibre:.0f} axons each), "
          f"{fibres.empty_groups} empty groups, built in {time.time() - t0:.1f}s")

    print("\nCALIBRATION")
    cal = calibrate(fibres, a)
    out["calibration"] = cal
    print(json.dumps(cal, indent=1))

    print("\nELECTRODE DESIGNS (default anatomy, jitter 300 um, K 1500)")
    designs = [("cuff", n) for n in (4, 16, 64)] + [("penetrating", n) for n in (16, 64, 256, 512)]
    out["designs"] = {}
    for kind, n in designs:
        el = cuff(n, a) if kind == "cuff" else penetrating(n, a)
        out["designs"][f"{kind}_{n}"] = run_config(f"{kind} {n}", a, el, codes_t, test, decode, size, fibres)

    print("\nRETINOTOPIC JITTER SWEEP")
    out["jitter"] = {}
    for j in (0, 100, 300, 1000):
        aj = replace(a, jitter_um=float(j))
        for kind, n in (("cuff", 16), ("penetrating", 256)):
            el = cuff(n, aj) if kind == "cuff" else penetrating(n, aj)
            out["jitter"][f"{kind}_{n}_jitter{j}"] = run_config(f"{kind} {n}, jitter {j} um", aj, el, codes_t, test,
                                                                decode, size)

    print("\nTHRESHOLD CONSTANT SWEEP (penetrating 256)")
    out["K"] = {}
    for K in (750, 1500, 3000):
        aK = replace(a, K_uA_mm2=float(K))
        out["K"][f"K{K}"] = run_config(f"penetrating 256, K {K}", aK, penetrating(256, aK), codes_t, test, decode,
                                       size)

    with open("outputs/stimulation_model_study.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nsaved outputs/stimulation_model_study.json")


if __name__ == "__main__":
    main()
