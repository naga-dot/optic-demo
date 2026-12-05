"""
What a real device could know about the nerve: calibrated belief models.

The stimulation engine optimises currents through a model of which fibres
each electrode activates and what each fibre signals. Until now it was handed
the true simulated nerve. A real implant only has what it can measure, so here
the engine gets a BELIEF: an imperfect copy of the nerve. Currents are chosen
on the belief and scored on the truth.

Two kinds of belief:

1. RECORDED (`recorded_belief`): electrodes that can also record pick up
   individual fibres' spikes when they stimulate (as in record-and-stimulate
   retinal work). For the fibres it detects, the device measures activation
   thresholds with some error. What each fibre MEANS must be inferred:
     detect       share of fibres the device detects at all; the rest still
                  fire in reality but the engine does not know they exist
     thr_noise    log-normal error on measured thresholds (0.2 = ~20%)
     loc_err_deg  error in each fibre's inferred visual location
     onoff_acc    chance ON vs OFF is identified correctly (0.5 = unknown).
                  No method exists yet in blind patients; this is the key
                  open question
     size_acc     chance midget vs parasol is right; conduction velocity
                  scales with axon diameter, so this is plausibly high

2. PHOSPHENE REPORTS ONLY (`phosphene_belief`): no recording. The patient
   reports, for each electrode, where its phosphene appears and the current at
   which it becomes visible. The device knows the anatomy only statistically:
   the belief is a different random draw of the same nerve anatomy, shifted so
   each electrode's phosphene lands where the patient reported it (with
   `report_err_deg` error), and thresholds rescaled per electrode to the
   reported ones. Cell types of individual fibres are unknowable.
"""

from dataclasses import replace
from types import SimpleNamespace

import torch

from realretina.nerve.stimulation import TYPES, FibrePopulation, Stimulator


def _grid_cell(vis, a):
    half = a.window_deg / 2
    gx = ((vis[:, 0] + half) / a.window_deg * a.grid).long().clamp(0, a.grid - 1)
    gy = ((vis[:, 1] + half) / a.window_deg * a.grid).long().clamp(0, a.grid - 1)
    inside = torch.isfinite(vis[:, 0]) & (vis[:, 0].abs() < half) & (vis[:, 1].abs() < half)
    return torch.where(inside, gy * a.grid + gx, torch.full_like(gx, -1))


def _belief_stimulator(template, fibres_ns, e_idx, f_idx, thr):
    b = Stimulator.__new__(Stimulator)
    b.n_electrodes, b.max_uA, b.fibres = template.n_electrodes, template.max_uA, fibres_ns
    b.e_idx, b.f_idx, b.thr = e_idx, f_idx, thr
    return b


def _fibres_ns(src, vis, group):
    a = src.anatomy
    n_groups = a.grid * a.grid * len(TYPES)
    counts = torch.bincount(group[group >= 0], minlength=n_groups).float()
    return SimpleNamespace(anatomy=a, device=src.device, pos=src.pos, vis=vis, diameter=src.diameter,
                           group=group, n_groups=n_groups, group_counts=counts.clamp(min=1),
                           empty_groups=int((counts == 0).sum()))


def recorded_belief(stim, detect=1.0, thr_noise=0.0, loc_err_deg=0.0, onoff_acc=1.0, size_acc=1.0, seed=1):
    f = stim.fibres
    a = f.anatomy
    dev = f.pos.device
    g = torch.Generator(device=dev).manual_seed(seed)
    n = len(f.pos)
    detected = torch.rand(n, generator=g, device=dev) < detect
    keep = detected[stim.f_idx]
    thr = stim.thr[keep] * torch.exp(torch.randn(int(keep.sum()), generator=g, device=dev) * thr_noise)

    vis = f.vis + torch.randn(n, 2, generator=g, device=dev) * loc_err_deg
    true_type = torch.where(f.group >= 0, f.group % len(TYPES), torch.full_like(f.group, -1))
    t = true_type.clone()
    flip_onoff = torch.rand(n, generator=g, device=dev) > onoff_acc
    flip_size = torch.rand(n, generator=g, device=dev) > size_acc
    t = torch.where((t >= 0) & flip_onoff, t ^ 1, t)                     # TYPES: bit 0 = OFF, bit 1 = parasol
    t = torch.where((t >= 0) & flip_size, t ^ 2, t)
    cell = _grid_cell(vis, a)
    group = torch.where((t >= 0) & (cell >= 0) & detected, cell * len(TYPES) + t, torch.full_like(t, -1))
    return _belief_stimulator(stim, _fibres_ns(f, vis, group), stim.e_idx[keep], stim.f_idx[keep], thr)


def phosphene_belief(stim, electrodes_um, report_err_deg=1.0, seed=1, anatomy_seed=None, anatomy_overrides=None):
    """
    `seed` fixes what the PATIENT REPORTED (one patient, one set of reports).
    `anatomy_seed` fixes the guess at the unknown anatomy behind those reports;
    it defaults to `seed`, which reproduces the single-belief behaviour exactly.
    Varying anatomy_seed alone gives several nerves consistent with the SAME
    reports -- the ensemble the uncertainty-aware engine optimises over.
    `anatomy_overrides` (e.g. {"jitter_um": 150}) makes the device's statistical
    model of the nerve WRONG in a chosen way, to test what happens when the device
    does not know the nerve's true statistics.
    """
    f = stim.fibres
    a = f.anatomy
    dev = f.pos.device
    g = torch.Generator(device=dev).manual_seed(seed)

    a_seed = seed if anatomy_seed is None else anatomy_seed
    fb = FibrePopulation(replace(a, seed=a.seed + 1000 + a_seed, **(anatomy_overrides or {})),
                         device=dev)                                    # statistical anatomy
    sb = Stimulator(fb, electrodes_um, max_uA=stim.max_uA)

    reported = stim.electrode_visual_location()
    reported = reported + torch.randn(reported.shape, generator=g, device=dev) * report_err_deg
    believed = sb.electrode_visual_location()
    shift = torch.nan_to_num(reported - believed)
    true_thr = stim.threshold_quantile(100)
    belief_thr = sb.threshold_quantile(100)
    ratio = torch.nan_to_num(true_thr / belief_thr, nan=1.0)

    best_e = torch.full((len(fb.pos),), -1, device=dev, dtype=torch.long)
    best_t = torch.full((len(fb.pos),), float("inf"), device=dev)
    best_t = best_t.scatter_reduce(0, sb.f_idx, sb.thr, reduce="amin")
    is_best = sb.thr <= best_t[sb.f_idx]
    best_e[sb.f_idx[is_best]] = sb.e_idx[is_best]
    vis = fb.vis.clone()
    has = (best_e >= 0) & torch.isfinite(vis[:, 0])
    vis[has] = vis[has] + shift[best_e[has]]
    t = torch.where(fb.group >= 0, fb.group % len(TYPES), torch.full_like(fb.group, -1))
    cell = _grid_cell(vis, a)
    group = torch.where((t >= 0) & (cell >= 0), cell * len(TYPES) + t, torch.full_like(t, -1))
    thr = sb.thr * ratio[sb.e_idx]
    return _belief_stimulator(sb, _fibres_ns(fb, vis, group), sb.e_idx, sb.f_idx, thr)
