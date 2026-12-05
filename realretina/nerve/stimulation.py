"""
Whole-field optic nerve stimulation model.

WHY A NEW MODEL
realretina.nerve.model placed ~100 recorded cells from one ~1 mm^2 retinal
patch across the whole 3 mm nerve cross-section, and treated electrodes as
reading them. Both choices are optimistic. A 1 mm^2 retinal patch holds a
thousandth-order share of the nerve's ~1.2 million axons, so its fibres occupy
a spot on the order of 100 um across -- smaller than a single electrode's
reach. A realistic model has to (1) represent the whole visual field at real
fibre density and (2) model what stimulation ACTIVATES, not what an electrode
could read.

WHAT IT MODELS
  visual field   a square window of `window_deg` degrees (the camera's view),
                 divided into a grid of locations
  retina code    per location, four ganglion-cell populations (ON/OFF midget,
                 ON/OFF parasol) with rectified difference-of-Gaussians
                 receptive fields. This is a deliberately simple LN retina:
                 enough to ask how much spatial structure survives the nerve,
                 not a claim about the full retinal code.
  fibres         simulated fibres, each standing for many real axons, placed
                 in a circular nerve cross-section. Location in the nerve
                 follows eccentricity (fibre-count-preserving radius) and polar
                 angle, then Gaussian jitter of `jitter_um` models the loose,
                 partly scrambled retinotopy of the optic nerve. Fibres for the
                 rest of the retina, outside the camera window, fill the outer
                 annulus: they are activated too but carry nothing decodable.
  thresholds     Stoney-style current-distance law for extracellular
                 stimulation: I_th = I0 + K * r^2 / (diameter / 1 um), r in mm.
                 Thicker fibres (parasol) activate at lower current.
  activation     interleaved pulses (no field summation between electrodes):
                 a fibre fires if any electrode's amplitude exceeds its
                 threshold to that fibre. All-or-none.

ASSUMPTIONS AND THEIR SOURCES (all exposed as parameters for sensitivity runs)
  1.2 M axons, 3 mm neural diameter        human optic nerve, typical values
  midget 70%, parasol 10%, other 20%       primate RGC composition
  diameters midget 0.8, parasol 1.6,       optic nerve axons are mostly ~0.5-2 um;
    other 1.0 um (log-normal, sd 0.25)       parasol axons thicker than midget
  K = 1500 uA/mm^2, I0 = 3 uA              chosen so electrodes inside the nerve
                                            reach thresholds of ~5-70 uA for
                                            nearby fibres, the range reported by
                                            AV-DONE (Osaka); swept 750-3000
  fraction of fibres in the camera window  0.5 by default; swept
  foveal overrepresentation                density ~ 1 / (1 + ecc / 2 deg)^2
  jitter 300 um                            retinotopy is loosely preserved;
                                            swept 0-1000 um

WHAT IT IS NOT: no axon cable dynamics, no temporal pulse effects, no
adaptation, no field interaction between simultaneously active electrodes,
no cortical percept model. Decoding uses a linear read-out of the modelled
retina code, trained on natural images.
"""

from dataclasses import dataclass, field, replace

import numpy as np
import torch
import torch.nn.functional as F

TYPES = ("ON_midget", "OFF_midget", "ON_parasol", "OFF_parasol")


@dataclass
class Anatomy:
    n_axons: float = 1.2e6
    nerve_radius_um: float = 1500.0
    window_deg: float = 30.0
    grid: int = 24
    frac_window: float = 0.5
    fovea_scale_deg: float = 2.0
    jitter_um: float = 300.0
    type_fractions: dict = field(default_factory=lambda: {
        "ON_midget": 0.35, "OFF_midget": 0.35, "ON_parasol": 0.05, "OFF_parasol": 0.05, "other": 0.20})
    diameter_um: dict = field(default_factory=lambda: {
        "ON_midget": 0.8, "OFF_midget": 0.8, "ON_parasol": 1.6, "OFF_parasol": 1.6, "other": 1.0})
    diameter_sd: float = 0.25
    n_sim: int = 60000
    K_uA_mm2: float = 1500.0
    I0_uA: float = 3.0
    seed: int = 0
    # How fibres are laid out in the nerve cross-section:
    #   "eccentric"       (default) radius follows eccentricity, angle follows polar
    #                     angle: central field at the centre, periphery at the rim
    #   "quadrant_wedge"  what tracing studies suggest near the eye (Fitzgibbon &
    #                     Taylor 1996; docs/literature_check.md): angle follows polar
    #                     angle (quadrant wedges), but central and peripheral fibres
    #                     are MIXED along each wedge, and macular fibres (within
    #                     macula_deg) are packed into a temporal sector of
    #                     macula_sector_deg. Jitter is added on top in both layouts.
    layout: str = "eccentric"
    macula_deg: float = 8.0
    macula_sector_deg: float = 90.0

    @property
    def axons_per_fibre(self):
        return self.n_axons / self.n_sim


def anatomy_for_grid(grid, **overrides):
    """
    The default anatomy at a different visual-field grid, with the number of
    simulated fibres scaled by the grid area so each (location, cell type)
    group keeps ~10 fibres. 24 -> 60k fibres, 48 -> 240k, 96 -> 960k (close to
    one simulated fibre per real axon; the real nerve has ~0.48 M typed axons
    in the 30-degree window, so 96 is about the finest grid it can support).
    """
    base = Anatomy()
    n_sim = int(round(base.n_sim * (grid / base.grid) ** 2))
    return replace(base, grid=grid, n_sim=n_sim, **overrides)


class FibrePopulation:
    """
    Simulated fibres. For each: position in the nerve (um), visual-field
    location (deg), grid cell and type index (-1 for fibres outside the camera
    window or of 'other' type, which are activated but not decodable), diameter.
    """

    def __init__(self, a: Anatomy, device="cpu"):
        rng = np.random.default_rng(a.seed)
        n_win = int(round(a.n_sim * a.frac_window))
        n_out = a.n_sim - n_win
        half = a.window_deg / 2

        # visual-field positions inside the window, sampled with foveal overrepresentation
        chunks, have = [], 0
        while have < n_win:                                # rejection sampling
            cand = rng.uniform(-half, half, size=(n_win * 4, 2))
            ecc = np.hypot(cand[:, 0], cand[:, 1])
            dens = 1.0 / (1.0 + ecc / a.fovea_scale_deg) ** 2
            kept = cand[rng.random(len(cand)) < dens]
            chunks.append(kept)
            have += len(kept)
        vis = np.concatenate(chunks)[:n_win]
        ecc = np.hypot(vis[:, 0], vis[:, 1])

        # radius in the window disc preserves cumulative fibre count by eccentricity
        R = a.nerve_radius_um
        R_win = R * np.sqrt(a.frac_window)
        rank = np.argsort(np.argsort(ecc))
        r_nerve = R_win * np.sqrt((rank + 0.5) / n_win)
        theta = np.arctan2(vis[:, 1], vis[:, 0])
        pos_win = np.c_[r_nerve * np.cos(theta), r_nerve * np.sin(theta)]

        r_out = np.sqrt(rng.uniform(R_win ** 2, R ** 2, n_out))
        t_out = rng.uniform(0, 2 * np.pi, n_out)
        pos_out = np.c_[r_out * np.cos(t_out), r_out * np.sin(t_out)]
        if a.layout == "quadrant_wedge":
            # separate stream, so vis, types and diameters stay identical to the default layout
            lrng = np.random.default_rng(a.seed + 7_000_000)
            half_sector = np.deg2rad(a.macula_sector_deg) / 2
            angle = np.where(ecc < a.macula_deg, np.pi + theta / np.pi * half_sector, theta)
            r_w = R * np.sqrt(lrng.uniform(0, 1, n_win))        # eccentricity mixed along the wedge
            pos_win = np.c_[r_w * np.cos(angle), r_w * np.sin(angle)]
            r_o = R * np.sqrt(lrng.uniform(0, 1, n_out))        # outside-window fibres over the whole disc
            pos_out = np.c_[r_o * np.cos(t_out), r_o * np.sin(t_out)]
        elif a.layout != "eccentric":
            raise ValueError(a.layout)

        pos = np.r_[pos_win, pos_out] + rng.normal(0, a.jitter_um, size=(a.n_sim, 2)) * (a.jitter_um > 0)
        rad = np.hypot(pos[:, 0], pos[:, 1])
        over = rad > R                                     # reflect jittered fibres back inside
        pos[over] *= ((2 * R - rad[over]) / rad[over])[:, None]

        names = list(a.type_fractions)
        probs = np.array([a.type_fractions[t] for t in names])
        tname = rng.choice(names, size=a.n_sim, p=probs / probs.sum())
        diam = np.array([a.diameter_um[t] for t in tname]) * np.exp(rng.normal(0, a.diameter_sd, a.n_sim))

        cell = np.full(a.n_sim, -1)
        gx = np.clip(((vis[:, 0] + half) / a.window_deg * a.grid).astype(int), 0, a.grid - 1)
        gy = np.clip(((vis[:, 1] + half) / a.window_deg * a.grid).astype(int), 0, a.grid - 1)
        cell[:n_win] = gy * a.grid + gx
        type_idx = np.array([TYPES.index(t) if t in TYPES else -1 for t in tname])
        group = np.where((cell >= 0) & (type_idx >= 0), cell * len(TYPES) + type_idx, -1)

        vis_all = np.full((a.n_sim, 2), np.nan)
        vis_all[:n_win] = vis
        self.anatomy = a
        self.device = device
        self.pos = torch.tensor(pos, dtype=torch.float32, device=device)
        self.vis = torch.tensor(vis_all, dtype=torch.float32, device=device)
        self.diameter = torch.tensor(diam, dtype=torch.float32, device=device)
        self.group = torch.tensor(group, device=device)
        self.n_groups = a.grid * a.grid * len(TYPES)
        counts = torch.bincount(self.group[self.group >= 0], minlength=self.n_groups).float()
        self.group_counts = counts.clamp(min=1)
        self.empty_groups = int((counts == 0).sum())


def cuff(n, anatomy: Anatomy, gap_um=100.0):
    """Contacts evenly spaced on a cuff around the nerve, `gap_um` outside the fibres."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = anatomy.nerve_radius_um + gap_um
    return np.c_[r * np.cos(t), r * np.sin(t)]


def penetrating(n, anatomy: Anatomy, radius_frac=0.9, seed=0):
    """Needle sites spread through the cross-section (sunflower packing, slight jitter)."""
    k = np.arange(n) + 0.5
    r = np.sqrt(k / n) * anatomy.nerve_radius_um * radius_frac
    th = np.pi * (1 + 5 ** 0.5) * k
    pos = np.c_[r * np.cos(th), r * np.sin(th)]
    return pos + np.random.default_rng(seed).normal(0, 10.0, pos.shape)


class Stimulator:
    """
    Thresholds from every electrode to every fibre, stored sparsely for pairs an
    electrode can reach within `max_uA`, and activation for batches of patterns.
    """

    def __init__(self, fibres: FibrePopulation, electrodes_um, max_uA=250.0, chunk=64):
        a = fibres.anatomy
        dev = fibres.device
        E = torch.tensor(np.asarray(electrodes_um), dtype=torch.float32, device=dev)
        self.n_electrodes = len(E)
        self.max_uA = max_uA
        self.fibres = fibres
        e_idx, f_idx, thr = [], [], []
        for i in range(0, len(E), chunk):
            d_mm = torch.cdist(E[i:i + chunk], fibres.pos) / 1000.0
            t = a.I0_uA + a.K_uA_mm2 * d_mm ** 2 / fibres.diameter[None, :]
            ok = t <= max_uA
            ei, fi = torch.nonzero(ok, as_tuple=True)
            e_idx.append(ei + i)
            f_idx.append(fi)
            thr.append(t[ok])
        self.e_idx, self.f_idx, self.thr = torch.cat(e_idx), torch.cat(f_idx), torch.cat(thr)

    def activate(self, amps):
        """amps (B, E) uA -> (B, n_fibres) float 0/1."""
        B = amps.shape[0]
        hit = (amps[:, self.e_idx] >= self.thr[None, :]).float()           # (B, pairs)
        out = torch.zeros(B, len(self.fibres.pos), device=amps.device)
        return out.scatter_reduce_(1, self.f_idx.expand(B, -1), hit, reduce="amax")

    def group_response(self, active):
        """(B, n_fibres) -> (B, n_groups) fraction of each decodable group activated."""
        g = self.fibres.group
        keep = g >= 0
        B = active.shape[0]
        out = torch.zeros(B, self.fibres.n_groups, device=active.device)
        out.scatter_add_(1, g[keep].expand(B, -1), active[:, keep])
        return out / self.fibres.group_counts

    def phosphene_map(self, active):
        """
        What a patient would report: (B, grid*grid) share of the camera-window
        fibres from each visual location that fired, regardless of cell type.

        This is the standard percept model for artificial stimulation (as in
        pulse2percept): activating fibres whose receptive fields sit at a
        location produces light there. It is what the four human cuff contacts
        in MiViP produced -- localized phosphenes -- even though ON and OFF
        fibres were activated together, which a decoder of the natural code
        would read as cancelling out.
        """
        f = self.fibres
        a = f.anatomy
        if not hasattr(self, "_cell"):
            half = a.window_deg / 2
            gx = ((f.vis[:, 0] + half) / a.window_deg * a.grid).long().clamp(0, a.grid - 1)
            gy = ((f.vis[:, 1] + half) / a.window_deg * a.grid).long().clamp(0, a.grid - 1)
            cell = torch.where(torch.isfinite(f.vis[:, 0]), gy * a.grid + gx, torch.full_like(gx, -1))
            keep = cell >= 0
            self._cell, self._keep = cell[keep], keep
            self._cell_n = torch.bincount(self._cell, minlength=a.grid ** 2).float().clamp(min=1)
        B = active.shape[0]
        out = torch.zeros(B, a.grid ** 2, device=active.device)
        out.scatter_add_(1, self._cell.expand(B, -1), active[:, self._keep])
        return out / self._cell_n

    def electrode_visual_location(self, per_electrode_weight_fn=None):
        """
        Where in the visual field each electrode 'points': mean visual location of
        the decodable window fibres it can activate, weighted by headroom below
        max_uA. Electrodes reaching no window fibres get NaN.
        """
        vis = self.fibres.vis[self.f_idx]
        w = (self.max_uA - self.thr) * torch.isfinite(vis[:, 0]).float()
        vis = torch.nan_to_num(vis)
        E = self.n_electrodes
        wsum = torch.zeros(E, device=vis.device).scatter_add_(0, self.e_idx, w)
        loc = torch.zeros(E, 2, device=vis.device)
        loc[:, 0].scatter_add_(0, self.e_idx, w * vis[:, 0])
        loc[:, 1].scatter_add_(0, self.e_idx, w * vis[:, 1])
        loc = loc / wsum[:, None]
        loc[wsum == 0] = float("nan")
        return loc

    def threshold_quantile(self, n_real_axons):
        """Per electrode: current needed to activate `n_real_axons` real axons."""
        k = max(1, int(round(n_real_axons / self.fibres.anatomy.axons_per_fibre)))
        out = torch.full((self.n_electrodes,), float("nan"), device=self.thr.device)
        for e in range(self.n_electrodes):
            t = self.thr[self.e_idx == e]
            if len(t) >= k:
                out[e] = torch.kthvalue(t, k).values
        return out


class RetinaCode:
    """
    Four rectified difference-of-Gaussians populations sampled on the grid.
    Images are (N, S, S) with S = 2 * grid; codes are normalised to [0, 1] by
    each population's 99th percentile on the fitting images.
    """

    SPEC = {"midget": (1.0, 3.0, 0.9), "parasol": (2.0, 6.0, 0.9)}

    def __init__(self, grid, device="cpu"):
        self.grid, self.size, self.device = grid, 2 * grid, device
        self.kernels = {k: self._dog(*v) for k, v in self.SPEC.items()}
        self.scale = None

    def _dog(self, sc, ss, w):
        r = int(np.ceil(3 * ss))
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        g = lambda s: np.exp(-(x ** 2 + y ** 2) / (2 * s ** 2)) / (2 * np.pi * s ** 2)
        return torch.tensor(g(sc) - w * g(ss), dtype=torch.float32, device=self.device)[None, None]

    def raw(self, images):
        x = images[:, None]
        outs = []
        for name in ("midget", "parasol"):
            k = self.kernels[name]
            resp = F.conv2d(F.pad(x, [k.shape[-1] // 2] * 4, mode="reflect"), k)[:, 0, ::2, ::2]
            outs += [resp.clamp(min=0), (-resp).clamp(min=0)]            # ON, OFF
        # order must match TYPES: ON_midget, OFF_midget, ON_parasol, OFF_parasol
        return torch.stack(outs, dim=-1).reshape(len(images), -1)

    def fit(self, images):
        r = self.raw(images).reshape(len(images), -1, len(TYPES))
        self.scale = torch.quantile(r.permute(0, 2, 1).reshape(-1, len(TYPES))[::7], 0.99, dim=0).clamp(min=1e-6)
        return self

    def __call__(self, images):
        r = self.raw(images).reshape(len(images), -1, len(TYPES)) / self.scale
        return r.clamp(0, 1).reshape(len(images), -1)

AXONS_ON, AXONS_CAP, EVOKE_BATCH = 100, 3000, 12


def naive_amplitudes(stim, imgs, a: Anatomy, axons_on=AXONS_ON, axons_cap=AXONS_CAP):
    """
    The strategy existing implants use: each electrode is given the visual
    location of the fibres it reaches most easily, and a current running from
    the one that activates ~100 axons to the one that activates ~3,000, in
    proportion to local image brightness there.
    """
    loc = stim.electrode_visual_location()
    a_on = stim.threshold_quantile(axons_on)
    a_cap = stim.threshold_quantile(axons_cap)
    a_cap = torch.where(torch.isnan(a_cap), torch.full_like(a_cap, stim.max_uA), a_cap)
    usable = torch.isfinite(loc[:, 0]) & torch.isfinite(a_on)

    size = imgs.shape[-1]
    blur = F.avg_pool2d(F.pad(imgs[:, None], [2] * 4, mode="reflect"), 5, 1)[:, 0]
    lo = blur.flatten(1).quantile(0.02, dim=1)[:, None, None]
    hi = blur.flatten(1).quantile(0.98, dim=1)[:, None, None]
    b = ((blur - lo) / (hi - lo + 1e-9)).clamp(0, 1)
    half = a.window_deg / 2
    ix = ((torch.nan_to_num(loc[:, 0]) + half) / a.window_deg * size).long().clamp(0, size - 1)
    iy = ((torch.nan_to_num(loc[:, 1]) + half) / a.window_deg * size).long().clamp(0, size - 1)
    local = b[:, iy, ix]                                                  # (N, E)
    amps = torch.nan_to_num(a_on)[None, :] + local * (a_cap - torch.nan_to_num(a_on))[None, :]
    return amps * usable[None, :].float()


def evoke(stim, amps, batch=EVOKE_BATCH):
    """amps (N, E) -> (group responses, phosphene maps) under the hard model."""
    codes, percepts = [], []
    for i in range(0, len(amps), batch):
        act = stim.activate(amps[i:i + batch])
        codes.append(stim.group_response(act))
        percepts.append(stim.phosphene_map(act))
    return torch.cat(codes), torch.cat(percepts)
