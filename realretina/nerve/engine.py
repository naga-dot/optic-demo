"""
Stimulation engine: choose electrode currents that best produce a target.

Activation in realretina.nerve.stimulation is all-or-none, so it has no
gradient. The engine optimises a smooth stand-in instead: each (electrode,
fibre) pair fires with probability sigmoid((I - threshold) / (rel_width *
threshold)), and a fibre fires if any electrode fires it (probabilistic OR).
A relative width of ~10% is also a fair model of trial-to-trial threshold
variability. Final patterns are always scored with the hard, all-or-none model.

Targets
  percept   the phosphene map (share of fibres active per visual location)
            should correlate with the image's brightness map
  code      the activated share of every (location, cell type) group should
            match the retina's own code for the image

The engine is given the exact fibre map of the simulated nerve. A real device
would have to learn it from calibration (patient reports or recordings), so
engine results are an upper bound for a given electrode design.
"""

import torch


class StimulationEngine:
    def __init__(self, stim, rel_width=0.1):
        self.stim = stim
        self.rel_width = rel_width
        f = stim.fibres
        self.n_fibres = len(f.pos)
        stim.phosphene_map(torch.zeros(1, self.n_fibres, device=f.pos.device))     # build the location index

    def soft_activate(self, amps):
        s = self.stim
        p = torch.sigmoid((amps[:, s.e_idx] - s.thr) / (self.rel_width * s.thr))
        log_off = torch.zeros(amps.shape[0], self.n_fibres, device=amps.device)
        log_off = log_off.scatter_add(1, s.f_idx.expand(amps.shape[0], -1), torch.log1p(-p.clamp(max=1 - 1e-6)))
        return 1 - torch.exp(log_off)

    def soft_phosphene(self, active):
        s = self.stim
        B = active.shape[0]
        out = torch.zeros(B, s._cell_n.numel(), device=active.device)
        out = out.scatter_add(1, s._cell.expand(B, -1), active[:, s._keep])
        return out / s._cell_n

    def soft_code(self, active):
        g = self.stim.fibres.group
        keep = g >= 0
        B = active.shape[0]
        out = torch.zeros(B, self.stim.fibres.n_groups, device=active.device)
        out = out.scatter_add(1, g[keep].expand(B, -1), active[:, keep])
        return out / self.stim.fibres.group_counts

    @staticmethod
    def _neg_corr_each(x, t):
        """Per-image negative correlation, (B,). Ensembles need it per image."""
        x = x - x.mean(1, keepdim=True)
        t = t - t.mean(1, keepdim=True)
        return -((x * t).sum(1) / (x.norm(dim=1) * t.norm(dim=1) + 1e-9))

    @classmethod
    def _neg_corr(cls, x, t):
        return cls._neg_corr_each(x, t).mean()

    def loss_each(self, amps, target, objective):
        """Per-image loss under THIS belief, (B,). Shared by the ensemble engine."""
        act = self.soft_activate(amps)
        if objective == "percept":
            return self._neg_corr_each(self.soft_phosphene(act), target)
        if objective == "code":
            return ((self.soft_code(act) - target) ** 2).mean(1)
        raise ValueError(objective)

    def optimise(self, target, objective, init_amps, steps=300, lr=0.05, energy=0.0):
        """
        target: (B, grid*grid) brightness map for 'percept', (B, n_groups) code for 'code'.
        init_amps: (B, E) starting currents in uA (e.g. the naive strategy).
        Returns hard-scored-ready amplitudes (B, E), clamped to [0, max_uA].
        """
        lo = 0.5
        u = torch.log(init_amps.clamp(min=lo)).detach().requires_grad_(True)
        opt = torch.optim.Adam([u], lr=lr)
        log_max = torch.log(torch.tensor(self.stim.max_uA, device=u.device))
        for _ in range(steps):
            amps = torch.exp(torch.minimum(u, log_max))
            act = self.soft_activate(amps)
            if objective == "percept":
                loss = self._neg_corr(self.soft_phosphene(act), target)
            elif objective == "code":
                loss = ((self.soft_code(act) - target) ** 2).mean()
            else:
                raise ValueError(objective)
            if energy:
                loss = loss + energy * act.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            amps = torch.exp(torch.minimum(u, log_max))
            return torch.where(amps <= lo * 1.01, torch.zeros_like(amps), amps)
