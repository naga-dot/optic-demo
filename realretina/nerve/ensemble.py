"""
Uncertainty-aware stimulation: optimise currents that work across every nerve
the calibration data cannot rule out.

WHY THIS EXISTS
The electrode sweep (2026-09-19) found that with realistic calibration, adding
electrodes buys almost nothing: 24x24 went 47.5% -> 47.9% for 16x the
electrodes, and brightness r actually FELL (0.58 -> 0.43). The binding
constraint is not hardware, it is not knowing which fibres each electrode
reaches. Extra electrodes just add confidently mis-aimed current.

"Confidently" is the word to attack. The engine is handed one belief about the
nerve and optimises as if it were true, driving each electrode to sit exactly
on the threshold edge of fibres that, in the real nerve, are somewhere else.
Being precise about a guess is worse than useless: the sharper the optimum, the
further it lands from the truth when the guess is wrong.

WHAT THIS DOES INSTEAD
Patient reports fix what is KNOWN (where each electrode's phosphene appears,
and at what current). They do not fix the anatomy behind those reports. So draw
several nerves that are all consistent with the same reports
(`phosphene_belief(..., anatomy_seed=k)` for k = 0..M-1) and choose one set of
currents that scores well across all of them. Current that helps in one draw
but hurts in another gets discounted; current that helps whatever the truth
turns out to be survives.

Two ways to combine the draws:
  mean    average loss over the ensemble -- optimise the expected outcome
  cvar    average over the WORST `cvar_frac` of draws per image -- optimise the
          bad case, for a device that must not fail badly on any plausible nerve

Currents are still scored on the true nerve with the hard, all-or-none model,
exactly as every other result is. The ensemble only changes how currents are
CHOSEN, never how they are graded.

COST: one optimisation step costs M forward/backward passes instead of one.
Gradients are accumulated one member at a time, so peak memory stays near a
single belief's -- the ensemble costs time, not memory.
"""

import torch

from realretina.nerve.engine import StimulationEngine

# Default activity penalty for any study framed as a real device (decision D4, 2026-09-26):
# cuts the share of fibres fired from ~52% to ~31% for ~3 points of recognition
# (scripts/energy_penalty_study.py). optimise() keeps energy=0 as its own default so
# earlier results reproduce exactly; pass energy=DEVICE_ENERGY explicitly.
DEVICE_ENERGY = 0.3


class EnsembleEngine:
    """Same interface as StimulationEngine.optimise, over several beliefs."""

    def __init__(self, beliefs, rel_width=0.1):
        if not isinstance(beliefs, (list, tuple)):
            beliefs = [beliefs]
        self.engines = [StimulationEngine(b, rel_width=rel_width) for b in beliefs]
        self.max_uA = self.engines[0].stim.max_uA

    def __len__(self):
        return len(self.engines)

    def _weights(self, u, log_max, target, objective, risk, cvar_frac, B):
        """(M, B) weights on each member's per-image loss, summing to 1 per image."""
        M = len(self.engines)
        if risk == "mean":
            return torch.full((M, B), 1.0 / M, device=u.device)
        if risk != "cvar":
            raise ValueError(risk)
        with torch.no_grad():                       # a cheap extra pass to find the bad draws
            amps = torch.exp(torch.minimum(u, log_max))
            losses = torch.stack([e.loss_each(amps, target, objective) for e in self.engines])
        k = max(1, int(round(cvar_frac * M)))
        w = torch.zeros(M, B, device=u.device)
        return w.scatter_(0, losses.topk(k, dim=0).indices, 1.0 / k)

    def optimise(self, target, objective, init_amps, steps=300, lr=0.05, energy=0.0,
                 risk="mean", cvar_frac=0.5):
        """
        target: (B, grid*grid) brightness map for 'percept', (B, n_groups) for 'code'.
        init_amps: (B, E) starting currents in uA.
        Returns amplitudes (B, E) clamped to [0, max_uA], ready for hard scoring.
        """
        lo = 0.5
        B = init_amps.shape[0]
        u = torch.log(init_amps.clamp(min=lo)).detach().requires_grad_(True)
        opt = torch.optim.Adam([u], lr=lr)
        log_max = torch.log(torch.tensor(self.max_uA, device=u.device))
        for _ in range(steps):
            w = self._weights(u, log_max, target, objective, risk, cvar_frac, B)
            opt.zero_grad(set_to_none=True)
            for m, eng in enumerate(self.engines):
                # one member at a time: its graph is freed by backward before the next
                amps = torch.exp(torch.minimum(u, log_max))
                loss = eng.loss_each(amps, target, objective)
                if energy:
                    loss = loss + energy * eng.soft_activate(amps).mean(1)
                (loss * w[m] / B).sum().backward()      # /B keeps the gradient scale of a
            opt.step()                                  # single-belief engine, so lr carries over
        with torch.no_grad():
            amps = torch.exp(torch.minimum(u, log_max))
            return torch.where(amps <= lo * 1.01, torch.zeros_like(amps), amps)


def belief_ensemble(stim, electrodes_um, n, report_err_deg=1.0, seed=1):
    """
    `n` nerves consistent with ONE patient's reports: the report error is drawn
    once (seed), the anatomy behind it n times. n=1 reproduces the single
    belief used by every earlier study.
    """
    from realretina.nerve.calibration import phosphene_belief
    return [phosphene_belief(stim, electrodes_um, report_err_deg=report_err_deg,
                             seed=seed, anatomy_seed=seed + k) for k in range(n)]
