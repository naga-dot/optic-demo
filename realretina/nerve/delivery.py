"""
Running the stimulation engine over a set of images, with checkpoints inside
the run.

A row of the electrode sweep optimises currents for 280 images one small batch
at a time; at 4,096 electrodes that is ~4 hours. Rows used to save only when
finished, so stopping a run threw away everything it had done. `deliver` now
writes the images it has already delivered to a checkpoint file every
`save_every` seconds and picks up from there when called again.

The checkpoint records the settings it was produced with (grid, electrodes,
goal, steps, batch, image count). Anything that does not match is ignored and
the row restarts, so a checkpoint can never silently mix settings.
"""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from realretina.nerve.ensemble import EnsembleEngine
from realretina.nerve.stimulation import evoke, naive_amplitudes


def batch_for(grid, pairs=None, pair_budget=41e6, base=20):
    """Images per engine batch: shrinks with the grid, and with pair count if given."""
    b = max(2, int(round(base * (24 / grid) ** 2)))
    if pairs:
        b = max(1, min(b, int(pair_budget // pairs)))
    return b


def _meta(**kw):
    return {k: (str(v) if isinstance(v, str) else float(v)) for k, v in kw.items()}


def deliver(stim, belief, goal, codes, imgs, a, steps, batch, checkpoint=None,
            save_every=300, verbose=False, rel_width=0.1, risk="mean",
            cvar_frac=0.5, **meta):
    """
    Currents chosen on `belief` (or naive), evoked on the true nerve.
    Returns (evoked codes, percept maps) for every image.

    `belief` may be a LIST of beliefs, in which case currents are chosen to
    work across all of them (realretina.nerve.ensemble). A single belief with
    rel_width=0.1 and risk="mean" reproduces the original engine exactly.

    checkpoint: path to a .npz that stores partial results. Written every
    `save_every` seconds and removed by the caller once the row is complete.
    """
    members = list(belief) if isinstance(belief, (list, tuple)) else [belief]
    eng = EnsembleEngine(members, rel_width=rel_width) if goal != "naive" else None
    src = members[0] if members[0] is not None else stim      # aim naive currents with the
                                                              # first belief, as a device would
    target_map = F.avg_pool2d(imgs[:, None], 2)[:, 0].flatten(1) if goal == "percept" else None
    sig = _meta(goal=goal, steps=steps, batch=batch, n_images=len(imgs),
                n_beliefs=len(members), rel_width=rel_width, risk=risk,
                cvar_frac=cvar_frac, **meta)

    start, ev, pm = 0, [], []
    path = Path(checkpoint) if checkpoint else None
    if path and path.exists():
        with np.load(path, allow_pickle=True) as z:          # close the file: Windows blocks
            meta = dict(z["meta"].item())                    # overwriting a handle still open
            if meta == sig:
                start = int(z["n_done"])
                ev_np, pm_np = np.array(z["ev"]), np.array(z["pm"])
            else:
                ev_np = pm_np = None
        if ev_np is not None:
            ev = [torch.as_tensor(ev_np, device=imgs.device)] if ev_np.size else []
            pm = [torch.as_tensor(pm_np, device=imgs.device)]
            if verbose and start:
                print(f"    resuming row from image {start}/{len(imgs)}", flush=True)
        elif verbose:
            print("    checkpoint settings differ; starting the row over", flush=True)

    def save(n_done):
        if not path:
            return
        np.savez(path, meta=np.array(sig, dtype=object), n_done=n_done,
                 ev=torch.cat(ev).cpu().numpy().astype(np.float32) if ev else np.empty(0, np.float32),
                 pm=torch.cat(pm).cpu().numpy().astype(np.float32))

    last = time.time()
    for i in range(start, len(imgs), batch):
        chunk = imgs[i:i + batch]
        init = naive_amplitudes(src, chunk, a)
        if goal == "naive":
            amps = init
        else:
            tgt = codes[i:i + batch] if goal == "code" else target_map[i:i + batch]
            amps = eng.optimise(tgt, goal, init, steps=steps, risk=risk, cvar_frac=cvar_frac)
        e, p = evoke(stim, amps)
        ev.append(e)
        pm.append(p)
        if time.time() - last > save_every:
            save(min(i + batch, len(imgs)))
            last = time.time()
            if verbose:
                print(f"    checkpoint: {min(i + batch, len(imgs))}/{len(imgs)} images", flush=True)
    save(len(imgs))
    return torch.cat(ev), torch.cat(pm)
