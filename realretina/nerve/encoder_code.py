"""
Whole-field retina code from our trained primate encoder.

The stimulation engine needs a target: the activity each (visual location,
cell type) group of fibres would carry for an image. RetinaCode in
realretina.nerve.stimulation is a hand-made difference-of-Gaussians stand-in.
This module replaces it with the CNN encoder trained on real marmoset
recordings (scripts/train_sridhar_encoder.py, 83.5% of the noise ceiling).

HOW
1. Cell types. The encoder predicts 370 recorded cells. Each is probed in
   silico with flashed disks centred on its readout position:
     polarity   bright vs dark disk -> ON or OFF
     size       disk radius giving the strongest response (centre size)
   Within each polarity, sizes split into small ("midget-like") and large
   ("parasol-like") by 2-means on log radius. Polarity is checked against the
   recorded white-noise STAs (scripts/encoder_code_study.py).
2. Whole field. The core is convolutional, so it runs on an image of any size.
   Each type's readout (mean feature weights and bias over its cells) is
   applied at every pixel, giving a firing-rate map per type.
3. Static images are shown as a flash: 30 gray frames, then the image for 15
   frames; the response is averaged over frames 3-14 after onset
   (35-165 ms, covering the 80-140 ms response peak).
4. Scale. Encoder pixels are 30 um of retina. The 30-degree window at a human
   ~290 um/degree is 288 x 288 pixels, pooled into the 24x24 grid (12 px =
   360 um per grid cell). Assumption: human and marmoset ganglion cells
   compute similarly per micron of retina.
5. Each type's map has its spontaneous level (1st percentile on fitting
   images) subtracted and is divided by its 99th percentile, then clamped to
   [0, 1] (a share of fibres active), as in RetinaCode.
"""

import numpy as np
import torch
import torch.nn.functional as F

from realretina.neural.movie_encoder import MovieEncoder, MultiSessionEncoder
from realretina.nerve.stimulation import TYPES

WARM, SHOW, AVG_FROM = 30, 15, 3
FIELD_PX = 288


def load_encoder(path, device):
    """Single-session or multi-session checkpoint -> model, checkpoint dict."""
    ck = torch.load(path, map_location=device)
    if "cells_per_session" in ck:
        model = MultiSessionEncoder(ck["cells_per_session"], **ck.get("core_kw", {})).to(device)
    else:
        model = MovieEncoder(ck["state"]["readout.bias"].numel(), linear=(ck.get("kind") == "ln")).to(device)
    model.load_state_dict(ck["state"])
    return model.eval(), ck


def readout_pixels(model, hw=(80, 90)):
    mu = model.readout.mu.detach().clamp(-1, 1)
    x = ((mu[:, 0] + 1) * hw[1] - 1) / 2
    y = ((mu[:, 1] + 1) * hw[0] - 1) / 2
    return x, y


@torch.no_grad()
def flash_movies(frames, warm=WARM, show=SHOW):
    """frames (N, H, W) z-scored -> (N, warm + show, H, W) gray then flash."""
    N, H, W = frames.shape
    movie = torch.zeros(N, warm + show, H, W, device=frames.device)
    movie[:, warm:] = frames[:, None]
    return movie


@torch.no_grad()
def classify_cells(model, radii_px=(1, 2, 3, 4, 6, 8, 11, 15), contrast=1.5, batch=32):
    dev = model.readout.mu.device
    H, W = 80, 90
    cx, cy = readout_pixels(model)
    n = len(cx)
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    resp = torch.zeros(n, len(radii_px), 2, device=dev)                   # cell, radius, (bright, dark)
    for c0 in range(0, n, batch):
        cells = torch.arange(c0, min(c0 + batch, n), device=dev)
        d2 = (xx[None] - cx[cells, None, None]) ** 2 + (yy[None] - cy[cells, None, None]) ** 2
        for ri, r in enumerate(radii_px):
            disk = (d2 <= r * r).float() * contrast
            for si, sign in enumerate((1.0, -1.0)):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    out = model(flash_movies(sign * disk)).float()             # (B, SHOW, n)
                resp[cells, ri, si] = out[:, AVG_FROM:, :].mean(1)[torch.arange(len(cells)), cells]
    base = model(flash_movies(torch.zeros(1, H, W, device=dev))).float()[0, AVG_FROM:].mean(0)
    drive = resp - base[:, None, None]
    on = drive[:, :, 0].max(1).values > drive[:, :, 1].max(1).values
    best = torch.where(on[:, None], drive[:, :, 0], drive[:, :, 1]).argmax(1)
    radius = torch.tensor(radii_px, device=dev, dtype=torch.float32)[best]
    large = torch.zeros(n, dtype=torch.bool, device=dev)
    for pol in (True, False):
        sel = on == pol
        if sel.sum() < 4:
            continue
        lr = torch.log(radius[sel])
        c = torch.stack([lr.min(), lr.max()])
        for _ in range(50):
            assign = (lr[:, None] - c[None]).abs().argmin(1)
            c = torch.stack([lr[assign == k].mean() if (assign == k).any() else c[k] for k in (0, 1)])
        large[sel] = assign == 1 if c[1] > c[0] else assign == 0
    types = torch.where(on, torch.where(large, 2, 0), torch.where(large, 3, 1))   # TYPES order
    peak_drive = torch.where(on, drive[:, :, 0].max(1).values, drive[:, :, 1].max(1).values)
    return {"type": types.cpu().numpy(), "on": on.cpu().numpy(), "radius_px": radius.cpu().numpy(),
            "peak_drive": peak_drive.cpu().numpy(), "baseline": base.cpu().numpy()}


class EncoderRetinaCode:
    """Drop-in replacement for stimulation.RetinaCode: images (N, S, S) -> codes (N, grid*grid*4)."""

    def __init__(self, checkpoint, cell_types, grid, device, reliable=None, batch=6, templates=None,
                 members=None):
        """
        members: path to outputs/type_members.npz (scripts/build_type_members.py):
        the recorded cells that make up each type. Each type's map is then the
        AVERAGE OF ITS CELLS' OWN RESPONSES -- every member cell's full readout
        (its own gain and offset) applied at every location, each cell scaled
        between its own 1st and 99th percentile on the fitting images, then
        averaged. This is the default for new work (audit 2026-09-23).

        templates: path to outputs/encoder_type_templates.npz (the older route,
        kept so earlier results reproduce). A template is one unit-norm readout
        per type; dividing each cell's readout by its gain gives templates 2-4x
        the gain of real cells, so their channels are near-silent with oversized
        peaks (docs/phase0_audit.md 4.A).

        With neither, the in-silico types are averaged as templates, which gets
        ON/OFF right but midget vs parasol wrong.
        """
        self.model, ck = load_encoder(checkpoint, device)
        self.grid, self.device, self.batch = grid, torch.device(device), batch
        self.members = None
        if members is not None:
            m = np.load(members, allow_pickle=True)
            assert [str(x) for x in m["types"]] == list(TYPES), "type order must match TYPES"
            sess, idx, typ = [str(s) for s in m["session"]], m["index"].astype(int), m["type"].astype(int)
            W = torch.stack([self.model.readouts[s].features.detach()[i] for s, i in zip(sess, idx)])
            B = torch.stack([self.model.readouts[s].bias.detach()[i] for s, i in zip(sess, idx)])
            self.w = W.to(device)[:, :, None, None]                            # (cells, C, 1, 1)
            self.b = B.to(device)
            self.cell_type = torch.as_tensor(typ, device=device)
            self.members = {"session": sess, "index": idx.tolist(), "type": typ.tolist()}
            self.counts = [int((typ == t).sum()) for t in range(len(TYPES))]
            self.img_mean = self.img_std = self.scale = None
            return
        if templates is not None:
            t = np.load(templates, allow_pickle=True)
            assert [str(x) for x in t["types"]] == list(TYPES), "template order must match TYPES"
            self.w = torch.as_tensor(t["w"], device=device)[:, :, None, None]
            self.b = torch.as_tensor(t["b"], device=device)
            self.counts = [int(c) for c in t["counts"]]
            self.img_mean = self.img_std = self.scale = None
            return
        types = np.asarray(cell_types)
        keep = np.ones(len(types), bool) if reliable is None else np.asarray(reliable)
        feats = self.model.readout.features.detach()
        bias = self.model.readout.bias.detach()
        w, b = [], []
        for t in range(len(TYPES)):
            sel = torch.as_tensor((types == t) & keep, device=device)
            if not sel.any():
                raise ValueError(f"no cells of type {TYPES[t]}")
            w.append(feats[sel].mean(0))
            b.append(bias[sel].mean())
        self.w = torch.stack(w)[:, :, None, None]                          # (4, C, 1, 1)
        self.b = torch.stack(b)
        self.counts = [int(((types == t) & keep).sum()) for t in range(len(TYPES))]
        self.img_mean = self.img_std = self.scale = None

    @torch.no_grad()
    def raw(self, images):
        out = []
        for i in range(0, len(images), self.batch):
            x = images[i:i + self.batch]
            x = F.interpolate(x[:, None], size=(FIELD_PX, FIELD_PX), mode="bilinear", align_corners=False)[:, 0]
            x = (x - self.img_mean) / self.img_std
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                f = self.model.core(flash_movies(x)[:, None])                   # (B, C, SHOW, H, W)
                f = f[:, :, AVG_FROM:].float().mean(2)
            rates = F.softplus(F.conv2d(f, self.w, self.b))                     # (B, 4 or cells, H, W)
            pooled = F.avg_pool2d(rates, FIELD_PX // self.grid)                 # (B, 4 or cells, grid, grid)
            out.append(pooled.permute(0, 2, 3, 1).reshape(len(x), -1, pooled.shape[1]))
        return torch.cat(out)

    def _by_type(self, r):
        """Per-cell scaled responses (N, loc, cells) -> mean over each type's cells (N, loc, 4)."""
        out = torch.zeros(*r.shape[:2], len(TYPES), device=r.device)
        out.index_add_(2, self.cell_type, r)
        return out / torch.as_tensor(self.counts, device=r.device, dtype=r.dtype).clamp(min=1)

    def fit(self, images):
        self.img_mean, self.img_std = images.mean(), images.std()
        r = self.raw(images)
        k = r.shape[-1]
        self.scale = torch.quantile(r.reshape(-1, k)[::7], 0.99, dim=0).clamp(min=1e-6)
        self.offset = torch.quantile(r.reshape(-1, k)[::7], 0.01, dim=0)
        return self

    def __call__(self, images):
        r = (self.raw(images) - self.offset) / (self.scale - self.offset)
        if self.members is not None:                   # scale each CELL, then average within its type
            r = self._by_type(r.clamp(0, 1))
        return r.clamp(0, 1).reshape(len(images), -1)
