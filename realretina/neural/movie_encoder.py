"""
Movie encoder for primate retina: convolutional core + Gaussian readout.

The same design family as openretina's published models (Hoefling et al. 2024;
Sridhar et al. 2025), written here so that we control training, data splits
and evaluation:

  core     stacked space-time separable 3-D convolutions: a spatial kernel
           (1, k, k) followed by a temporal kernel (t, 1, 1), batch norm, ELU.
           Temporal convolutions are 'valid', so the output at frame t only
           sees frames up to t (causal) and the first sum(t - 1) frames are
           used as warm-up.
  readout  one point per cell: a learned receptive-field position (mu) read
           from the core's feature maps by bilinear sampling, a learned
           weighting of the feature channels, a bias, and softplus to give a
           firing rate. During training the position is jittered by a learned
           Gaussian (sigma), as in openretina's Gaussian readout.

With linear=True there is a single layer and no ELU: a linear-nonlinear (LN)
baseline trained with exactly the same pipeline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Core(nn.Module):
    def __init__(self, channels=(16, 32), spatial=(11, 5), temporal=(21, 11), linear=False, dilation=None):
        """dilation (per layer) spreads a spatial kernel over more pixels at no extra cost:
        used by the 15 um retrain so later layers keep their extent in microns."""
        super().__init__()
        layers, cin = [], 1
        dilation = dilation or (1,) * len(channels)
        for cout, s, t, d in zip(channels, spatial, temporal, dilation):
            layers += [nn.Conv3d(cin, cout, (1, s, s), padding=(0, d * (s // 2), d * (s // 2)),
                                 dilation=(1, d, d), bias=False),
                       nn.Conv3d(cout, cout, (t, 1, 1), bias=False),
                       nn.BatchNorm3d(cout)]
            if not linear:
                layers.append(nn.ELU())
            cin = cout
        self.net = nn.Sequential(*layers)
        self.warmup = sum(t - 1 for t in temporal)
        self.out_channels = cin

    def forward(self, x):                        # (B, 1, T, H, W) -> (B, C, T - warmup, H, W)
        return self.net(x)


class GaussianReadout(nn.Module):
    def __init__(self, n_cells, channels, init_mu=None):
        super().__init__()
        mu = torch.empty(n_cells, 2).uniform_(-0.5, 0.5) if init_mu is None else torch.as_tensor(init_mu).float()
        self.mu = nn.Parameter(mu)                                  # (x, y) in [-1, 1]
        self.log_sigma = nn.Parameter(torch.full((n_cells, 1), -2.0))
        self.features = nn.Parameter(torch.randn(n_cells, channels) * 0.01)
        self.bias = nn.Parameter(torch.zeros(n_cells))

    def forward(self, f):                         # (B, C, T, H, W) -> (B, T, n_cells)
        B, C, T, H, W = f.shape
        mu = self.mu.clamp(-1, 1)
        if self.training:
            mu = mu + torch.randn_like(mu) * self.log_sigma.exp()
        grid = mu[None, None].expand(B * T, 1, -1, 2)
        x = f.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        s = F.grid_sample(x, grid, align_corners=False)[:, :, 0, :]              # (B*T, C, n)
        r = torch.einsum("bcn,nc->bn", s, self.features) + self.bias
        return F.softplus(r).reshape(B, T, -1)


class MovieEncoder(nn.Module):
    def __init__(self, n_cells, linear=False, init_mu=None, **core_kw):
        super().__init__()
        if linear:
            core_kw = {"channels": (8,), "spatial": (15,), "temporal": (30,), **core_kw}
        self.core = Core(linear=linear, **core_kw)
        self.readout = GaussianReadout(n_cells, self.core.out_channels, init_mu)
        self.warmup = self.core.warmup

    def forward(self, movie):                     # (B, T, H, W) -> (B, T - warmup, n_cells)
        return self.readout(self.core(movie[:, None]))

    def regulariser(self):
        smooth = sum((m.weight[:, :, 0, 1:] - m.weight[:, :, 0, :-1]).pow(2).sum()
                     + (m.weight[:, :, 0, :, 1:] - m.weight[:, :, 0, :, :-1]).pow(2).sum()
                     for m in self.core.net if isinstance(m, nn.Conv3d) and m.kernel_size[0] == 1)
        return smooth, self.readout.features.abs().sum()


class MultiSessionEncoder(nn.Module):
    """
    One shared core, one Gaussian readout per recording session.

    Cells from different retinas cannot be mixed in a single readout (they see
    different pieces of retina), but they can share the core. That gives more
    training data for the shared part and, crucially, puts every session's
    cells in the SAME feature space, so cell-type templates built from one
    session's labels apply to another's.
    """

    def __init__(self, cells_per_session: dict, linear=False, **core_kw):
        super().__init__()
        if linear:
            core_kw = {"channels": (8,), "spatial": (15,), "temporal": (30,), **core_kw}
        self.core = Core(linear=linear, **core_kw)
        self.readouts = nn.ModuleDict({k: GaussianReadout(n, self.core.out_channels)
                                       for k, n in cells_per_session.items()})
        self.warmup = self.core.warmup

    def forward(self, movie, session):
        return self.readouts[session](self.core(movie[:, None]))

    def regulariser(self):
        smooth = sum((m.weight[:, :, 0, 1:] - m.weight[:, :, 0, :-1]).pow(2).sum()
                     + (m.weight[:, :, 0, :, 1:] - m.weight[:, :, 0, :, :-1]).pow(2).sum()
                     for m in self.core.net if isinstance(m, nn.Conv3d) and m.kernel_size[0] == 1)
        l1 = sum(r.features.abs().sum() for r in self.readouts.values())
        return smooth, l1


class SessionView(nn.Module):
    """One session of a MultiSessionEncoder, with the same interface as MovieEncoder."""

    def __init__(self, multi, session):
        super().__init__()
        self.core = multi.core
        self.readout = multi.readouts[session]
        self.warmup = multi.warmup

    def forward(self, movie):
        return self.readout(self.core(movie[:, None]))
