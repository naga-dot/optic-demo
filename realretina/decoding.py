"""
Ridge decoding that scales to fine grids.

The decoders that read a retina code back into an image were solved in FEATURE
space: form G = X^T X and eigendecompose it. At the 24x24 grid that is a
2,304 x 2,304 matrix -- fine. At 96x96 it would be 36,864^2 (~11 GB) and at
128x128 65,536^2 (~34 GB), so the grid could not grow.

With N training images and D features, the same ridge solution can be had from
whichever side is smaller:
  primal (D <= N)   W = (X^T X + a I)^-1 X^T Y
  dual   (D >  N)   W = X^T (X X^T + a I)^-1 Y
The dual form only ever builds an N x N matrix, so cost depends on how many
images we train on, not how fine the grid is. Both give the same answer; the
eigendecomposition is done once and reused for every alpha, so tuning the
regularisation strength on a validation split stays cheap.

Alphas are scaled by trace(G)/D as before, so the sweep means the same thing at
any feature count.
"""

import numpy as np
import torch

ALPHAS = np.logspace(-3, 3, 13)


def per_image_r(P, T):
    P = P - P.mean(1, keepdim=True)
    T = T - T.mean(1, keepdim=True)
    return (P * T).sum(1) / (torch.sqrt((P ** 2).sum(1) * (T ** 2).sum(1)) + 1e-12)


def fit_ridge(X, Y, Xv, Yv, alphas=ALPHAS, force=None):
    """
    X (N, D) codes, Y (N, P) images; Xv/Yv the validation split used to pick
    alpha. Returns (decode, info): decode maps codes -> images.
    """
    X, Y = X.double(), Y.double()
    Xv, Yv = Xv.double(), Yv.double()
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc, Xvc = X - xm, Y - ym, Xv - xm
    n, d = Xc.shape
    mode = force or ("primal" if d <= n else "dual")

    if mode == "primal":
        G = Xc.T @ Xc                                     # (D, D)
        ev, V = torch.linalg.eigh(G)
        VtB = V.T @ (Xc.T @ Yc)
        scale = torch.trace(G) / d
        P = Xvc @ V
        best = (-np.inf, None, None)
        for a in alphas:
            cf = VtB / (ev + a * scale)[:, None]
            r = per_image_r(P @ cf + ym, Yv).mean().item()
            if r > best[0]:
                best = (r, a, V @ cf)
    else:
        K = Xc @ Xc.T                                     # (N, N)
        ev, V = torch.linalg.eigh(K)
        VtY = V.T @ Yc
        scale = torch.trace(K) / d                        # same scaling as primal: trace(X^T X) / D
        Pv = (Xvc @ Xc.T) @ V
        best = (-np.inf, None, None)
        for a in alphas:
            duals = VtY / (ev + a * scale)[:, None]       # (N, P)
            r = per_image_r(Pv @ duals + ym, Yv).mean().item()
            if r > best[0]:
                best = (r, a, Xc.T @ (V @ duals))
    val_r, alpha, W = best
    info = {"mode": mode, "alpha": float(alpha), "val_r": float(val_r),
            "n_train": int(n), "n_features": int(d)}
    return (lambda c: ((c.double() - xm) @ W + ym).float()), info
