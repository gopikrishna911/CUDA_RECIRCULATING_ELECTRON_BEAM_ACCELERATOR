#!/usr/bin/env python3
"""poisson_gridcheck.py -- grid and path-node convergence of the rest-frame Poisson kick (xmode=2) on frozen
centre dumps. Uses xref.py (the independent reference that matches the tracker to 5e-8) with the grid sizes or
the node count changed, builds the Green's function in slabs and keeps one source field at a time, so the finer
grids fit in about 3 GB.
  base     fine 96x100x100, coarse 128x256x40, 192 nodes (the tracker's settings; reproduces xref.py)
  fineT2   fine transverse cells halved (96x200x200, 0.25 mm)
  fineL2   fine longitudinal cells halved (192x100x100)
  coarse2  coarse cells halved in every direction (256x512x80)
  nt384    384 nodes on each test path
Usage (from work/): python3 ../verification/harness/poisson_gridcheck.py ../verification/harness <prefix> <xninj>
                    <step> <variant> <out.npz>
Result on fgsld, every 950th record (3 Dec): on passes 1-2 the rms vertical kick changes by at most 0.10%
(fineT2), 0.14% (fineL2), 0.06% (nt384) and 0.05% (coarse2); on passes 3-10 by at most 0.8%."""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import scipy.fft as sfft
import xref as X

prefix, xninj, step, var, out = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
nt = 192
if var == "fineT2": X.FINE_N = (96, 200, 200)
if var == "fineL2": X.FINE_N = (192, 100, 100)
if var == "coarse2": X.COARSE_N = (256, 512, 80)
if var == "nt384": nt = 384


def igf_slab(n, h):
    cs = [(np.arange(-ni, ni + 1) - 0.5) * hi for ni, hi in zip(n, h)]
    G = np.empty((2 * n[0], 2 * n[1], 2 * n[2]))
    y = cs[1][None, :, None]; z = cs[2][None, None, :]
    prev = None; ch = 16
    for i0 in range(0, 2 * n[0] + 1, ch):
        i1 = min(i0 + ch, 2 * n[0] + 1)
        F = X._F(cs[0][i0:i1, None, None], y, z)
        F = np.diff(np.diff(F, axis=1), axis=2)
        if prev is not None:
            F = np.concatenate([prev, F], 0); off = i0 - 1
        else:
            off = i0
        D = np.diff(F, axis=0)
        G[off:off + len(D)] = D
        prev = F[-1:]
    return np.fft.ifftshift(G) * X.K4


def grid_init(self, Xp, qmac, half, n):
    self.n = tuple(n); self.half = np.asarray(half, float)
    self.h = 2 * self.half / (np.array(n) - 1); self.x0 = -self.half
    self.held = np.all(np.abs(Xp) < self.half - 1.01 * self.h, 1)
    uu = (Xp[self.held] - self.x0) / self.h
    i0 = np.floor(uu).astype(int); f = uu - i0
    rho = np.zeros(int(np.prod(self.n)))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                     * (f[:, 2] if dz else 1 - f[:, 2]))
                idx = np.ravel_multi_index((i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz), self.n)
                rho += np.bincount(idx, weights=qmac * w, minlength=rho.size)
    dens = rho.reshape(self.n) / np.prod(self.h)
    s = tuple(2 * k for k in self.n)
    phi = sfft.irfftn(sfft.rfftn(dens, s=s, workers=2) * sfft.rfftn(igf_slab(self.n, self.h), workers=2),
                      s=s, workers=2)[:n[0], :n[1], :n[2]]
    g = np.gradient(phi, *self.h)
    self.E = np.stack([-gi for gi in g], -1)


X.Grid.__init__ = grid_init
P, tref, qmac = X.load(prefix, xninj)
models = {j: X.source_model(P[j], qmac) for j in P}
T = {k: X.test_rows(P[k], tref, k, step) for k in P}
F = {k: np.zeros((len(T[k]["r0"]), 3)) for k in P}
for j in sorted(P):
    span = X.path_span(models[j], [P[k] for k in P if k != j]) * 1.05
    span = np.maximum(span, np.array([X.FINE_SIG * models[j]["slong"], X.FINE_TR, X.FINE_TR]) * 1.05)
    fn, fine, coarse = X.poisson_model(models[j], qmac, span)
    print(f"{var} pass {j}: fine h {fine.h[0]*1e3:.3f} x {fine.h[1]*1e3:.3f} x {fine.h[2]*1e3:.3f} mm, "
          f"coarse h {coarse.h[0]*1e3:.2f} x {coarse.h[1]*1e3:.2f} x {coarse.h[2]*1e3:.2f} mm", flush=True)
    for k in sorted(P):
        if k != j:
            F[k] += X.kick_field(T[k], models[j], fn, nt, chunk=200)
    del fn, fine, coarse
res = {}
for k in sorted(P):
    dz, dy = X.to_angles(T[k], F[k])
    res[f"p{k:02d}_dzp"] = dz; res[f"p{k:02d}_dyp"] = dy
    print(f"{var} pass {k}: rms dz' {1e3*np.sqrt(np.mean(dz**2)):.4f} mrad", flush=True)
np.savez(out, **res)
