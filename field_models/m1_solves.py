#!/usr/bin/env python3
"""m1_solves.py -- which CST solve of M1 the curved-frame model matches.

The tracker's M1 map (m1f_e5_5.mag) comes from M1_map_rho972_e5_5.txt, the 4 Oct solve on a 1 mm export.
A finer-mesh solve of the same magnet (M1_map_rho972_e5_5_fine.txt, 5 Oct, 2 mm export) also exists, and
the M1 model file dates from 37 minutes after it. This compares, on the nodes of the 2 mm grids, between
the cavity walls and within 20 mm of the orbit:
  a. 4 Oct solve, 1 mm export   against  4 Oct solve, 2 mm export   (same solve: should be ~0)
  b. 4 Oct solve                against  5 Oct fine solve           (what the CST mesh alone changes)
  c. model                      against  5 Oct fine solve
  d. model                      against  4 Oct solve                (grid_check gave 16e-4 B0 within 2 mm)
Values are rms and max |dB| / B0 in units of 1e-4, by distance from the orbit and by region.

Needs, in the run folder: m1f_e5_5.mag, m1g_e5_5x.mag, and the two 2 mm exports converted first with
cst_to_magmap.py to m1c2_e5_5.mag (4 Oct) and m1fine2_e5_5.mag (5 Oct). Imports grid_check.py.
Run (CPU only, a minute or two):  python3 m1_solves.py > m1_solves.txt
"""
import math
import numpy as np
import grid_check as GC

RMAP, BEND, WALL = 0.0972, 190.0, 0.1080
FILES = {"oct4_1mm": "m1f_e5_5.mag", "oct4_2mm": "m1c2_e5_5.mag", "fine_2mm": "m1fine2_e5_5.mag",
         "model": "m1g_e5_5x.mag"}
PAIRS = [("a", "oct4_1mm", "oct4_2mm"), ("b", "oct4_2mm", "fine_2mm"), ("c", "model", "fine_2mm"),
         ("d", "model", "oct4_2mm")]
BANDS = [(0.0, 2e-3), (2e-3, 10e-3), (10e-3, 20e-3)]
REG = ("drifts", "faces +-15 mm", "body")


def sample(m, P):
    """trilinear field of grid m at points P (3, N); exact on aligned nodes."""
    a, n, o, h = m
    idx, w = [], []
    for c in range(3):
        f = (P[c] - o[c]) / h[c]
        i = np.clip(np.floor(f + 1e-9).astype(np.int64), 0, n[c] - 2)
        idx.append(i); w.append(np.clip(f - i, 0.0, 1.0))
    out = np.zeros((3, P.shape[1]))
    for comp in range(3):
        A = np.asarray(a[comp])
        v = 0.0
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    wt = ((w[0] if di else 1 - w[0]) * (w[1] if dj else 1 - w[1]) * (w[2] if dk else 1 - w[2]))
                    v = v + wt * A[idx[0] + di, idx[1] + dj, idx[2] + dk]
        out[comp] = v
    return out


def main():
    th = math.radians(BEND); L = RMAP * th
    M = {k: GC.load(f) for k, f in FILES.items()}
    B0 = {k: abs(GC.b0_midarc(m, RMAP, th)) for k, m in M.items()}
    a2, n2, o2, h2 = M["oct4_2mm"]
    if M["fine_2mm"][1] != n2:
        print("the two 2 mm exports differ in shape", n2, M["fine_2mm"][1])
    x = o2[0] + h2[0] * np.arange(n2[0]); y = o2[1] + h2[1] * np.arange(n2[1]); z = o2[2] + h2[2] * np.arange(n2[2])
    X, Y = np.meshgrid(x, y, indexing="ij")
    d, s, _ = GC.geometry(X, Y, RMAP, th)
    win = (s >= -WALL) & (s <= L + WALL)
    face = (np.abs(s) <= GC.NEAR_FACE) | (np.abs(s - L) <= GC.NEAR_FACE)
    reg2 = np.where(face, 1, np.where((s < 0) | (s > L), 0, 2))
    R = np.sqrt(d[:, :, None] ** 2 + z[None, None, :] ** 2)
    sel = win[:, :, None] & (R <= 20e-3)
    ii, jj, kk = np.nonzero(sel)
    P = np.vstack([x[ii], y[jj], z[kk]]); r = R[ii, jj, kk]; reg = reg2[ii, jj]
    F = {k: sample(m, P) for k, m in M.items()}
    print(f"M1 (rmap {RMAP*1e3:.1f} mm, {BEND:.0f} deg): {P.shape[1]} nodes of the 2 mm grid "
          f"({n2[0]}x{n2[1]}x{n2[2]}) between the walls and within 20 mm of the orbit")
    print("  mid-arc B0 [G]:  " + "   ".join(f"{k} {v*1e4:.2f}" for k, v in B0.items()))
    print("  |dB| / B0 (B0 of the second grid), units 1e-4")
    print("                                   0-2 mm rms   max    2-10 mm rms   max   10-20 mm rms   max"
          "  |  drifts rms   faces rms  (max)   body rms")
    names = {"oct4_1mm": "4 Oct 1 mm", "oct4_2mm": "4 Oct 2 mm", "fine_2mm": "5 Oct fine", "model": "model"}
    for tag, p, q in PAIRS:
        b0 = B0[q]
        dB = np.sqrt(((F[p] - F[q]) ** 2).sum(axis=0)) / b0 * 1e4
        cells = []
        for lo, hi in BANDS:
            v = dB[(r > lo) & (r <= hi)] if lo > 0 else dB[r <= hi]
            cells.append(f"{math.sqrt((v**2).mean()):9.2f} {v.max():7.1f}")
        rc = []
        for g in range(3):
            v = dB[reg == g]
            rc.append(math.sqrt((v ** 2).mean()))
        vf = dB[reg == 1]
        print(f"  {tag}. {names[p]:10s} - {names[q]:10s}   " + "   ".join(cells)
              + f"  |  {rc[0]:9.2f}  {rc[1]:9.2f} ({vf.max():6.0f})  {rc[2]:8.2f}")


if __name__ == "__main__":
    main()
