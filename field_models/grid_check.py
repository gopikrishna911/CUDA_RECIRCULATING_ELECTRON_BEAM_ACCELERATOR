#!/usr/bin/env python3
"""grid_check.py -- the curved-frame model grids against the CST maps, before production moves to the models.

For each family (M1, M2, M3-M9) it reads, in the map's own geometry (origin on the design orbit at the
entrance face, x along the incoming beam, y toward the bend centre at (0, rmap)):
  raw    the CST export as converted (m1f_e5_5.mag, m2fine_e8_5.mag, m3fine_e9_0.mag)
  corr   the curl-corrected map the CST-map runs used (...c.mag)
  model  the new model grid (m1g_e5_5x.mag, m2g_e8_5x.mag, m3g_e9_0x.mag)
  old    the model grid of 5-6 Oct, made before the evaluator fix (m1g_e5_5.mag, ...), if present

and prints
  1. Wall check. In the band 22.5-24.5 mm from the orbit: the nodes above 600 G and the largest |B|,
     split into the sleeve drifts (more than 15 mm before or after a pole face) and the rest (near the
     faces and the arc). The body field is 420-470 G, so a sleeve-drift node above 600 G is spurious.
  2. Model against map inside 20 mm: rms and max |B_model - B_map| / B0 by distance from the orbit
     (0-2, 2-10, 10-20 mm), against corr and against raw, B0 = each grid's own mid-arc Bz.
  3. New model grid against the 5-6 Oct one: largest change and the number of nodes that moved by
     more than 0.01 G (the evaluator fix should touch only nodes near the orbit on the midplane).

Run in the run folder (CPU only, a few minutes, reads about 2 GB):
  python3 grid_check.py > grid_check.txt

Sections 2 and 3 count only the nodes between the two cavity walls (WALL_MM before the entrance face and
after the exit face), the part of the grid the tracker uses. Beyond the model's interval the evaluator
extrapolates, so nodes outside the walls are reported separately in section 3 only.
"""
import os, struct, math
import numpy as np

FAMS = [  # label, rmap [m], bend [deg], wall-to-face [m] (largest in the family), raw, corrected, model (new), model (old)
    ("M1", 0.0972, 190.0, 0.1080, "m1f_e5_5.mag", "m1f_e5_5c.mag", "m1g_e5_5x.mag", "m1g_e5_5.mag"),
    ("M2", 0.1677, 198.0, 0.0675, "m2fine_e8_5.mag", "m2fine_e8_5c.mag", "m2g_e8_5x.mag", "m2g_e8_5.mag"),
    ("M3-M9", 0.1705, 198.0, 0.0905, "m3fine_e9_0.mag", "m3fine_e9_0c.mag", "m3g_e9_0x.mag", "m3g_e9_0.mag"),
]
R_PIPE = 24.5e-3
BANDS = [(0.0, 2e-3), (2e-3, 10e-3), (10e-3, 20e-3)]
WALL = (22.5e-3, 24.5e-3)
NEAR_FACE = 15e-3
SPURIOUS = 600e-4  # T
CHUNK = 16


def load(fn):
    with open(fn, "rb") as f:
        h = f.read(68)
    nx, ny, nz = struct.unpack("<iii", h[8:20])
    x0, y0, z0, dx, dy, dz = struct.unpack("<6d", h[20:68])
    a = np.memmap(fn, dtype="<f8", mode="r", offset=68, shape=(3, nx, ny, nz))
    return a, (nx, ny, nz), (x0, y0, z0), (dx, dy, dz)


def geometry(X, Y, rmap, th):
    """in-plane distance d from the design orbit and arc length s (0 at the entrance face)."""
    # entrance straight: (t, 0), t <= 0
    d_in = np.where(X <= 0.0, np.abs(Y), np.hypot(X, Y)); s_in = np.minimum(X, 0.0)
    # arc: centre (0, rmap), point at angle a = (rmap sin a, rmap (1 - cos a)), a in [0, th]
    px, py = X, Y - rmap
    a = np.mod(np.arctan2(px, -py), 2.0 * math.pi)
    on = a <= th
    d_arc = np.where(on, np.abs(np.hypot(px, py) - rmap), np.inf); s_arc = rmap * a
    # exit straight: E + t (cos th, sin th), t >= 0
    ex, ey = rmap * math.sin(th), rmap * (1.0 - math.cos(th)); ux, uy = math.cos(th), math.sin(th)
    t = (X - ex) * ux + (Y - ey) * uy
    d_out = np.where(t >= 0.0, np.abs((X - ex) * uy - (Y - ey) * ux), np.hypot(X - ex, Y - ey))
    s_out = rmap * th + np.maximum(t, 0.0)
    D = np.stack([d_in, d_arc, d_out]); S = np.stack([s_in, s_arc, s_out])
    k = np.argmin(D, axis=0)
    d = np.take_along_axis(D, k[None], 0)[0]; s = np.take_along_axis(S, k[None], 0)[0]
    L = rmap * th
    sleeve = (s < -NEAR_FACE) | (s > L + NEAR_FACE)   # straights, more than 15 mm from a face
    return d, s, sleeve


def b0_midarc(m, rmap, th):
    a, n, o, h = m
    x, y = rmap * math.sin(th / 2), rmap * (1.0 - math.cos(th / 2))
    k = int(round((0.0 - o[2]) / h[2]))
    fx, fy = (x - o[0]) / h[0], (y - o[1]) / h[1]; i, j = int(fx), int(fy); wx, wy = fx - i, fy - j
    B = a[2]
    return ((1 - wx) * (1 - wy) * B[i, j, k] + wx * (1 - wy) * B[i + 1, j, k]
            + (1 - wx) * wy * B[i, j + 1, k] + wx * wy * B[i + 1, j + 1, k])


def check(label, rmap, bend, wall_d, fraw, fcor, fmod, fold):
    th = math.radians(bend)
    maps = {"raw": load(fraw), "corr": load(fcor), "model": load(fmod)}
    have_old = os.path.exists(fold)
    if have_old:
        maps["old"] = load(fold)
    shapes = {k: v[1] for k, v in maps.items()}
    if len(set(shapes.values())) != 1:
        print(f"{label}: grids differ in shape {shapes} -- stop"); return
    a0, (nx, ny, nz), o, h = maps["model"]
    x = o[0] + h[0] * np.arange(nx); y = o[1] + h[1] * np.arange(ny); z = o[2] + h[2] * np.arange(nz)
    B0 = {k: b0_midarc(v, rmap, th) for k, v in maps.items()}
    wall = {k: [0, 0.0, 0, 0.0] for k in maps}          # sleeve: n>600 G, max; rest: n>600 G, max
    acc = {ref: [[0.0, 0, 0.0] for _ in BANDS] for ref in ("corr", "raw")}   # sum dB^2, n, max dB
    REG = ("drifts", "faces +-15 mm", "body")
    accr = {ref: [[0.0, 0, 0.0] for _ in REG] for ref in ("corr", "raw")}
    Ltot = rmap * th
    old_in, old_out = [0.0, 0, None], [0.0, 0, None]      # max change, n > 0.01 G, (s, d, z) of the max
    for i0 in range(0, nx, CHUNK):
        i1 = min(nx, i0 + CHUNK)
        X, Y = np.meshgrid(x[i0:i1], y, indexing="ij")
        d, s, sleeve = geometry(X, Y, rmap, th)
        r = np.sqrt(d[:, :, None] ** 2 + z[None, None, :] ** 2)
        inpipe = r <= R_PIPE
        win2 = (s >= -wall_d) & (s <= Ltot + wall_d)
        win = np.broadcast_to(win2[:, :, None], r.shape)
        face2 = (np.abs(s) <= NEAR_FACE) | (np.abs(s - Ltot) <= NEAR_FACE)
        reg2 = np.where(face2, 1, np.where((s < 0) | (s > Ltot), 0, 2))
        reg = np.broadcast_to(reg2[:, :, None], r.shape)
        wb = (r > WALL[0]) & inpipe
        sl3 = np.broadcast_to(sleeve[:, :, None], r.shape)
        F = {k: np.asarray(v[0][:, i0:i1]) for k, v in maps.items()}
        for k, f in F.items():
            mag = np.sqrt((f ** 2).sum(axis=0))
            for sel, (ni, mi) in ((wb & sl3, (0, 1)), (wb & ~sl3, (2, 3))):
                v = mag[sel]
                if v.size:
                    wall[k][ni] += int((v > SPURIOUS).sum()); wall[k][mi] = max(wall[k][mi], float(v.max()))
        for ref in ("corr", "raw"):
            dB = np.sqrt(((F["model"] - F[ref]) ** 2).sum(axis=0))
            for b, (lo, hi) in enumerate(BANDS):
                sel = ((r > lo) & (r <= hi) if lo > 0 else (r <= hi)) & win
                v = dB[sel]
                if v.size:
                    acc[ref][b][0] += float((v ** 2).sum()); acc[ref][b][1] += v.size
                    acc[ref][b][2] = max(acc[ref][b][2], float(v.max()))
            for g in range(len(REG)):
                v = dB[(r <= 20e-3) & win & (reg == g)]
                if v.size:
                    accr[ref][g][0] += float((v ** 2).sum()); accr[ref][g][1] += v.size
                    accr[ref][g][2] = max(accr[ref][g][2], float(v.max()))
        if have_old:
            dd = np.sqrt(((F["model"] - F["old"]) ** 2).sum(axis=0))
            S3 = np.broadcast_to(s[:, :, None], r.shape); D3 = np.broadcast_to(d[:, :, None], r.shape)
            Z3 = np.broadcast_to(z[None, None, :], r.shape)
            for box, sel in ((old_in, inpipe & win), (old_out, inpipe & ~win)):
                v = dd[sel]
                if v.size:
                    box[1] += int((v > 1e-6).sum())
                    m = int(np.argmax(v))
                    if v[m] > box[0]:
                        box[0] = float(v[m]); box[2] = (float(S3[sel][m]), float(D3[sel][m]), float(Z3[sel][m]))
    G = 1e4
    print(f"{label}  (rmap {rmap*1e3:.1f} mm, bend {bend:.0f} deg, grid {nx}x{ny}x{nz}, "
          f"spacing {h[0]*1e3:.0f} mm)")
    print("  mid-arc B0 [G]:  " + "   ".join(f"{k} {abs(v)*G:.2f}" for k, v in B0.items()))
    print(f"  1. wall band {WALL[0]*1e3:.1f}-{WALL[1]*1e3:.1f} mm   nodes > {SPURIOUS*G:.0f} G and max |B| [G]")
    print("                 sleeve drifts (>15 mm from a face)     near the faces and the arc")
    for k, (n1, m1, n2, m2) in wall.items():
        print(f"     {k:6s}       {n1:7d}   max {m1*G:7.0f}                 {n2:7d}   max {m2*G:7.0f}")
    print(f"  2. model - map inside 20 mm, between the walls ({wall_d*1e3:.1f} mm outside each face), "
          f"|dB| / B0 (B0 of the map), units 1e-4")
    print("                 0-2 mm rms   max     2-10 mm rms   max     10-20 mm rms   max")
    for ref in ("corr", "raw"):
        b0 = abs(B0[ref]); cells = []
        for sq, n, mx in acc[ref]:
            cells.append(f"{(math.sqrt(sq / n) / b0 * 1e4) if n else float('nan'):9.2f} {mx / b0 * 1e4:7.1f}")
        print(f"     vs {ref:5s}  " + "    ".join(cells))
    print("                 by region, r <= 20 mm:   " + "      ".join(f"{g} rms   max" for g in REG))
    for ref in ("corr", "raw"):
        b0 = abs(B0[ref])
        cells = [f"{(math.sqrt(sq / n) / b0 * 1e4) if n else float('nan'):9.2f} {mx / b0 * 1e4:7.1f}"
                 for sq, n, mx in accr[ref]]
        print(f"     vs {ref:5s}                    " + "        ".join(cells))
    if have_old:
        print(f"  3. new model grid against {fold}, inside the pipe:")
        for name, (mx, n, loc) in (("between the walls", old_in), ("outside the walls", old_out)):
            where = (f"at s {loc[0]*1e3:+.1f} mm (exit face at {Ltot*1e3:.1f}), {loc[1]*1e3:.1f} mm off the orbit "
                     f"in plane, z {loc[2]*1e3:+.1f} mm") if loc else ""
            print(f"     {name:18s} largest change {mx*G:8.3f} G, {n:7d} nodes moved > 0.01 G   {where}")
    else:
        print(f"  3. {fold} not found, skipped")
    print()


if __name__ == "__main__":
    for fam in FAMS:
        missing = [f for f in fam[4:7] if not os.path.exists(f)]
        if missing:
            print(f"{fam[0]}: missing {missing} -- skipped\n"); continue
        check(*fam)
