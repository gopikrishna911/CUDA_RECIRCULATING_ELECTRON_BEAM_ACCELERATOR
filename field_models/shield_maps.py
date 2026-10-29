#!/usr/bin/env python3
"""shield_maps.py -- copies of the M2 and M3-M9 model grids with the MuMetal sleeve extended to the cavity wall.

The CST sleeves end 58.5 mm (M2) and 75.0 mm (M3-M9) before the entrance and exit faces, in each map's own
geometry. Past that point the map holds the magnet's unshielded stray field (13-34 G on the orbit). This
writes <map>_sh.mag, in which the field beyond each sleeve end, on both straights, decays as
exp(-(s - s_end)/LAMBDA). That stands in for a sleeve running on to the wall. Nothing else changes.

Map frame (as the tracker reads it): origin on the design orbit at the entrance face, x along the incoming
beam, y toward the bend centre at (0, rmap). The exit face is at (rmap sin th, rmap (1 - cos th)), and the
beam leaves along (cos th, sin th). Nodes with y < rmap belong to the entrance straight (distance before the
face s = -x); nodes with y >= rmap belong to the exit straight (s = distance past the exit face along the
outgoing line).

Run in the run folder (CPU, about a minute per map; writes two new files, the originals are untouched):
  python3 shield_maps.py
"""
import struct, math, shutil
import numpy as np

LAMBDA = 2.0e-3                                    # decay length past the sleeve end [m]
TH = 198.0 * math.pi / 180.0                       # bend of M2-M9
JOBS = [("m2g_e8_5x.mag", 0.1677, 0.0585), ("m3g_e9_0x.mag", 0.1705, 0.0750)]   # model grids: file, rmap, sleeve end

def shield(fn, rmap, send):
    out = fn.replace(".mag", "_sh.mag")
    shutil.copyfile(fn, out)
    with open(out, "rb") as f: h = f.read(68)
    nx, ny, nz = struct.unpack("<iii", h[8:20]); x0, y0, z0, dx, dy, dz = struct.unpack("<6d", h[20:68])
    a = np.memmap(out, dtype="<f8", mode="r+", offset=68, shape=(3, nx, ny, nz))
    x = x0 + dx * np.arange(nx); y = y0 + dy * np.arange(ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    E = np.array([rmap * math.sin(TH), rmap * (1.0 - math.cos(TH))]); d = np.array([math.cos(TH), math.sin(TH)])
    s = np.where(Y < rmap, -X, (X - E[0]) * d[0] + (Y - E[1]) * d[1])      # distance past the face, per straight
    f = np.where(s > send, np.exp(-(s - send) / LAMBDA), 1.0)               # 1 inside the sleeve, decays past its end
    n_changed = int((f < 1.0).sum())
    for c in range(3):
        for k in range(nz):
            a[c, :, :, k] *= f
    a.flush(); del a
    print(f"{fn} -> {out}: grid {nx}x{ny}x{nz}, sleeve end {send*1e3:.1f} mm, {n_changed} of {nx*ny} (x,y) columns tapered")

if __name__ == "__main__":
    for fn, rmap, send in JOBS:
        shield(fn, rmap, send)
