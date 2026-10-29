#!/usr/bin/env python3
"""probe_sleeve.py -- stray field between each M2-M9 magnet's CST sleeve end and the tracker's wall plane.

The CST sleeves end 58.5 mm (M2) and 75.0 mm (M3-M9) before the entrance face, in the maps' own geometry.
In the corrected machine M2-M9 sit farther out, so the beam runs a few mm outside the sleeve end before
it reaches the wall plane (x = -drift). This reads the maps along the incoming design orbit (y = z = 0 in
the map's local frame), as the tracker looks them up (in-plane scale rmap/rho about the bend centre, which
on the entrance line is x_map = x * rmap / rho), and prints
  - Bz, Bx, By along the line, from beyond the wall plane to well inside the sleeve;
  - the unshielded length, its integral of Bz, and the bend it gives the reference (mrad).

Run in the run folder (CPU only, seconds):  python3 probe_sleeve.py final_mx.mfz
"""
import sys, struct, math
import numpy as np

MAPS = {2: ("m2fine_e8_5c.mag", 0.1677, 0.0585), 3: ("m3fine_e9_0c.mag", 0.1705, 0.0750)}   # file, rmap, sleeve end
MC2 = 510998.95; C = 299792458.0

def load(fn):
    with open(fn, "rb") as f: h = f.read(68)
    nx, ny, nz = struct.unpack("<iii", h[8:20]); x0, y0, z0, dx, dy, dz = struct.unpack("<6d", h[20:68])
    a = np.memmap(fn, dtype="<f8", mode="r", offset=68, shape=(3, nx, ny, nz))
    return a, (x0, y0, z0), (dx, dy, dz), (nx, ny, nz)

def B_on_line(m, x):                     # trilinear along x at y = z = 0
    a, o, d, n = m
    fy = (0.0 - o[1]) / d[1]; fz = (0.0 - o[2]) / d[2]; j, k = int(math.floor(fy)), int(math.floor(fz)); wy, wz = fy - j, fz - k
    fx = (x - o[0]) / d[0]; i = int(math.floor(fx)); wx = fx - i
    if i < 0 or i >= n[0] - 1: return None
    out = []
    for c in range(3):
        A = a[c]
        v = 0.0
        for di, wi in ((0, 1 - wx), (1, wx)):
            for dj, wj in ((0, 1 - wy), (1, wy)):
                for dk, wk in ((0, 1 - wz), (1, wz)):
                    v += wi * wj * wk * A[i + di, j + dj, k + dk]
        out.append(v)
    return out                            # Bx, By, Bz [T]

def main():
    mfz = sys.argv[1] if len(sys.argv) > 1 else "final_mx.mfz"
    mags = []
    for line in open(mfz):
        if line.startswith("#"): continue
        p = line.split()
        if len(p) >= 6: mags.append((int(p[0]), float(p[2]), abs(float(p[3])), float(p[5])))
    cache = {}
    print(f"machine {mfz}")
    print("  mag  drift[mm] rho[mm] | sleeve end (machine) [mm] | unshielded [mm] | int Bz dx [G mm] | bend [mrad] | Bz at the wall [G]")
    for k, rho, d, KE in mags:
        if k == 1: continue
        fam = 2 if k == 2 else 3
        fn, rmap, send = MAPS[fam]
        if fn not in cache: cache[fn] = load(fn)
        m = cache[fn]; s = rmap / rho
        x_end = -send / s                                   # sleeve end in machine coordinates
        L = d - send / s                                    # unshielded length from the wall plane
        brho = math.sqrt((KE * 1e3 + MC2) ** 2 - MC2 ** 2) / C
        I = 0.0; h = 0.25e-3
        if L > 0:
            nstep = max(1, int(L / h)); hh = L / nstep
            for q in range(nstep):
                x = -d + (q + 0.5) * hh
                b = B_on_line(m, x * s)
                if b: I += b[2] * hh
        bw = B_on_line(m, -d * s)
        print(f"  M{k}   {d*1e3:7.2f}  {rho*1e3:7.2f} |        {x_end*1e3:8.2f}           |     {L*1e3:6.2f}      |"
              f"    {I*1e7:9.2f}     |   {I/brho*1e3:7.3f}   |  {bw[2]*1e4 if bw else float('nan'):7.2f}")
    for fam, (fn, rmap, send) in MAPS.items():
        m = cache.get(fn) or load(fn)
        print(f"\n  {fn} along the incoming orbit (map coordinates; sleeve end at x = {-send*1e3:.1f} mm)")
        for xm in range(-100, -35, 5):
            b = B_on_line(m, xm * 1e-3)
            if b: print(f"    x {xm:5d} mm   Bz {b[2]*1e4:8.2f} G   Bx {b[0]*1e4:8.2f} G   By {b[1]*1e4:8.2f} G")
            else: print(f"    x {xm:5d} mm   (outside the map)")

if __name__ == "__main__":
    main()
