#!/usr/bin/env python3
"""magmap_curlfix.py -- rebuild the in-plane field of a .mag map from its Bz.

A static field in free space is curl-free, so  dBx/dz = dBz/dx  and  dBy/dz = dBz/dy.
With Bx = By = 0 on the median plane (symmetry), that gives, exactly,

    Bx(x,y,z) = integral_0^z dBz/dx (x,y,z') dz'      By likewise with dBz/dy.

The CST solve resolves Bz to ~0.1 G, which is nothing against 418 G in the body but
is the size of the in-plane components there (0.2-0.5 G) -- and those are what focus
vertically. This replaces them with values derived from Bz: central differences in
x and y, trapezoid in z from the z = 0 plane, Bz untouched. The result is curl-free
by construction. Run it on a finished .mag (after the converter's mask and fill);
it does not care whether the map came from CST or from the analytic model.

    python3 magmap_curlfix.py in.mag out.mag --orbit RMAP_MM BEND_DEG RPIPE_MM

--orbit is the design orbit the map was converted on (the converter's --origin radius,
the bend angle, and the pipe-mask radius): the rebuild is done inside that pipe, nodes
outside it are refilled from the nearest in-pipe node as the converter does, and the
report covers the pipe and the magnet body only.
"""
import argparse, numpy as np
from magnet_fieldio import read_field, write_field
from scipy import ndimage

def pipe_mask(x, y, z, rmap, bend_deg, rpipe):
    """True where a node is more than rpipe from the design orbit (arc about (0,rmap)
    from angle 0 to bend, entrance drift along -x, exit drift along the exit tangent)."""
    th = np.radians(bend_deg)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    a = np.arctan2(X, rmap - Y); a = np.where(a < 0, a + 2 * np.pi, a)
    r = np.hypot(X, Y - rmap)
    d_arc = np.where(a <= th, np.abs(r - rmap), np.inf)
    d_in = np.where(X <= 0, np.abs(Y), np.hypot(X, Y))
    ex, ey = rmap * np.sin(th), rmap * (1 - np.cos(th)); tx, ty = np.cos(th), np.sin(th)
    px, py = X - ex, Y - ey; t = px * tx + py * ty
    d_out = np.where(t >= 0, np.abs(px * ty - py * tx), np.hypot(px, py))
    return np.hypot(np.minimum(np.minimum(d_arc, d_in), d_out), Z) > rpipe

def curl_rms(Bx, By, Bz, d, sel):
    """RMS of the three curl components over the selected nodes, in G/mm"""
    gxz = np.gradient(Bx, d, axis=2); gzx = np.gradient(Bz, d, axis=0)
    gyz = np.gradient(By, d, axis=2); gzy = np.gradient(Bz, d, axis=1)
    gxy = np.gradient(Bx, d, axis=1); gyx = np.gradient(By, d, axis=0)
    r = lambda a: float(np.sqrt(np.mean(a[sel] ** 2))) * 1e4 / 1e3   # T/m -> G/mm
    return r(gxz - gzx), r(gyz - gzy), r(gxy - gyx), r(gzx), r(gzy)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--orbit", nargs=3, type=float, required=True, metavar=("RMAP_MM", "BEND_DEG", "RPIPE_MM"))
    a = ap.parse_args(); src, dst = a.src, a.dst
    m = read_field(src)
    dx, dy, dz = m["dx"], m["dy"], m["dz"]
    assert abs(dx - dy) < 1e-12 and abs(dx - dz) < 1e-12, "expects a cubic grid"
    nz, z0 = m["nz"], m["z0"]
    k0 = int(round(-z0 / dz))
    assert 0 <= k0 < nz and abs(z0 + k0 * dz) < 1e-9, "no z = 0 plane in this map"
    Bx, By, Bz = m["Bx"], m["By"], m["Bz"]
    x = (m["x0"] + dx * np.arange(m["nx"])) * 1e3; y = (m["y0"] + dy * np.arange(m["ny"])) * 1e3
    zz = (z0 + dz * np.arange(nz)) * 1e3
    outside = pipe_mask(x, y, zz, *a.orbit); inside = ~outside
    # one node in from the pipe wall, so the central differences never touch filled nodes
    core = inside & ~ndimage.binary_dilation(outside)
    # B0 from the design orbit itself (mid-arc, median plane) -- not the max inside the
    # pipe, which sits at the wall where the sleeve starts
    rmap, bend = a.orbit[0], np.radians(a.orbit[1])
    ang = np.linspace(0.3, 0.7, 9) * bend
    ii = np.rint((rmap * np.sin(ang) - x[0]) / (dx * 1e3)).astype(int)
    jj = np.rint((rmap * (1 - np.cos(ang)) - y[0]) / (dy * 1e3)).astype(int)
    b0 = float(np.median(np.abs(Bz[ii, jj, k0])))
    Zabs = np.abs(zz)[None, None, :]
    body = core & (np.abs(np.abs(Bz) - b0) < 0.02 * b0) & (Zabs >= 1.5) & (Zabs <= 10.5)   # off-plane body nodes

    before = curl_rms(Bx, By, Bz, dx, core)
    gx = np.gradient(Bz, dx, axis=0)          # dBz/dx  (T/m)
    gy = np.gradient(Bz, dy, axis=1)          # dBz/dy
    Bx2 = np.zeros_like(Bz); By2 = np.zeros_like(Bz)
    for k in range(k0 + 1, nz):               # upward from the median plane
        Bx2[:, :, k] = Bx2[:, :, k - 1] + 0.5 * (gx[:, :, k - 1] + gx[:, :, k]) * dz
        By2[:, :, k] = By2[:, :, k - 1] + 0.5 * (gy[:, :, k - 1] + gy[:, :, k]) * dz
    for k in range(k0 - 1, -1, -1):           # downward
        Bx2[:, :, k] = Bx2[:, :, k + 1] - 0.5 * (gx[:, :, k + 1] + gx[:, :, k]) * dz
        By2[:, :, k] = By2[:, :, k + 1] - 0.5 * (gy[:, :, k + 1] + gy[:, :, k]) * dz
    after = curl_rms(Bx2, By2, Bz, dx, core)
    # outside the pipe: refill from the nearest in-pipe node, as the converter does
    idx = ndimage.distance_transform_edt(outside, return_distances=False, return_indices=True)
    for A in (Bx2, By2): A[outside] = A[tuple(ix[outside] for ix in idx)]

    print(f"{src}: grid {m['nx']}x{m['ny']}x{m['nz']}, {dx*1e3:.1f} mm; pipe r <= {a.orbit[2]} mm holds "
          f"{inside.sum():,} nodes ({inside.mean()*100:.1f} %), B0 on the orbit {b0*1e4:.1f} G")
    print("  curl RMS inside the pipe [G/mm]   dBx/dz-dBz/dx   dBy/dz-dBz/dy   dBx/dy-dBy/dx    (dBz/dx, dBz/dy for scale)")
    print(f"  as read                           {before[0]:12.5f}   {before[1]:12.5f}   {before[2]:12.5f}    ({before[3]:.4f}, {before[4]:.4f})")
    print(f"  rebuilt from Bz                   {after[0]:12.5f}   {after[1]:12.5f}   {after[2]:12.5f}    ({after[3]:.4f}, {after[4]:.4f})")
    ip0 = np.hypot(Bx, By)[body] * 1e4; ip1 = np.hypot(Bx2, By2)[body] * 1e4
    print(f"  in-plane field in the body, 1.5-10.5 mm off the median plane ({body.sum():,} nodes): "
          f"rms {np.sqrt(np.mean(ip0**2)):.3f} G as read -> {np.sqrt(np.mean(ip1**2)):.3f} G rebuilt "
          f"({(np.sqrt(np.mean(ip1**2))/max(np.sqrt(np.mean(ip0**2)),1e-9)-1)*100:+.0f} %)")
    dBx = (Bx2 - Bx)[inside] * 1e4; dBy = (By2 - By)[inside] * 1e4
    print(f"  change inside the pipe -- Bx: rms {np.sqrt(np.mean(dBx**2)):.3f} G, max {np.abs(dBx).max():.2f} G | "
          f"By: rms {np.sqrt(np.mean(dBy**2)):.3f} G, max {np.abs(dBy).max():.2f} G | Bz unchanged")
    write_field(dst, m["x0"], m["y0"], m["z0"], dx, dy, dz, Bx2, By2, Bz)
    print(f"wrote {dst}")

if __name__ == "__main__": main()
