#!/usr/bin/env python3
"""fint_m1.py -- fringe-field integral and body field index of M1 along its orbit, from the field map.

Reads the map with magnet_fieldio.py (same folder) and samples Bz in the midplane (z = 0) along the
design path the tracker uses for its trim (magnet_transport.h, design_Bdl):
    approach line  (x <= 0, y = 0)  ->  arc of radius rho about the bend centre (0, rho), angle 0..theta
    ->  exit line along (cos theta, sin theta)
in the map frame (origin = magnet entrance on the design orbit, +x = entrance beam direction), over the
range the tracker uses: from the cavity exit plane, --range-mm (108.6 mm) before the entrance edge, to the
same distance after the exit edge. Field in the map beyond that range (a separate source near the cavity
wall) never reaches the beam and is left out. Each fringe integral also reports how much of it lies before
the field minimum on the field-free side, i.e. the part that is that source's tail inside the range.

1. Fringe-field integral, each edge separately:
       I = integral of B (B0 - B) / B0^2 ds  =  FINT * 2g     (MAD: FINT * 2 * HGAP)
   reported in mm, so it does not depend on the gap convention. The entrance edge is integrated from
   the field-free approach to the middle of the arc, the exit edge from the middle of the arc to the
   field-free exit. B0 = mean Bz on the orbit over the central half of the arc. The cumulative value at
   10, 20 and 40 mm past each effective field boundary (EFB) is printed. If the value to mid-arc differs
   from the value at EFB+20 mm by more than --drift-pct (5 %) of the latter, the integral is still
   drifting through the body and I is quoted at EFB+20 mm; otherwise to mid-arc.
2. On-orbit local edge angle, each edge separately: the EFB is found on two paths parallel to the
   orbit, offset by +-du (2 mm) toward and away from the bend centre (approach line y = u, concentric
   arc of radius rho - u, exit line), each normalised to its own body field so the body gradient does
   not enter. tan(eps_loc) = -d(EFB depth)/du, with + = vertically focusing, like the pole-face angle.
   Fringe correction at that angle:  psi = (I / rho) (1 + sin^2 eps_loc) / cos eps_loc.
3. Body field index along the orbit:
       n = (rho / B0) dBz/dn_in      (n_in = in-plane normal toward the bend centre; n > 0 focuses vertically)
   by central difference across the orbit; the profile goes to <map>_orbit.csv. n_bar = mean over the
   central half of the arc; theta_body = EFB-to-EFB path length / rho.
4. Budget in 1/f (thin lens, vertical), terms that add:
       hard edge at eps_eff:  2 tan(eps_eff) / rho        hard edge at its optimum:  2 tan(eps_opt) / rho
       gap = the difference
       the on-orbit angle removes      sum over edges [tan eps_eff - tan eps_loc] / rho
       FINT at that angle removes      sum over edges [tan eps_loc - tan(eps_loc - psi)] / rho
       the body index removes          -n_bar theta_body / rho   (positive when n_bar < 0: body defocusing)
   and the net 1/f they predict for the real M1, sum tan(eps_loc - psi)/rho + n_bar theta_body/rho, as an
   equivalent hard-edge angle to set against the optimum.
5. With --offsets only: the local edge angle across the aperture. For each offset u (mm, u > 0 toward the
   bend centre) the EFB of each edge is found on the parallel path at u, and the local angle from the paths
   at u +- du as in 2. Written to <map>_edge_offsets.csv (u, edge, EFB from the hard edge, eps_loc).

Usage:  python3 fint_m1.py m1f_e5_5c.mag
        options: --rho-mm 97.2 (map reference orbit)  --theta-deg 190  --edge-deg 5.06  --opt-deg 2.0
                 --du-mm 2  --drift-pct 5  --range-mm 108.6  --offsets -15 -10 -5 0 5 10 15
"""
import argparse, csv, os
import numpy as np
import magnet_fieldio as mio


def sampler(g):
    x0, y0, z0, dx, dy, dz = g["x0"], g["y0"], g["z0"], g["dx"], g["dy"], g["dz"]
    nx, ny, nz = g["nx"], g["ny"], g["nz"]
    Bz = g["Bz"]

    def inside(x, y, margin=2):
        fx, fy = (x - x0) / dx, (y - y0) / dy
        return (fx >= margin) & (fx <= nx - 1 - margin) & (fy >= margin) & (fy <= ny - 1 - margin)

    def bz(x, y, z=0.0):
        x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
        z = np.full_like(x, z)
        fx, fy, fz = (x - x0) / dx, (y - y0) / dy, (z - z0) / dz
        i = np.clip(np.floor(fx).astype(int), 0, nx - 2)
        j = np.clip(np.floor(fy).astype(int), 0, ny - 2)
        k = np.clip(np.floor(fz).astype(int), 0, nz - 2)
        wx, wy, wz = fx - i, fy - j, fz - k
        c = lambda a, b, cc: Bz[i + a, j + b, k + cc]
        c00 = c(0, 0, 0) * (1 - wx) + c(1, 0, 0) * wx
        c10 = c(0, 1, 0) * (1 - wx) + c(1, 1, 0) * wx
        c01 = c(0, 0, 1) * (1 - wx) + c(1, 0, 1) * wx
        c11 = c(0, 1, 1) * (1 - wx) + c(1, 1, 1) * wx
        c0 = c00 * (1 - wy) + c10 * wy
        c1 = c01 * (1 - wy) + c11 * wy
        return c0 * (1 - wz) + c1 * wz

    return inside, bz


def design_path(inside, rho, theta, ds, u=0.0, rng=np.inf):
    """Points, unit inward normals, arc angle (nan on the lines) and region along the design path, or along
    the parallel path offset by u toward the bend centre (approach y = u, arc of radius rho - u about the
    same centre (0, rho), exit line). s = 0 where the arc starts."""
    r = rho - u
    xa = [0.0]
    while xa[-1] - ds >= -rng - 1e-12 and inside(np.array([xa[-1] - ds]), np.array([u]))[0]:
        xa.append(xa[-1] - ds)
    xa = np.array(xa[::-1][:-1])                          # start ... -ds (x = 0 is the arc's first point)
    P = [np.c_[xa, np.full_like(xa, u)]]
    N = [np.tile([0.0, 1.0], (len(xa), 1))]
    A = [np.full(len(xa), np.nan)]
    R = [np.zeros(len(xa), int)]
    na = int(round(r * theta / ds))
    a = np.linspace(0.0, theta, na + 1)
    P.append(np.c_[r * np.sin(a), rho - r * np.cos(a)])
    N.append(np.c_[-np.sin(a), np.cos(a)])
    A.append(a)
    R.append(np.ones(len(a), int))
    pe = np.array([r * np.sin(theta), rho - r * np.cos(theta)])
    te = np.array([np.cos(theta), np.sin(theta)])
    L = [ds]
    while L[-1] <= rng + 1e-12 and inside(np.array([pe[0] + te[0] * L[-1]]), np.array([pe[1] + te[1] * L[-1]]))[0]:
        L.append(L[-1] + ds)
    L = np.array(L[:-1])
    P.append(pe + np.outer(L, te))
    N.append(np.tile([-np.sin(theta), np.cos(theta)], (len(L), 1)))
    A.append(np.full(len(L), np.nan))
    R.append(np.full(len(L), 2, int))
    P, N, A, R = (np.concatenate(v) for v in (P, N, A, R))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    s -= s[len(xa)]                                       # s = 0 at the hard-edge entrance (arc start)
    return P, N, A, R, s


def edges(bz, inside, rho, theta, ds, u=0.0, rng=np.inf):
    """Normalised field, fringe integrals and EFBs of both edges along the path offset by u."""
    P, N, A, R, s = design_path(inside, rho, theta, ds, u, rng)
    r = rho - u
    B = bz(P[:, 0], P[:, 1])
    arc = R == 1
    central = arc & (A >= 0.25 * theta) & (A <= 0.75 * theta)
    B0 = B[central].mean()
    b = B / B0
    i_mid = np.where(arc)[0][np.argmin(np.abs(A[arc] - 0.5 * theta))]
    f = b * (1 - b)
    out = {}
    for name, sl in (("entrance", slice(0, i_mid + 1)), ("exit", slice(i_mid, len(s)))):
        ss, bb, ff = s[sl] - s[0], b[sl], f[sl]            # distance from the field-free end
        if name == "exit":                                 # integrate from the field-free side inward
            ss, bb, ff = (s[-1] - s[sl])[::-1], bb[::-1], ff[::-1]
        Ib = cumtrapz(bb, ss)[-1]                          # = depth of the body part beyond the EFB
        s_efb = ss[-1] - Ib                                # EFB, measured from the field-free end
        cum = cumtrapz(ff, ss)
        depth = {d: np.interp(s_efb + d * 1e-3, ss, cum) for d in (10, 20, 40)}
        pre = ss < s_efb                                   # field-free side of this edge's EFB
        tail = cum[np.argmin(np.where(pre, bb, np.inf))] if pre.any() else 0.0
        # EFB relative to the hard edge (arc start / arc end), + = into the magnet
        efb = (s[0] + s_efb) if name == "entrance" else (s[-1] - s_efb)
        rel = efb if name == "entrance" else (r * theta - efb)
        out[name] = dict(I_mid=cum[-1], efb=efb, rel=rel, depth=depth, tail=tail)
    return dict(P=P, N=N, A=A, R=R, s=s, B=B, B0=B0, b=b, arc=arc, central=central, edge=out)


def cumtrapz(y, s):
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(s))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map", help="field map (.mag), e.g. m1f_e5_5c.mag")
    ap.add_argument("--rho-mm", type=float, default=97.2, help="map reference orbit radius [mm]")
    ap.add_argument("--theta-deg", type=float, default=190.0, help="bend angle [deg]")
    ap.add_argument("--edge-deg", type=float, default=5.06, help="effective edge angle [deg]")
    ap.add_argument("--opt-deg", type=float, default=2.0, help="hard-edge optimum edge angle [deg]")
    ap.add_argument("--ds-mm", type=float, default=0.25, help="path step [mm]")
    ap.add_argument("--du-mm", type=float, default=2.0, help="offset of the paths for the local edge angle [mm]")
    ap.add_argument("--range-mm", type=float, default=108.6,
                    help="path range before the entrance edge and after the exit edge, as the tracker uses [mm]")
    ap.add_argument("--drift-pct", type=float, default=5.0,
                    help="quote I at EFB+20 mm when mid-arc differs from it by more than this [%%]")
    ap.add_argument("--offsets", type=float, nargs="+", default=None,
                    help="offsets u [mm], u > 0 toward the bend centre, at which to report the local edge angle, "
                         "e.g. --offsets -15 -10 -5 0 5 10 15")
    a = ap.parse_args()

    g = mio.read_field(a.map)
    inside, bz = sampler(g)
    rho, theta, ds = a.rho_mm * 1e-3, np.radians(a.theta_deg), a.ds_mm * 1e-3
    h = max(g["dx"], g["dy"])                              # gradient step across the orbit
    print(f"{a.map}: grid {g['nx']}x{g['ny']}x{g['nz']}, d = {g['dx']*1e3:.1f} mm | orbit rho = {a.rho_mm} mm, "
          f"theta = {a.theta_deg} deg, centre (0, rho) | dBz/dn by +-{h*1e3:.1f} mm")

    rng = a.range_mm * 1e-3
    o = edges(bz, inside, rho, theta, ds, 0.0, rng)
    P, N, A, R, s, B, B0, b, arc, central = (o[k] for k in ("P", "N", "A", "R", "s", "B", "B0", "b", "arc", "central"))
    print(f"B0 = {B0*1e4:.1f} G on the orbit (central half of the arc; rms variation {np.std(b[central])*100:.2f} %, "
          f"range {b[central].min():.4f}..{b[central].max():.4f})")
    print(f"path: approach {-s[0]*1e3:.1f} mm, arc {rho*theta*1e3:.1f} mm, exit {(s[-1]-rho*theta)*1e3:.1f} mm "
          f"| b at the ends {b[0]:+.4f}, {b[-1]:+.4f}")

    # index along the orbit
    Bp = bz(P[:, 0] + h * N[:, 0], P[:, 1] + h * N[:, 1])
    Bm = bz(P[:, 0] - h * N[:, 0], P[:, 1] - h * N[:, 1])
    nidx = rho / B0 * (Bp - Bm) / (2 * h)

    # on-orbit local edge angle from the EFB depth on the paths at +-du
    du = a.du_mm * 1e-3
    op, om = edges(bz, inside, rho, theta, ds, +du, rng), edges(bz, inside, rho, theta, ds, -du, rng)
    out = o["edge"]
    eps, eopt = np.radians(a.edge_deg), np.radians(a.opt_deg)
    for name in ("entrance", "exit"):
        e = out[name]
        e["eps"] = np.arctan(-(op["edge"][name]["rel"] - om["edge"][name]["rel"]) / (2 * du))
        I20 = e["depth"][20]
        e["drift"] = abs(e["I_mid"] - I20) > a.drift_pct / 100.0 * abs(I20)
        e["I"] = I20 if e["drift"] else e["I_mid"]
        e["psi"] = e["I"] / rho * (1 + np.sin(e["eps"]) ** 2) / np.cos(e["eps"])

    print("\n1. Fringe-field integral  I = int B(B0-B)/B0^2 ds = FINT*2g")
    print("   edge       to mid-arc   at EFB+10 / +20 / +40 mm   quoted I [mm]              before the field minimum [mm]"
          "   EFB from the hard edge [mm]")
    for name in ("entrance", "exit"):
        e = out[name]; d = e["depth"]
        print(f"   {name:9s}   {e['I_mid']*1e3:6.2f}     {d[10]*1e3:6.2f} / {d[20]*1e3:6.2f} / {d[40]*1e3:6.2f}"
              f"     {e['I']*1e3:6.2f} ({'EFB+20, drifting' if e['drift'] else 'mid-arc'})"
              f"          {e['tail']*1e3:6.2f}                        {e['rel']*1e3:+7.2f}")
    print(f"   (quoted at EFB+20 mm when mid-arc differs from it by more than {a.drift_pct:g} %;"
          " EFB: + = inside the magnet, - = out in the drift)")

    print(f"\n2. On-orbit local edge angle (EFB depth on paths at +-{a.du_mm:g} mm; + focuses vertically)")
    print("   edge       EFB at -du / +du [mm]    eps_loc [deg]   psi at eps_loc [deg]")
    for name in ("entrance", "exit"):
        e = out[name]
        print(f"   {name:9s}   {om['edge'][name]['rel']*1e3:+7.2f} / {op['edge'][name]['rel']*1e3:+7.2f}"
              f"          {np.degrees(e['eps']):6.2f}            {np.degrees(e['psi']):5.2f}")

    theta_body = (out["exit"]["efb"] - out["entrance"]["efb"]) / rho
    nbar = nidx[central].mean()
    print("\n3. Body field index on the orbit  n = (rho/B0) dBz/dn_in   (n > 0 focuses vertically)")
    print("   arc [deg]   Bz [G]     b        n")
    for adeg in range(0, int(a.theta_deg) + 1, 10):
        i = np.where(arc)[0][np.argmin(np.abs(A[arc] - np.radians(adeg)))]
        print(f"   {adeg:6d}    {B[i]*1e4:7.1f}  {b[i]:7.4f}  {nidx[i]:+7.3f}")
    print(f"   central half of the arc: n_bar = {nbar:+.3f} (range {nidx[central].min():+.3f}..{nidx[central].max():+.3f})"
          f" | theta_body (EFB to EFB) = {np.degrees(theta_body):.1f} deg")

    E = ("entrance", "exit")
    inv_eff = 2 * np.tan(eps) / rho
    inv_opt = 2 * np.tan(eopt) / rho
    gap = inv_eff - inv_opt
    red_loc = sum((np.tan(eps) - np.tan(out[e]["eps"])) / rho for e in E)
    red_fint = sum((np.tan(out[e]["eps"]) - np.tan(out[e]["eps"] - out[e]["psi"])) / rho for e in E)
    red_body = -nbar * theta_body / rho
    tot = red_loc + red_fint + red_body
    net = sum(np.tan(out[e]["eps"] - out[e]["psi"]) / rho for e in E) + nbar * theta_body / rho
    print(f"\n4. Vertical budget in 1/f [m^-1], rho = {a.rho_mm} mm")
    print(f"   hard edge, 2 x {a.edge_deg} deg            {inv_eff:6.3f}")
    print(f"   hard edge, 2 x {a.opt_deg} deg (optimum)    {inv_opt:6.3f}")
    print(f"   gap to explain                   {gap:6.3f}")
    print(f"   on-orbit edge angle              {red_loc:6.3f}")
    print(f"   FINT at the on-orbit angle       {red_fint:6.3f}")
    print(f"   body index (-n_bar theta/rho)    {red_body:6.3f}")
    print(f"   sum of the three                 {tot:6.3f}  = {100*tot/gap:.0f} % of the gap (residual {gap-tot:+.3f})")
    print(f"   net 1/f of the real M1 from these terms {net:6.3f}, a hard edge of 2 x "
          f"{np.degrees(np.arctan(rho*net/2)):.2f} deg (optimum {a.opt_deg} deg)")

    if a.offsets:
        us = a.offsets
        print(f"\n5. Local edge angle across the aperture (EFB on the path at u, angle from paths at u +- {a.du_mm:g} mm;"
              " u > 0 toward the bend centre)")
        print("   u [mm]    EFB from the hard edge [mm]     eps_loc [deg]")
        print("             entrance      exit              entrance   exit")
        rows = []
        for u0 in us:
            u = u0 * 1e-3
            oc = edges(bz, inside, rho, theta, ds, u, rng)
            opu, omu = edges(bz, inside, rho, theta, ds, u + du, rng), edges(bz, inside, rho, theta, ds, u - du, rng)
            res = {}
            for name in E:
                res[name] = (oc["edge"][name]["rel"],
                             np.arctan(-(opu["edge"][name]["rel"] - omu["edge"][name]["rel"]) / (2 * du)))
                rows.append([f"{u0:.3f}", name, f"{res[name][0]*1e3:.4f}", f"{np.degrees(res[name][1]):.4f}"])
            print(f"   {u0:+6.1f}     {res['entrance'][0]*1e3:+7.2f}    {res['exit'][0]*1e3:+7.2f}"
                  f"             {np.degrees(res['entrance'][1]):6.2f}   {np.degrees(res['exit'][1]):6.2f}")
        fo = os.path.splitext(os.path.basename(a.map))[0] + "_edge_offsets.csv"
        with open(fo, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["u_mm", "edge", "efb_from_hard_edge_mm", "eps_loc_deg"])
            w.writerows(rows)
        print(f"   written: {fo}")

    fcsv = os.path.splitext(os.path.basename(a.map))[0] + "_orbit.csv"
    with open(fcsv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["s_mm", "x_mm", "y_mm", "region", "arc_deg", "Bz_G", "b", "n"])
        reg = np.array(["approach", "arc", "exit"])[R]
        for k in range(len(s)):
            w.writerow([f"{s[k]*1e3:.3f}", f"{P[k,0]*1e3:.3f}", f"{P[k,1]*1e3:.3f}", reg[k],
                        "" if np.isnan(A[k]) else f"{np.degrees(A[k]):.3f}", f"{B[k]*1e4:.3f}",
                        f"{b[k]:.6f}", f"{nidx[k]:.5f}"])
    print(f"\nprofile along the orbit: {fcsv}")


if __name__ == "__main__":
    main()
