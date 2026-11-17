#!/usr/bin/env python3
"""kick_centroid.py -- how much the centre-plane (thin) kick misplaces particles at the inner-conductor exit.

The tracker applies the whole interpass impulse at the centre-plane crossing time t_c. The real force acts
along the path, from t_c - W/v to t_c + W/v. Both give the same angle at the window exit; the positions
there differ by
    delta = -(v/p) * integral (t - t_c) F(t) dt
(first moment of the force about t_c; zero when the force is symmetric about the centre plane). After the
window the force is zero, so delta is carried unchanged to every later aperture.

Same physics, sampling and softening as crossing_dump.py --soft-lab: straight lines, exact field of uniformly
moving sources, closed-form time integrals (written about each pair's closest approach, so nothing cancels).
Also counts how many test particles leave the 20 mm bore (--ap) that the tracker applies inside the inner
conductor, |x| < W, with the thin kick and with the distributed force, checked at the quarter points, the centre
plane and the exit, by straight-line transport from the centre-plane record (the inside is RF-free).

Inputs: <prefix>_pNN_centre.bin (tracker dumps; centre records are taken before the kick).
Usage (in the run folder):
  python3 kick_centroid.py --prefix prodsl_xon --ninj 3550 --passes 1,2 --ntest 10000 --nsrc 5000
"""
import argparse, glob, re, sys
import numpy as np

C = 299792458.0; QE = 1.602176634e-19; EPS0 = 8.8541878128e-12; ME = 9.1093837015e-31


def read_dump(fn):
    with open(fn, "rb") as f:
        n, ncol = np.fromfile(f, dtype=np.int32, count=2)
        azim, trf = np.fromfile(f, dtype=np.float64, count=2)
        rows = np.fromfile(f, dtype=np.float64, count=int(n) * int(ncol)).reshape(int(n), int(ncol))
    return rows, float(azim), float(trf)


def to_global(rows, azim, k, trf):
    t, y, z, ux, uy, uz = rows.T
    ca, sa = np.cos(azim), np.sin(azim)
    rc = np.stack([-y * sa, y * ca, z], axis=1)
    u = np.stack([ux * ca - uy * sa, ux * sa + uy * ca, uz], axis=1)
    g = np.sqrt(1.0 + (u ** 2).sum(1) / C ** 2)
    v = u / g[:, None]
    trel = t - (k - 1) * trf
    return rc - v * trel[:, None], v, g, trel


def impulse_and_moment(r0t, vt, tc, W, r0s, vs, qs, soft, fr=(1.0,)):
    """For each fraction f of the window: impulse from the window start to t_f = t_lo + f (t_hi - t_lo)
    [kg m/s] and its first moment about tc [kg m s], on test electrons from source charges.
    Lab-frame softening soft^2 (1 - b_s^2), as crossing_dump.py --soft-lab and the tracker."""
    bt = vt / C; bs = vs / C
    R0 = r0t[:, None, :] - r0s[None, :, :]
    w = vt[:, None, :] - vs[None, :, :]
    bs2 = (bs ** 2).sum(1)
    om = (1 - bs2)[None, :]

    def gform(x, y):
        return om * (x * y).sum(2) + (x * bs[None]).sum(2) * (y * bs[None]).sum(2)
    a = gform(w, w)
    ts = -gform(w, R0) / a                                   # time of closest approach
    Rp = R0 + w * ts[..., None]                              # separation at closest approach
    q0 = gform(Rp, Rp) + soft ** 2 * om                      # Q = a tau^2 + q0, tau = t - ts
    speed = np.sqrt((vt ** 2).sum(1))
    tlo = tc - W / speed

    def prim(tau):
        sq = np.sqrt(a * tau * tau + q0)
        J0 = tau / (q0 * sq)                                 # int dtau / Q^1.5
        J1 = -1.0 / (a * sq)                                 # int tau dtau / Q^1.5
        J2 = (np.arcsinh(tau * np.sqrt(a / q0)) / np.sqrt(a) - tau / sq) / a   # int tau^2 dtau / Q^1.5
        return J0, J1, J2
    K = (qs * (1 - bs2) / (4 * np.pi * EPS0))[None, :, None]
    btbs = (bt[:, None, :] * bs[None, :, :]).sum(2)

    def force(Ei):
        return QE * ((1 - btbs)[..., None] * Ei + bs[None, :, :] * (bt[:, None, :] * Ei).sum(2)[..., None]).sum(1)
    l0, l1, l2 = prim(tlo[:, None] - ts)
    out = []
    for f in fr:
        tf = tlo + f * 2 * W / speed
        h0, h1, h2 = prim(tf[:, None] - ts)
        J0, J1, J2 = h0 - l0, h1 - l1, h2 - l2
        E0 = K * (Rp * J0[..., None] + w * J1[..., None])                                   # int E dt
        E1 = K * (Rp * J1[..., None] + w * J2[..., None]) + (ts - tc[:, None])[..., None] * E0   # int (t - tc) E dt
        out.append((force(E0), force(E1)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--ninj", type=int, required=True)
    ap.add_argument("--ipeak", type=float, default=0.96)
    ap.add_argument("--dt-ps", type=float, default=1.0)
    ap.add_argument("--window", type=float, default=0.3333)
    ap.add_argument("--passes", default="1,2", help="test passes")
    ap.add_argument("--ntest", type=int, default=10000)
    ap.add_argument("--nsrc", type=int, default=5000)
    ap.add_argument("--soft", type=float, default=0.5e-3)
    ap.add_argument("--ap", type=float, default=20e-3, help="inner-conductor aperture radius [m]")
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--check", type=int, default=0, help="also check the moment by quadrature on N test particles")
    a = ap.parse_args()

    files = sorted(glob.glob(f"{a.prefix}_p[0-9][0-9]_centre.bin"))
    if not files:
        sys.exit(f"no {a.prefix}_pNN_centre.bin files found")
    P = {}
    for fn in files:
        k = int(re.search(r"_p(\d\d)_centre", fn).group(1))
        rows, azim, trf = read_dump(fn)
        r0, v, g, trel = to_global(rows, azim, k, trf)
        P[k] = dict(rows=rows, r0=r0, v=v, g=g, trel=trel)
    wsteps = int(trf / 6.0 / (a.dt_ps * 1e-12))
    qmac = a.ipeak * (trf / 6.0) / (a.ninj * wsteps)
    rng = np.random.default_rng(a.seed)
    src = {}
    for k, d in P.items():
        n = len(d["rows"]); m = min(a.nsrc, n)
        idx = rng.choice(n, m, replace=False)
        src[k] = (d["r0"][idx], d["v"][idx], np.full(m, qmac * n / m))
    print(f"{a.prefix}: passes {sorted(P)} | {wsteps} steps per bunch | macroparticle charge {qmac*1e15:.3f} fC | "
          f"window +-{a.window*1e3:.0f} mm | {a.nsrc} sources per pass | lab-frame softening {a.soft*1e3:g} mm")
    FR = (0.25, 0.5, 0.75, 1.0)                              # entry = 0, centre plane = 0.5, exit = 1
    print("\n pass  ntest  dz' rms   dy' rms | exit offset, distributed - thin [mm] |  lost in the 20 mm bore,")
    print("               [mrad]   [mrad]  |  z rms    z max    y rms    y max    |  % of the pass: thin  distributed")
    for k in [int(x) for x in a.passes.split(",")]:
        d = P[k]; n = len(d["rows"]); m = min(a.ntest, n)
        it = rng.choice(n, m, replace=False)
        r0t, vt, gt, tc = d["r0"][it], d["v"][it], d["g"][it], d["trel"][it]
        acc = [[np.zeros((m, 3)), np.zeros((m, 3))] for _ in FR]
        for j in sorted(P):
            if j == k:
                continue
            rs, vs, qs = src[j]
            for s0 in range(0, len(rs), a.chunk):
                res = impulse_and_moment(r0t, vt, tc, a.window, rs[s0:s0 + a.chunk], vs[s0:s0 + a.chunk],
                                         qs[s0:s0 + a.chunk], a.soft, FR)
                for q, (i0, i1) in enumerate(res):
                    acc[q][0] += i0; acc[q][1] += i1
        speed = np.sqrt((vt ** 2).sum(1)); p = gt * ME * speed
        vhat = vt / speed[:, None]; yhat = np.cross(np.array([0.0, 0.0, 1.0]), vhat)
        dp = acc[-1][0]
        dzp = dp[:, 2] / p; dyp = (dp * yhat).sum(1) / p
        rows = d["rows"][it]                                   # pass frame: t, y, z, ux, uy, uz (before the kick)
        yc, zc, ux, uy, uz = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5]
        lost_thin = np.zeros(m, bool); lost_dist = np.zeros(m, bool); pre = np.zeros(m, bool)
        for q, f in enumerate(FR):
            xs = (2 * f - 1) * a.window                        # distance along the pass from the centre plane
            ys = yc + uy / ux * xs; zs = zc + uz / ux * xs    # straight line through the record
            dtf = xs / speed                                   # t_f - t_c
            imp, mom = acc[q]
            dev = speed[:, None] / p[:, None] * (dtf[:, None] * imp - mom)    # distributed deviation [m]
            ydist = ys + (dev * yhat).sum(1); zdist = zs + dev[:, 2]
            out_dist = np.hypot(ydist, zdist) > a.ap
            if f <= 0.5:                                       # before the centre the record passed undeflected
                out_dist &= np.hypot(ys, zs) <= a.ap
            lost_dist |= out_dist
            if f <= 0.5:
                pre |= out_dist
            if f > 0.5:                                        # thin kick: deflected only after the centre
                lost_thin |= np.hypot(ys + dyp * xs, zs + dzp * xs) > a.ap
            if f == 1.0:
                ez = zdist - (zs + dzp * xs); ey = ydist - (ys + dyp * xs)
        print(f"  {k:3d}  {m:6d}  {dzp.std()*1e3:6.3f}   {dyp.std()*1e3:6.3f}  |  {ez.std()*1e3:6.3f}  {np.abs(ez).max()*1e3:6.3f}"
              f"   {ey.std()*1e3:6.3f}  {np.abs(ey).max()*1e3:6.3f}   |  {100*lost_thin.mean():18.2f}  {100*lost_dist.mean():6.2f}")
        print(f"        lost only with the thin kick {100*(lost_thin & ~lost_dist).mean():.2f}%, only with the distributed force "
              f"{100*(lost_dist & ~lost_thin).mean():.2f}%, before the centre plane {100*pre.mean():.2f}%")
        if a.check:
            nc = min(a.check, m); err = 0.0; ref = 0.0
            for i in range(nc):
                for j in sorted(P):
                    if j == k:
                        continue
                    rs, vs, qs = src[j]
                    m1 = impulse_and_moment(r0t[i:i+1], vt[i:i+1], tc[i:i+1], a.window, rs, vs, qs, a.soft)[0][1]
                    m1q = quad_moment(r0t[i], vt[i], tc[i], a.window, rs, vs, qs, a.soft)
                    err = max(err, np.abs(m1[0] - m1q).max()); ref = max(ref, np.abs(m1q).max())
            print(f"        check on {nc} particles: closed form against quadrature, max |diff| / max |moment| = {err/ref:.2e}")


def quad_moment(r0, v, tc, W, rs, vs, qs, soft, n=200001):
    """First moment of the force about tc by direct quadrature (Simpson) of the uniform-motion field."""
    speed = np.sqrt((v ** 2).sum()); t = np.linspace(tc - W / speed, tc + W / speed, n)
    bt = v / C; bs = vs / C; bs2 = (bs ** 2).sum(1)
    acc = np.zeros(3); h = t[1] - t[0]
    wts = np.ones(n); wts[1:-1:2] = 4; wts[2:-1:2] = 2; wts *= h / 3
    for s in range(len(rs)):
        R = (r0[None, :] + v[None, :] * t[:, None]) - (rs[s][None, :] + vs[s][None, :] * t[:, None])
        Q = (1 - bs2[s]) * (R * R).sum(1) + (R @ bs[s]) ** 2 + soft ** 2 * (1 - bs2[s])
        E = qs[s] * (1 - bs2[s]) / (4 * np.pi * EPS0) * R / Q[:, None] ** 1.5
        F = QE * ((1 - bt @ bs[s]) * E + bs[s][None, :] * (E @ bt)[:, None])
        acc += ((t - tc)[:, None] * F * wts[:, None]).sum(0)
    return acc


if __name__ == "__main__":
    main()
