#!/usr/bin/env python3
"""crossing_dump.py -- kicks between bunches of different passes at the cavity centre,
from the tracker's centre-plane dumps (dump=<prefix> -> <prefix>_pNN_centre.bin).

In CW operation every pass closes on one RF period, so the bunches of all passes cross
the cavity centre together. The tracker follows one pass at a time and never sees the
others. This script takes each pass's real centre-plane distribution and computes, for a
sample of its particles, the momentum kick from every other pass's bunch.

Model
  * Each particle moves on a straight line at constant velocity through the centre region
    (inside the inner conductor the RF field is zero). Kicks are too small to bend the
    paths within the window.
  * Field of each source macroparticle: exact field of a uniformly moving point charge,
    with its own velocity (E, and B = v x E / c^2). The impulse over a finite window has a
    closed form, so no time stepping is needed.
  * Event alignment: pass k's bunch at a given crossing left the gun k-1 periods earlier,
    so its times are shifted by (k-1) T_rf. Residual closure slips stay in the data.
  * Pass frames are rotations of one global frame about the cavity axis (z), by the
    crossing azimuth stored in each file.
  * The window is the test particle's path within +-W of the centre (default: the inner
    conductor radius). Conductor images are ignored.

File format (written by dump_write in the tracker): int32 n, int32 ncol, float64 azimuth
[rad], float64 RF period [s], then n rows of ncol float64. Centre rows: t, y, z, ux, uy, uz
(u = gamma*v, m/s; x is along the pass, z is the cavity axis).

Usage:  python3 crossing_dump.py --prefix xcross1 --ninj 250
Output: a summary table per pass and <prefix>_crossing.npz with per-particle kicks.
"""
import argparse, glob, os, re, sys
import numpy as np

C = 299792458.0; QE = 1.602176634e-19; EPS0 = 8.8541878128e-12
ME = 9.1093837015e-31; MC2_KEV = 510.99895

def read_dump(fn):
    with open(fn, "rb") as f:
        n, ncol = np.fromfile(f, dtype=np.int32, count=2)
        azim, trf = np.fromfile(f, dtype=np.float64, count=2)
        rows = np.fromfile(f, dtype=np.float64, count=int(n) * int(ncol)).reshape(int(n), int(ncol))
    return rows, float(azim), float(trf)

def to_global(rows, azim, k, trf):
    """centre rows of pass k -> positions at the common reference time t=0, velocities, gamma"""
    t, y, z, ux, uy, uz = rows.T
    ca, sa = np.cos(azim), np.sin(azim)
    rc = np.stack([-y * sa, y * ca, z], axis=1)                  # local x = 0 at the centre plane
    u = np.stack([ux * ca - uy * sa, ux * sa + uy * ca, uz], axis=1)
    g = np.sqrt(1.0 + (u ** 2).sum(1) / C ** 2)
    v = u / g[:, None]
    trel = t - (k - 1) * trf                                     # same crossing event for every pass
    r0 = rc - v * trel[:, None]                                  # where the particle is at t=0
    return r0, v, g, trel

def impulse(r0t, vt, tlo, thi, r0s, vs, qs, soft, soft_lab=False):
    """Momentum kick [kg m/s] on electrons (r0t, vt, window [tlo,thi]) from source charges
    qs [C] at (r0s, vs). Straight lines; exact uniform-velocity fields; closed-form time
    integral of R(t)/Q(t)^1.5 with Q quadratic in t."""
    bt = vt / C; bs = vs / C
    R0 = r0t[:, None, :] - r0s[None, :, :]                       # (M,S,3)
    w = vt[:, None, :] - vs[None, :, :]
    bs2 = (bs ** 2).sum(1)                                       # (S,)
    # G = (1-b^2) I + b b^T  ->  x^T G y = (1-b^2) x.y + (b.x)(b.y)
    def gform(x, y):
        return (1 - bs2)[None, :] * (x * y).sum(2) + (x * bs[None]).sum(2) * (y * bs[None]).sum(2)
    a = gform(w, w); b = gform(w, R0)
    c = gform(R0, R0) + soft ** 2 * ((1 - bs2)[None, :] if soft_lab else 1.0)
    D = a * c - b * b
    def prim(tt):
        Q = a * tt ** 2 + 2 * b * tt + c
        sq = np.sqrt(Q)
        return (a * tt + b) / (D * sq), -(b * tt + c) / (D * sq)
    I0h, I1h = prim(thi[:, None]); I0l, I1l = prim(tlo[:, None])
    I0 = I0h - I0l; I1 = I1h - I1l
    K = qs * (1 - bs2) / (4 * np.pi * EPS0)                      # (S,)
    Eint = K[None, :, None] * (R0 * I0[..., None] + w * I1[..., None])   # integral of E dt, (M,S,3)
    # force on the test charge: q[(1 - bt.bs) E + bs (bt.E)]  (repulsive for like charges:
    # both charges are electrons, so use +QE with +qs)
    btbs = (bt[:, None, :] * bs[None, :, :]).sum(2)
    btE = (bt[:, None, :] * Eint).sum(2)
    F = (1 - btbs)[..., None] * Eint + bs[None, :, :] * btE[..., None]
    return QE * F.sum(1)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--ninj", type=int, default=250, help="macroparticles per gun step in the dumped run")
    ap.add_argument("--ipeak", type=float, default=0.96, help="gun peak current [A] (I_PEAK)")
    ap.add_argument("--dt-ps", type=float, default=1.0, help="tracker time step [ps]")
    ap.add_argument("--window", type=float, default=0.3333, help="half-length of the test path [m]")
    ap.add_argument("--ntest", type=int, default=2000, help="test particles sampled per pass")
    ap.add_argument("--nsrc", type=int, default=20000, help="source macroparticles sampled per pass")
    ap.add_argument("--soft", type=float, default=0.5e-3, help="softening length [m]")
    ap.add_argument("--soft-lab", action="store_true", help="softening soft**2 (1-b_s^2): soft transverse in the lab for every source (default: soft**2, i.e. gamma_s*soft transverse)")
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    files = sorted(glob.glob(f"{a.prefix}_p[0-9][0-9]_centre.bin"))
    if not files: sys.exit(f"no {a.prefix}_pNN_centre.bin files found")
    P = {}
    for fn in files:
        k = int(re.search(r"_p(\d\d)_centre", fn).group(1))
        rows, azim, trf = read_dump(fn)
        r0, v, g, trel = to_global(rows, azim, k, trf)
        P[k] = dict(rows=rows, azim=azim, r0=r0, v=v, g=g, trel=trel)
    trf = trf
    wsteps = int(trf / 6.0 / (a.dt_ps * 1e-12))
    qmac = a.ipeak * (trf / 6.0) / (a.ninj * wsteps)
    rng = np.random.default_rng(a.seed)
    print(f"passes {sorted(P)} | T_rf {trf*1e9:.4f} ns | {wsteps} steps per bunch | "
          f"macroparticle charge {qmac*1e15:.3f} fC | window +-{a.window*1e3:.0f} mm")

    src = {}
    for k, d in P.items():
        n = len(d["rows"]); m = min(a.nsrc, n)
        idx = rng.choice(n, m, replace=False)
        src[k] = (d["r0"][idx], d["v"][idx], np.full(m, qmac * n / m))

    out = {}
    print("\n pass  N_centre  KE[keV]  z_rms  zp_rms | dzp_rms  slope_z    dyp_rms  dE_rms | largest source")
    print("                          [mm]  [mrad]  | [mrad]   [mrad/mm]  [mrad]   [keV]  |")
    for k in sorted(P):
        d = P[k]; n = len(d["rows"]); m = min(a.ntest, n)
        it = rng.choice(n, m, replace=False)
        r0t, vt, gt, trel = d["r0"][it], d["v"][it], d["g"][it], d["trel"][it]
        speed = np.sqrt((vt ** 2).sum(1))
        tlo = trel - a.window / speed; thi = trel + a.window / speed
        dp_by = {}
        for j in sorted(P):
            if j == k: continue
            rs, vs, qs = src[j]; acc = np.zeros((m, 3))
            for s0 in range(0, len(rs), a.chunk):
                acc += impulse(r0t, vt, tlo, thi, rs[s0:s0 + a.chunk], vs[s0:s0 + a.chunk], qs[s0:s0 + a.chunk], a.soft, a.soft_lab)
            dp_by[j] = acc
        dp = sum(dp_by.values())
        p = gt * ME * speed
        vhat = vt / speed[:, None]
        yhat = np.cross(np.array([0.0, 0.0, 1.0]), vhat)
        dzp = dp[:, 2] / p; dyp = (dp * yhat).sum(1) / p
        dE = (vt * dp).sum(1) / QE / 1e3                          # keV
        zc = d["rows"][it, 2]; uz = d["rows"][it, 5]; ux = d["rows"][it, 3]
        zp = uz / ux
        slope = np.polyfit(zc - zc.mean(), dzp, 1)[0]           # rad per m
        KE = (gt - 1) * MC2_KEV
        contrib = {j: np.sqrt(np.mean((dp_by[j][:, 2] / p) ** 2)) for j in dp_by}
        jmax = max(contrib, key=contrib.get)
        print(f"  {k:3d}  {n:8d}  {KE.mean():7.0f}  {zc.std()*1e3:5.2f}  {zp.std()*1e3:6.2f}  | "
              f"{dzp.std()*1e3:6.3f}  {slope:+8.4f}  {dyp.std()*1e3:7.3f}  {dE.std():6.3f} | "
              f"pass {jmax} ({contrib[jmax]*1e3:.3f} mrad)")
        out[f"p{k:02d}_index"] = it; out[f"p{k:02d}_dzp"] = dzp; out[f"p{k:02d}_dyp"] = dyp
        out[f"p{k:02d}_dE_keV"] = dE
        for j in dp_by: out[f"p{k:02d}_from{j:02d}_dzp"] = dp_by[j][:, 2] / p
    np.savez(f"{a.prefix}_crossing.npz", **out)
    print(f"\nwritten: {a.prefix}_crossing.npz  (slope_z is d(dz')/dz; negative = focusing)")

if __name__ == "__main__":
    main()
