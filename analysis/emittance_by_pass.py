#!/usr/bin/env python3
"""emittance_by_pass.py -- beam size, energy and normalised emittance at every pass, from the
tracker's centre-plane and exit-plane dumps, for one or more runs (e.g. crossing on and off).

Per pass and plane it reports the surviving count (and its fraction of the gun particles),
mean and rms kinetic energy, rms sizes, and normalised rms emittances:
    eps_n = sqrt(<dy^2><dpy^2> - <dy dpy>^2),  py = p_y/(m c)
  * horizontal (y, in the bend plane) twice: as is, and betatron only, with the dispersion
    removed through the correlation with delta = p/<p> - 1 (as the tracker's own table does);
  * vertical (z, the cavity axis) as is.
Losses trim the tails, so each emittance is also given for the 90 % core: the particles with
the smallest single-particle action in the full beam's rms ellipse (--core sets the fraction).

Dump formats (header int32 n, int32 ncol=6, float64 azimuth, float64 T_rf, then n rows):
  centre: t [s], y [m], z [m], ux, uy, uz [m/s], u = gamma v, pass frame (x along the pass)
  exit:   KE [keV], y [m], y' [rad], z [m], z' [rad], t [s]; angles are v_perp/v_x
Files: <prefix>_pNN_centre.bin and <prefix>_pNN_exit.bin.

Usage:  python3 emittance_by_pass.py --prefix prod_xon prod_xoff --ninj 3550
Output: tables, <first prefix>_emittance.csv, and an on/off ratio table when two prefixes are given.
"""
import argparse, csv, glob, re, sys
import numpy as np

C = 299792458.0
MC2 = 510.99895                                      # keV


def read_dump(fn):
    with open(fn, "rb") as f:
        n, ncol = np.fromfile(f, dtype=np.int32, count=2)
        azim, trf = np.fromfile(f, dtype=np.float64, count=2)
        rows = np.fromfile(f, dtype=np.float64, count=int(n) * int(ncol)).reshape(int(n), int(ncol))
    return rows, float(trf)


def phase_vars(rows, plane):
    """-> y, py, z, pz, p (all p in units of m c), KE [keV]"""
    if plane == "centre":
        t, y, z, ux, uy, uz = rows.T
        py, pz = uy / C, uz / C
        p = np.sqrt(ux ** 2 + uy ** 2 + uz ** 2) / C
        KE = (np.sqrt(1.0 + p ** 2) - 1.0) * MC2
    else:
        KE, y, yp, z, zp, t = rows.T
        g = 1.0 + KE / MC2
        p = np.sqrt(g ** 2 - 1.0)                    # beta gamma
        norm = np.sqrt(1.0 + yp ** 2 + zp ** 2)      # v_perp/v_x -> v_perp/|v|
        py, pz = p * yp / norm, p * zp / norm
    return y, py, z, pz, p, KE


def emit(u, pu):
    du, dp = u - u.mean(), pu - pu.mean()
    s11, s12, s22 = (du * du).mean(), (du * dp).mean(), (dp * dp).mean()
    return np.sqrt(max(s11 * s22 - s12 * s12, 0.0)), s11, s12, s22, du, dp


def core_emit(u, pu, frac):
    e, s11, s12, s22, du, dp = emit(u, pu)
    if e <= 0 or frac >= 1.0:
        return e
    beta, alpha, gamma = s11 / e, -s12 / e, s22 / e
    J = 0.5 * (gamma * du ** 2 + 2 * alpha * du * dp + beta * dp ** 2)
    keep = J <= np.quantile(J, frac)
    return emit(u[keep], pu[keep])[0]


def stats(rows, plane, frac):
    y, py, z, pz, p, KE = phase_vars(rows, plane)
    d = p / p.mean() - 1.0
    dd = (d * d).mean()
    if dd > 0:                                       # betatron part of the horizontal plane
        yb = y - y.mean() - ((y - y.mean()) * d).mean() / dd * d
        pyb = py - py.mean() - ((py - py.mean()) * d).mean() / dd * d
    else:
        yb, pyb = y - y.mean(), py - py.mean()
    return dict(n=len(y), KE=KE.mean(), dKE=KE.std(), y_rms=y.std() * 1e3, z_rms=z.std() * 1e3,
                eyn=emit(y, py)[0] * 1e6, eyn_beta=emit(yb, pyb)[0] * 1e6, ezn=emit(z, pz)[0] * 1e6,
                eyn_beta_core=core_emit(yb, pyb, frac) * 1e6, ezn_core=core_emit(z, pz, frac) * 1e6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", nargs="+", required=True, help="dump prefixes, e.g. prod_xon prod_xoff")
    ap.add_argument("--ninj", type=int, default=0, help="macroparticles per gun step (for the fraction of gun particles)")
    ap.add_argument("--dt-ps", type=float, default=1.0, help="tracker time step [ps]")
    ap.add_argument("--core", type=float, default=0.90, help="core fraction for the core emittance")
    a = ap.parse_args()

    allrows = []; byrun = {}
    for pre in a.prefix:
        for plane in ("centre", "exit"):
            files = sorted(glob.glob(f"{pre}_p[0-9][0-9]_{plane}.bin"))
            if not files:
                print(f"[{pre}] no {plane} dumps"); continue
            print(f"\n{pre} -- {plane} plane   (emittances in mm.mrad, normalised; core = {a.core:.0%})")
            print(" pass       N   of gun  KE[keV] dKE[keV] y_rms z_rms[mm] | eps_y  eps_y,beta  eps_z | core: eps_y,beta  eps_z")
            for fn in files:
                k = int(re.search(r"_p(\d\d)_", fn).group(1))
                rows, trf = read_dump(fn)
                if len(rows) < 10:
                    print(f"  {k:3d}  too few particles ({len(rows)})"); continue
                s = stats(rows, plane, a.core)
                ntot = a.ninj * int(trf / 6.0 / (a.dt_ps * 1e-12)) if a.ninj else 0
                s["frac"] = 100.0 * s["n"] / ntot if ntot else float("nan")
                print(f"  {k:3d} {s['n']:8d} {s['frac']:7.2f}% {s['KE']:8.1f} {s['dKE']:7.1f} {s['y_rms']:6.2f} {s['z_rms']:6.2f}"
                      f"     | {s['eyn']:6.2f}  {s['eyn_beta']:6.2f}  {s['ezn']:6.2f} |  {s['eyn_beta_core']:6.2f}  {s['ezn_core']:6.2f}")
                rec = dict(prefix=pre, plane=plane, pass_=k, **s)
                allrows.append(rec); byrun[(pre, plane, k)] = s
    if not allrows:
        sys.exit("no dumps found")
    out = f"{a.prefix[0]}_emittance.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0].keys())); w.writeheader(); w.writerows(allrows)
    if len(a.prefix) >= 2:
        A, B = a.prefix[0], a.prefix[1]
        for plane in ("centre", "exit"):
            ks = sorted(k for (p, pl, k) in byrun if p == A and pl == plane and (B, plane, k) in byrun)
            if not ks:
                continue
            print(f"\nratio {A} / {B} -- {plane} plane")
            print(" pass   eps_y,beta  eps_z | core: eps_y,beta  eps_z | survivors")
            for k in ks:
                x, y = byrun[(A, plane, k)], byrun[(B, plane, k)]
                r = lambda q: x[q] / y[q] if y[q] else float("nan")
                print(f"  {k:3d}    {r('eyn_beta'):6.3f}  {r('ezn'):6.3f} |      {r('eyn_beta_core'):6.3f}  {r('ezn_core'):6.3f} |"
                      f" {x['n']/y['n']:6.3f}")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
