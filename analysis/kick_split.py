#!/usr/bin/env python3
"""kick_split.py -- split the interpass kick at the cavity centre into a linear lens and a
non-linear remainder, pass by pass, from the tracker's centre-plane dumps.

The kick on each sampled particle is computed exactly as crossing_dump.py does it (same
functions, same sampling order, so the same --seed gives the same particles and the same
rms kicks). It is then decomposed in two ways, for the vertical kick dz' and the horizontal
kick dy' separately:

  whole bunch (headline)
      one least-squares fit  dz' = c + b_z (z - <z>) + b_y (y - <y>)  over all sampled
      particles of the pass:  lens = the b terms, remainder = the residual, mean = c.
  per time slice (definition of the lens)
      the same fit in each of --nslice equal-population slices of arrival time t, because
      the head and tail of a bunch meet different parts of the other bunches:
        centroid  = the slice constants (a kick that steers each slice as a whole),
        lens      = the slice b terms,
        remainder = what no slice-wise linear lens removes: the true non-linear part.
  The three per-slice parts are orthogonal, so their variances add to the total.

Focal length f = -1/b (b in rad/m); f < 0 is defocusing (kick grows with offset).

Inputs: <prefix>_pNN_centre.bin for every pass (dump=<prefix>), rows t, y, z, ux, uy, uz
(u = gamma v, m/s; x along the pass, z the cavity axis), header int32 n, int32 ncol,
float64 azimuth, float64 T_rf. Needs crossing_dump.py in the same folder as this script.

Outputs: a table per plane, <prefix>_kicksplit.csv, and <prefix>_kicksplit_coef.npz with
the per-slice coefficients (slice edges as t minus the bunch's median arrival time, so they
can be applied to another run).

Usage:  python3 kick_split.py --prefix prod_xon --ninj 3550
"""
import argparse, csv, glob, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crossing_dump as cd                      # read_dump, to_global, impulse, constants


def kicks(a):
    """crossing_dump.py's main loop, keeping the per-particle kicks and coordinates."""
    files = sorted(glob.glob(f"{a.prefix}_p[0-9][0-9]_centre.bin"))
    if not files:
        sys.exit(f"no {a.prefix}_pNN_centre.bin files found")
    P = {}
    for fn in files:
        k = int(re.search(r"_p(\d\d)_centre", fn).group(1))
        rows, azim, trf = cd.read_dump(fn)
        r0, v, g, trel = cd.to_global(rows, azim, k, trf)
        P[k] = dict(rows=rows, r0=r0, v=v, g=g, trel=trel)
    wsteps = int(trf / 6.0 / (a.dt_ps * 1e-12))
    qmac = a.ipeak * (trf / 6.0) / (a.ninj * wsteps)
    rng = np.random.default_rng(a.seed)
    print(f"passes {sorted(P)} | {wsteps} steps per bunch | macroparticle charge {qmac*1e15:.3f} fC"
          f" | window +-{a.window*1e3:.0f} mm | {a.ntest} test, {a.nsrc} source particles per pass")
    src = {}
    for k, d in P.items():                      # same order as crossing_dump.py
        n = len(d["rows"]); m = min(a.nsrc, n)
        idx = rng.choice(n, m, replace=False)
        src[k] = (d["r0"][idx], d["v"][idx], np.full(m, qmac * n / m))
    out = {}
    for k in sorted(P):
        d = P[k]; n = len(d["rows"]); m = min(a.ntest, n)
        it = rng.choice(n, m, replace=False)
        r0t, vt, gt, trel = d["r0"][it], d["v"][it], d["g"][it], d["trel"][it]
        speed = np.sqrt((vt ** 2).sum(1))
        tlo = trel - a.window / speed; thi = trel + a.window / speed
        dp = np.zeros((m, 3))
        for j in sorted(P):
            if j == k:
                continue
            rs, vs, qs = src[j]
            for t0 in range(0, m, a.tchunk):                     # bound the memory per call
                sl = slice(t0, t0 + a.tchunk)
                for s0 in range(0, len(rs), a.chunk):
                    dp[sl] += cd.impulse(r0t[sl], vt[sl], tlo[sl], thi[sl], rs[s0:s0 + a.chunk],
                                         vs[s0:s0 + a.chunk], qs[s0:s0 + a.chunk], a.soft, a.soft_lab)
        p = gt * cd.ME * speed
        vhat = vt / speed[:, None]
        yhat = np.cross(np.array([0.0, 0.0, 1.0]), vhat)
        rows = d["rows"][it]
        out[k] = dict(dzp=dp[:, 2] / p, dyp=(dp * yhat).sum(1) / p,
                      t=rows[:, 0], y=rows[:, 1], z=rows[:, 2],
                      yp=rows[:, 4] / rows[:, 3], zp=rows[:, 5] / rows[:, 3],
                      KE=(gt - 1) * cd.MC2_KEV)
        print(f"  pass {k:2d}: {m} particles, dz' rms {out[k]['dzp'].std()*1e3:.3f} mrad, "
              f"dy' rms {out[k]['dyp'].std()*1e3:.3f} mrad", flush=True)
    return out


def fit(kick, u, w):
    """kick = c + b_u (u - <u>) + b_w (w - <w>); returns c, b_u, b_w, lens part, residual"""
    X = np.column_stack([np.ones_like(u), u - u.mean(), w - w.mean()])
    coef, *_ = np.linalg.lstsq(X, kick, rcond=None)
    lens = X[:, 1:] @ coef[1:]
    return coef[0], coef[1], coef[2], lens, kick - coef[0] - lens


def split(kick, u, w, t, nslice):
    """whole-bunch and per-slice decompositions of one kick component (u = own plane)"""
    c, bu, bw, lens, rem = fit(kick, u, w)
    whole = dict(mean=c, b=bu, b_cross=bw, lens=lens.std(), rem=rem.std())
    edges = np.quantile(t, np.linspace(0.0, 1.0, nslice + 1))
    lab = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, nslice - 1)
    cen = np.zeros_like(kick); lns = np.zeros_like(kick); res = np.zeros_like(kick)
    coefs = np.zeros((nslice, 3)); centres = np.zeros((nslice, 2))
    for s in range(nslice):
        i = lab == s
        if i.sum() < 4:
            coefs[s] = np.nan; continue
        cs, bus, bws, ls, rs = fit(kick[i], u[i], w[i])
        cen[i] = cs; lns[i] = ls; res[i] = rs
        coefs[s] = (cs, bus, bws); centres[s] = (u[i].mean(), w[i].mean())
    good = np.isfinite(coefs[:, 1])
    sliced = dict(cen=(cen - kick.mean()).std(), lens=lns.std(), rem=res.std(),
                  bmin=np.nanmin(coefs[good, 1]), bmax=np.nanmax(coefs[good, 1]))
    return whole, sliced, edges, coefs, centres


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True, help="dump prefix, e.g. prod_xon")
    ap.add_argument("--ninj", type=int, required=True, help="macroparticles per gun step of the dumped run")
    ap.add_argument("--ipeak", type=float, default=0.96, help="gun peak current of the dumped run [A]")
    ap.add_argument("--dt-ps", type=float, default=1.0, help="tracker time step [ps]")
    ap.add_argument("--window", type=float, default=0.3333, help="half-length of the test path [m]")
    ap.add_argument("--ntest", type=int, default=5000, help="test particles per pass")
    ap.add_argument("--nsrc", type=int, default=5000, help="source particles per pass (the tracker uses 5000)")
    ap.add_argument("--soft", type=float, default=0.5e-3, help="softening length [m]")
    ap.add_argument("--soft-lab", action="store_true", help="softening soft**2 (1-b_s^2): soft transverse in the lab for every source (default: soft**2, i.e. gamma_s*soft transverse)")
    ap.add_argument("--nslice", type=int, default=10, help="equal-population time slices")
    ap.add_argument("--chunk", type=int, default=2000, help="sources per impulse call")
    ap.add_argument("--tchunk", type=int, default=1000, help="test particles per impulse call")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    K = kicks(a)
    table = []; coefnpz = {}
    for k in sorted(K):
        d = K[k]
        tmed = np.median(d["t"])
        row = dict(pass_=k, n=len(d["t"]), KE_keV=d["KE"].mean(),
                   zp_rms_mrad=d["zp"].std() * 1e3, yp_rms_mrad=d["yp"].std() * 1e3)
        for plane, kick, u, w in (("z", d["dzp"], d["z"], d["y"]), ("y", d["dyp"], d["y"], d["z"])):
            wh, sl, edges, coefs, centres = split(kick, u, w, d["t"], a.nslice)
            row.update({f"{plane}_kick_rms": kick.std() * 1e3, f"{plane}_mean": wh["mean"] * 1e3,
                        f"{plane}_whole_lens": wh["lens"] * 1e3, f"{plane}_whole_rem": wh["rem"] * 1e3,
                        f"{plane}_slope_mrad_per_mm": wh["b"], f"{plane}_f_m": -1.0 / wh["b"] if wh["b"] else np.inf,
                        f"{plane}_slice_centroid": sl["cen"] * 1e3, f"{plane}_slice_lens": sl["lens"] * 1e3,
                        f"{plane}_slice_rem": sl["rem"] * 1e3,
                        f"{plane}_slice_slope_min": sl["bmin"], f"{plane}_slice_slope_max": sl["bmax"]})
            coefnpz[f"p{k:02d}_{plane}_edges_rel_s"] = edges - tmed
            coefnpz[f"p{k:02d}_{plane}_coef"] = coefs          # per slice: c [rad], b_own [rad/m], b_cross [rad/m]
            coefnpz[f"p{k:02d}_{plane}_centres_m"] = centres    # per slice: <own>, <cross> [m]
        table.append(row)

    for plane, name in (("z", "VERTICAL (dz', z = cavity axis)"), ("y", "HORIZONTAL (dy')")):
        own = "zp" if plane == "z" else "yp"
        print(f"\n{name}  [mrad; slope in mrad/mm; f in m, negative = defocusing]")
        print(" pass   KE[keV]  div    kick | whole: lens   rem   slope      f | slices: centroid  lens   rem   slope range")
        for r in table:
            print(f"  {r['pass_']:3d}  {r['KE_keV']:7.0f}  {r[own+'_rms_mrad']:5.2f}  {r[plane+'_kick_rms']:6.3f} |"
                  f"  {r[plane+'_whole_lens']:6.3f} {r[plane+'_whole_rem']:6.3f} {r[plane+'_slope_mrad_per_mm']:+7.4f}"
                  f" {r[plane+'_f_m']:+7.2f} |  {r[plane+'_slice_centroid']:6.3f}  {r[plane+'_slice_lens']:6.3f}"
                  f" {r[plane+'_slice_rem']:6.3f}  {r[plane+'_slice_slope_min']:+.4f} .. {r[plane+'_slice_slope_max']:+.4f}")
    fcsv = f"{a.prefix}_kicksplit.csv"
    with open(fcsv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0].keys())); wr.writeheader(); wr.writerows(table)
    np.savez(f"{a.prefix}_kicksplit_coef.npz", **coefnpz)
    print(f"\nwritten: {fcsv}, {a.prefix}_kicksplit_coef.npz"
          f"\nCheck: whole lens^2 + whole rem^2 = kick^2 (mean ~0); slice centroid^2 + lens^2 + rem^2 = kick^2.")


if __name__ == "__main__":
    main()
