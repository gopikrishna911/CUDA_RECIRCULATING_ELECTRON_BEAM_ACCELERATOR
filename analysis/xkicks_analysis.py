#!/usr/bin/env python3
"""xkicks_analysis.py -- the paper's kick numbers from the tracker's own xmode=2 (or 1) field, per source pass.

Reads the xkicks output (<kicks>_pKK.bin: the change of u = gamma v on every step-th centre record of pass K
from the bunch of each other pass separately, computed by the tracker's xmode code) and the run's centre
dumps (<prefix>_pKK_centre.bin, for the coordinates of the same records), and writes what crossing_dump.py
and kick_split.py write for the point-charge kick, with the same names, columns and definitions:

  table (as crossing_dump.py): pass, N_centre, KE, z_rms, zp_rms | rms dz', slope d(dz')/dz, rms dy',
        rms energy kick | largest source;  then the mean kicks per pass;
  --log: the rms kicks the run applied (its "[xsrc] pass k: ... particles kicked" lines) beside the
        recalculated ones;
  <prefix>_crossing.npz: p<k>_dzp, p<k>_dyp, p<k>_dE (keV) and p<k>_from<j>_dzp, p<k>_from<j>_dyp, as
        crossing_dump.py, so persource_numbers.py and the persource figure cell read it unchanged;
  lens split (as kick_split.py): whole-bunch fit dz' = c + b_z (z - <z>) + b_y (y - <y>) and the same fit in
        --nslice equal-population slices of arrival time, for dz' and dy'; tables and
        <prefix>_kicksplit.csv, <prefix>_kicksplit_coef.npz with kick_split.py's columns.

dz' = du_z/|u|, dy' = du_y/|u| (pass frame, |u| before the kick); energy kick = m c^2 (gamma' - gamma).
Usage (in the folder with the dumps):
  python3 xkicks_analysis.py --prefix prodx2_xon --kicks prodx2_xon_x2k --log "scan_prodx2_xon__phi=251.5.log"
"""
import argparse, csv, re
import numpy as np

C = 299792458.0; MC2_KEV = 510.99895


def read_kicks(fn):
    with open(fn, "rb") as f:
        m, ns, step, xmode = (int(v) for v in np.fromfile(f, np.int32, 4))
        src = [int(v) for v in np.fromfile(f, np.int32, ns)]
        du = np.fromfile(f, np.float64, ns * m * 3).reshape(ns, m, 3)
    return src, step, xmode, du


def read_rows(fn, step, m):
    with open(fn, "rb") as f:
        n, nc = (int(v) for v in np.fromfile(f, np.int32, 2))
    rows = np.memmap(fn, dtype=np.float64, mode="r", offset=24, shape=(n, nc))
    r = np.asarray(rows[::step])
    assert len(r) == m, f"{fn}: {len(r)} rows at step {step}, the kick file has {m}"
    return n, r


def fit(kick, u, w):
    X = np.column_stack([np.ones_like(u), u - u.mean(), w - w.mean()])
    coef, *_ = np.linalg.lstsq(X, kick, rcond=None)
    lens = X[:, 1:] @ coef[1:]
    return coef[0], coef[1], coef[2], lens, kick - coef[0] - lens


def split(kick, u, w, t, nslice):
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


def applied_from_log(fn):
    out = {}
    pat = re.compile(r"\[xsrc\] pass (\d+): (\d+) particles kicked by .* rms dz' ([0-9.]+) mrad, dy' ([0-9.]+) mrad")
    for line in open(fn, errors="replace"):
        mm = pat.search(line)
        if mm:
            out[int(mm.group(1))] = (float(mm.group(3)), float(mm.group(4)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True, help="dump prefix of the run, e.g. prodx2_xon")
    ap.add_argument("--kicks", required=True, help="xkicks output prefix, e.g. prodx2_xon_x2k")
    ap.add_argument("--log", default=None, help="the run's log, for the applied rms kicks")
    ap.add_argument("--nslice", type=int, default=10)
    a = ap.parse_args()

    D = {}
    for k in range(1, 11):
        try:
            src, step, xmode, du = read_kicks(f"{a.kicks}_p{k:02d}.bin")
        except FileNotFoundError:
            continue
        n, r = read_rows(f"{a.prefix}_p{k:02d}_centre.bin", step, du.shape[1])
        u = r[:, 3:6]; um = np.sqrt((u ** 2).sum(1)); g = np.sqrt(1 + um ** 2 / C ** 2)
        tot = du.sum(0)
        g1 = np.sqrt(1 + ((u + tot) ** 2).sum(1) / C ** 2)
        D[k] = dict(src=src, step=step, n=n, du=du, r=r, um=um,
                    dzp=tot[:, 2] / um, dyp=tot[:, 1] / um, dE=(g1 - g) * MC2_KEV,
                    t=r[:, 0], y=r[:, 1], z=r[:, 2], yp=r[:, 4] / r[:, 3], zp=r[:, 5] / r[:, 3], KE=(g - 1) * MC2_KEV,
                    xmode=xmode)
    if not D:
        raise SystemExit(f"no {a.kicks}_pNN.bin files found")
    xm = D[min(D)]["xmode"]
    print(f"{a.prefix}: kicks from {a.kicks}_pNN.bin (xmode={xm}, the tracker's own field code), "
          f"every {D[min(D)]['step']}th centre record as a test particle")
    print("\n pass  N_centre  N_test  KE[keV]  z_rms  zp_rms | dzp_rms  slope_z    dyp_rms  dE_rms | largest source")
    print("                                  [mm]  [mrad]  | [mrad]   [mrad/mm]  [mrad]   [keV]  |")
    npz = {"field_model": np.array("poisson" if xm == 2 else "gaussian")}
    for k, d in sorted(D.items()):
        per = np.array([np.sqrt(np.mean((d["du"][s, :, 2] / d["um"]) ** 2)) for s in range(len(d["src"]))])
        big = int(per.argmax())
        _, bz, _, _, _ = fit(d["dzp"], d["z"], d["y"])
        print(f"  {k:3d}  {d['n']:8d}  {len(d['t']):6d}  {d['KE'].mean():7.0f}  {d['z'].std()*1e3:5.2f}  {d['zp'].std()*1e3:6.2f}"
              f"  |  {d['dzp'].std()*1e3:5.3f}  {bz:+8.4f}    {d['dyp'].std()*1e3:5.3f}  {d['dE'].std():6.3f} |"
              f" pass {d['src'][big]} ({per[big]*1e3:.3f} mrad)")
        npz[f"p{k:02d}_dzp"] = d["dzp"]; npz[f"p{k:02d}_dyp"] = d["dyp"]; npz[f"p{k:02d}_dE"] = d["dE"]
        for s, j in enumerate(d["src"]):
            npz[f"p{k:02d}_from{j:02d}_dzp"] = d["du"][s, :, 2] / d["um"]
            npz[f"p{k:02d}_from{j:02d}_dyp"] = d["du"][s, :, 1] / d["um"]
    np.savez(f"{a.prefix}_crossing.npz", **npz)
    print("\nmean kicks (mrad): pass, vertical dz', horizontal dy'")
    for k, d in sorted(D.items()):
        print(f"  {k:2d}  {d['dzp'].mean()*1e3:+.3f}  {d['dyp'].mean()*1e3:+.3f}")
    if a.log:
        A = applied_from_log(a.log)
        print(f"\napplied in the run ({a.log}) against recalculated from its own dumps, rms in mrad")
        print(" pass   dz' applied  recalculated  ratio-1 |  dy' applied  recalculated  ratio-1")
        for k, d in sorted(D.items()):
            if k in A:
                rz, ry = d["dzp"].std() * 1e3, d["dyp"].std() * 1e3
                print(f"  {k:3d}    {A[k][0]:7.3f}     {rz:7.3f}     {100*(rz/A[k][0]-1):+5.1f}% |"
                      f"    {A[k][1]:7.3f}     {ry:7.3f}     {100*(ry/A[k][1]-1):+5.1f}%")

    table = []; coefnpz = {}
    for k, d in sorted(D.items()):
        tmed = np.median(d["t"])
        row = dict(pass_=k, n=len(d["t"]), KE_keV=d["KE"].mean(), zp_rms_mrad=d["zp"].std() * 1e3, yp_rms_mrad=d["yp"].std() * 1e3)
        for plane, kick, u, w in (("z", d["dzp"], d["z"], d["y"]), ("y", d["dyp"], d["y"], d["z"])):
            wh, sl, edges, coefs, centres = split(kick, u, w, d["t"], a.nslice)
            row.update({f"{plane}_kick_rms": kick.std() * 1e3, f"{plane}_mean": wh["mean"] * 1e3,
                        f"{plane}_whole_lens": wh["lens"] * 1e3, f"{plane}_whole_rem": wh["rem"] * 1e3,
                        f"{plane}_slope_mrad_per_mm": wh["b"], f"{plane}_f_m": -1.0 / wh["b"] if wh["b"] else np.inf,
                        f"{plane}_slice_centroid": sl["cen"] * 1e3, f"{plane}_slice_lens": sl["lens"] * 1e3,
                        f"{plane}_slice_rem": sl["rem"] * 1e3,
                        f"{plane}_slice_slope_min": sl["bmin"], f"{plane}_slice_slope_max": sl["bmax"]})
            coefnpz[f"p{k:02d}_{plane}_edges_rel_s"] = edges - tmed
            coefnpz[f"p{k:02d}_{plane}_coef"] = coefs
            coefnpz[f"p{k:02d}_{plane}_centres_m"] = centres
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
    with open(f"{a.prefix}_kicksplit.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0].keys())); wr.writeheader(); wr.writerows(table)
    np.savez(f"{a.prefix}_kicksplit_coef.npz", **coefnpz)
    print(f"\nwritten: {a.prefix}_crossing.npz, {a.prefix}_kicksplit.csv, {a.prefix}_kicksplit_coef.npz")


if __name__ == "__main__":
    main()
