#!/usr/bin/env python3
"""fig_curved.py -- Fig. curved (Sec. VI B): the sleeve-curved effective field boundary.

  (a) local edge angle against offset from the orbit, M1 and M3-M9, entrance and exit
      (fint_m1.py --offsets output, <map>_edge_offsets.csv; u > 0 toward the bend centre).
      With --v3, the M3-M9 exit crossings of the reference orbits at the trim and at the final
      point (V3 part B) are marked on the exit curve.
  (b) optional, with --residual: curved-frame model against the corrected map, residual against
      radius (CSV with columns r_mm and one column per magnet family, from the magnet chat).

Usage:
  python3 fig_curved.py --m1 m1f_e5_5c_edge_offsets.csv --m39 m3fine_e9_0c_edge_offsets.csv --v3 v3_matrix.txt
"""
import argparse, csv, re
import numpy as np
import figlib as F
import matplotlib.pyplot as plt


def offsets(fn):
    d = {"entrance": [], "exit": []}
    for r in csv.DictReader(open(F.need(fn))):
        d[r["edge"]].append((float(r["u_mm"]), float(r["eps_loc_deg"])))
    return {k: np.array(sorted(v)) for k, v in d.items()}


def v3_exit(fn):
    """M3-M9 exit offsets (mm, + outside) at the trim and with the final errors, from V3 part B."""
    trim, fin = [], []
    for ln in open(F.need(fn)):
        m = re.match(r"^\s+M([3-9])\s+\|\s+([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)\s+\|\s+([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)", ln)
        if m:
            trim.append(float(m.group(4))); fin.append(float(m.group(7)))
    return np.array(trim), np.array(fin)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m1", default="m1f_e5_5c_edge_offsets.csv")
    ap.add_argument("--m39", default="m3fine_e9_0c_edge_offsets.csv")
    ap.add_argument("--v3", default=None); ap.add_argument("--residual", default=None)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    npan = 2 if a.residual else 1
    fig, axs = plt.subplots(1, npan, figsize=(F.COL2 if npan == 2 else F.COL1, 2.4), squeeze=False)
    ax = axs[0, 0]
    for fn, col, name in ((a.m1, F.C3, "M1"), (a.m39, F.C4, "M3–M9")):
        d = offsets(fn)
        ax.plot(d["entrance"][:, 0], d["entrance"][:, 1], "o-", color=col, ms=3, label=f"{name} entrance")
        ax.plot(d["exit"][:, 0], d["exit"][:, 1], "s--", color=col, mfc="white", ms=3, label=f"{name} exit")
        if a.v3 and name == "M3–M9":
            tr, fi = v3_exit(a.v3)
            for off, lab in ((tr, "trim"), (fi, "final")):
                u = -off                                    # V3: + outside; here u > 0 toward the centre
                ax.axvspan(u.min(), u.max(), color=F.C4, alpha=0.18 if lab == "trim" else 0.35, lw=0)
                xt = u.min() - 0.3 if lab == "trim" else u.max() + 0.3
                ax.text(xt, 0.97, f"M3–M9 exit,\n{lab}", transform=ax.get_xaxis_transform(),
                        ha="right" if lab == "trim" else "left", va="top", fontsize=5.5)
    ax.axvline(0, color=F.GREY, lw=0.4, ls=":")
    ax.set_xlabel("Offset from the sleeve axis, toward the bend centre (mm)")
    ax.set_ylabel("Local edge angle (deg)")
    ax.legend(loc="lower left", fontsize=6, handletextpad=0.3)
    F.panel_label(ax, "a" if npan == 2 else "", x=0.9) if npan == 2 else None
    if a.residual:
        ax = axs[0, 1]
        rows = list(csv.DictReader(open(F.need(a.residual))))
        keys = [k for k in rows[0] if k != "r_mm"]
        r = np.array([float(x["r_mm"]) for x in rows])
        for k, col in zip(keys, (F.OFF, F.C3, F.ON, F.C4)):
            ax.plot(r, [float(x[k]) for x in rows], "-", color=col, label=k)
        ax.set_xlabel("Radius from the orbit (mm)"); ax.set_ylabel("Model $-$ map (relative)")
        ax.legend(loc="best", fontsize=6)
        F.panel_label(ax, "b", x=0.9)
    F.save(fig, "fig_curved", a.out)


if __name__ == "__main__":
    main()
