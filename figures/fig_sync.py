#!/usr/bin/env python3
"""fig_sync.py -- Fig. sync (Sec. IV A): return-path synchronisation per magnet, from one production log.

  (a) drift from the outer wall to the pole: the analytic closure against the drift used. In a frozen
      machine (the log has a [mfreeze] line, as at the final operating point) the used drift is the
      saved one, from the nominal run's real-transit closure, not a closure on this beam; the legend
      says which.
  (b) reference transit through the real field against the analytic 2d + rho*theta path
  (c) residual slip of the bunch centroid at the next cavity centre

Usage:
  python3 fig_sync.py --log "scan_prodf_xon__phi=248.5.log"
"""
import argparse, re
import numpy as np
import figlib as F
import matplotlib.pyplot as plt

RE_PATH = re.compile(r"\[dbg-path\] mag (\d+): ref_transit=([\d.]+) ns\s+ext_transit=([\d.]+) ns\s+ratio=([\d.]+)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    S = F.summary(a.log)
    frozen = "[mfreeze]" in F.read(a.log)
    used = "used: saved from the nominal\nrun's real-transit closure" if frozen else "used: real-transit closure"
    print(f"  {'frozen machine: used drift = saved nominal closure' if frozen else 'closed on this beam'}")
    st = [s for s in S["stages"] if s["k"] >= 2]
    mag = np.array([s["k"] - 1 for s in st])
    ratio = {}
    for ln in F.read(a.log).splitlines():
        m = RE_PATH.search(ln)
        if m:
            ratio[int(m.group(1)) + 1] = float(m.group(4))
    fig, axs = plt.subplots(3, 1, figsize=(F.COL1, 3.6), sharex=True)
    fig.subplots_adjust(hspace=0.1)
    ax = axs[0]
    ax.plot(mag, [s["d_an"] for s in st], "o--", color=F.GREY, mfc="white", label="analytic closure")
    ax.plot(mag, [s["d_used"] for s in st], "o-", color=F.ON, label=used)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.55 * (hi - lo))   # legend above the curves
    ax.set_ylabel("Drift (mm)"); ax.legend(loc="upper right", fontsize=6, handletextpad=0.3)
    F.panel_label(ax, "a", x=0.03)
    ax = axs[1]
    ax.plot(sorted(ratio), [ratio[k] for k in sorted(ratio)], "s-", color=F.ON)
    ax.set_ylabel("Transit, real / analytic")
    F.panel_label(ax, "b", x=0.92)
    ax = axs[2]
    ax.axhline(0, color=F.REF, lw=0.5)
    ax.plot(mag, [s["slip"] for s in st], "D-", color=F.ON, ms=3)
    ax.set_ylabel("Residual slip (deg)")
    ax.set_xticks(range(1, 10)); ax.set_xticklabels([f"M{k}" for k in range(1, 10)])
    ax.set_xlabel("Magnet")
    F.panel_label(ax, "c", x=0.9, y=0.18)
    F.save(fig, "fig_sync", a.out)


if __name__ == "__main__":
    main()
