#!/usr/bin/env python3
"""fig_solenoid.py -- Fig. solenoid (Sec. VII A): injector focusing with the interaction iterated at each
point (built machine, re-closed, 248.5 deg, quarter resolution).

  (a) transmission against solenoid excitation, with a parabola through the three highest points and
      the excitations where it has lost one point
  (b) transmission against gun emittance at 2375 A-turns

Crossing-on points come from their rounds by the paper's rule; every value used is printed.

Usage (in the run folder):
  python3 fig_solenoid.py
"""
import argparse
import numpy as np
import figlib as F
import matplotlib.pyplot as plt

NI = "2175:i2n2175,2275:xn2275,2375:x248,2475:i2n2475"
EMIT = "5:i3e5,10:x248,20:i3e20"


def scan(spec, folder, name):
    out = []
    for x, tags in F.pairs(spec):
        p = F.point(tags, folder)
        out.append((x, p["final"]))
        print(f"  {name} {x:g}: {F.describe(p)}")
    return np.array(sorted(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ni", default=NI); ap.add_argument("--emit", default=EMIT)
    ap.add_argument("--op", type=float, default=2375, help="operating excitation (A-turns)")
    ap.add_argument("--folder", default="."); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    ni = scan(a.ni, a.folder, "NI"); em = scan(a.emit, a.folder, "emittance")
    top = ni[np.argsort(ni[:, 1])[-3:]]
    c = np.polyfit(top[:, 0], top[:, 1], 2)
    xp = -c[1] / (2 * c[0]); yp = np.polyval(c, xp)
    r = np.roots([c[0], c[1], c[2] - (yp - 1.0)])
    lo, hi = sorted(r.real)
    print(f"  parabola through {', '.join(f'{x:g}' for x in top[:, 0])}: peak {yp:.2f} % at {xp:.0f} A-turns; "
          f"one point lost at {lo:.0f} and {hi:.0f} A-turns: {lo - xp:+.0f} / {hi - xp:+.0f} from the peak, "
          f"{lo - a.op:+.0f} / {hi - a.op:+.0f} from {a.op:g}")
    fig, axs = plt.subplots(1, 2, figsize=(F.COL1, 1.9), sharey=True, gridspec_kw=dict(width_ratios=[1.6, 1]))
    fig.subplots_adjust(wspace=0.08)
    ax = axs[0]
    xx = np.linspace(min(lo, top[:, 0].min()), max(hi, top[:, 0].max()), 200)
    ax.plot(xx, np.polyval(c, xx), "-", color=F.GREY, lw=0.6)
    ax.plot(ni[:, 0], ni[:, 1], "o", color=F.ON, ms=3.5)
    ax.axvline(a.op, color=F.GREY, lw=0.4, ls=":")
    ax.plot([lo, hi], [yp - 1, yp - 1], "|", color=F.GREY, ms=6)
    ax.annotate("", xy=(lo, yp - 1), xytext=(hi, yp - 1), arrowprops=dict(arrowstyle="<->", lw=0.5, color=F.GREY))
    ax.text(xp, yp - 1.15, "one point", ha="center", va="top", fontsize=5.5, color=F.GREY)
    ax.set_xlabel("Solenoid (A-turns)"); ax.set_ylabel("Transmission (%)")
    F.panel_label(ax, "a", x=0.04)
    ax = axs[1]
    ax.plot(em[:, 0], em[:, 1], "o-", color=F.ON, ms=3.5, lw=0.9)
    ax.set_xscale("log", base=2); ax.set_xticks([5, 10, 20]); ax.set_xticklabels(["5", "10", "20"])
    ax.set_xlim(4, 25)
    ax.set_xlabel("Emittance (mm mrad)")
    F.panel_label(ax, "b", x=0.06)
    F.save(fig, "fig_solenoid", a.out)


if __name__ == "__main__":
    main()
