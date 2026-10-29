#!/usr/bin/env python3
"""fig_emittance.py -- Fig. emittance (Sec. IV D): normalised emittances and rms sizes at every magnet
entrance and exit, with and without the interaction, from the SIGMA lines of the production pair.

  (a) horizontal betatron emittance (dispersion removed)   (b) vertical emittance
  (c) horizontal rms size                                    (d) vertical rms size
Each magnet contributes its entrance (left) and exit (right) point; the segment across a magnet is
the magnet, the segment between magnets is the cavity pass.

Usage:
  python3 fig_emittance.py --on "scan_prodf_xon__phi=248.5.log" --off "scan_prodf_xoff__phi=248.5.log"
"""
import argparse
import numpy as np
import figlib as F
import matplotlib.pyplot as plt


def series(log, key):
    sg = F.sigma_lines(log)
    xs, ys = [], []
    for k in range(1, 10):
        for where, dx in (("entrance", -0.18), ("exit", 0.18)):
            d = sg.get((f"M{k}", where))
            if d is not None:
                xs.append(k + dx); ys.append(d[key])
    return np.array(xs), np.array(ys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--on", required=True); ap.add_argument("--off", required=True)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    fig, axs = plt.subplots(2, 2, figsize=(F.COL1, 3.3), sharex=True)
    fig.subplots_adjust(wspace=0.42, hspace=0.12)
    spec = [("eyn", "$\\varepsilon_{y,n}$ betatron (mm mrad)", 1.0, "a"),
            ("ezn", "$\\varepsilon_{z,n}$ (mm mrad)", 1.0, "b"),
            ("y_rms", "$\\sigma_y$ (mm)", 1e3, "c"), ("z_rms", "$\\sigma_z$ (mm)", 1e3, "d")]
    for ax, (key, lab, sc, pl) in zip(axs.flat, spec):
        for log, col, mk, name in ((a.on, F.ON, "o", "with interaction"), (a.off, F.OFF, "s", "without")):
            x, y = series(log, key)
            ax.plot(x, y * sc, "-", color=col, lw=0.9)
            ax.plot(x[0::2], y[0::2] * sc, mk, color=col, ms=2.8, label=name)          # entrances filled
            ax.plot(x[1::2], y[1::2] * sc, mk, mfc="white", mec=col, ms=2.8, mew=0.7)  # exits open
        ax.set_ylabel(lab); ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        ax.set_xticks(range(1, 10))
        F.panel_label(ax, pl, x=0.04)
    axs[0, 0].legend(loc="lower right", fontsize=6, handletextpad=0.3)
    axs[0, 1].text(0.96, 0.05, "filled: entrance\nopen: exit", transform=axs[0, 1].transAxes, ha="right",
                   va="bottom", fontsize=6)
    for ax in axs[1]:
        ax.set_xlabel("Magnet M$k$")
    F.save(fig, "fig_emittance", a.out)


if __name__ == "__main__":
    main()
