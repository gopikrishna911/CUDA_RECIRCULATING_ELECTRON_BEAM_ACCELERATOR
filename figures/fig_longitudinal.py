#!/usr/bin/env python3
"""fig_longitudinal.py -- Fig. longitudinal (Sec. IV B): longitudinal phase space at the M1, M2, M5 and
M9 entrances, from the exit-plane dumps of passes 1, 2, 5 and 9 (rows KE [keV], y, y', z, z', t [s]).

Phase is the arrival time at the exit plane relative to the bunch mean, in degrees of RF
(360 deg x dt / T_rf, T_rf from the dump header); energy relative to the bunch mean. Density of the
continuous-operation run in a log scale; with --off, the single-bunch run's 1 % and 10 % contours.

Usage:
  python3 fig_longitudinal.py --on prodf_xon [--off prodf_xoff] --passes 1,2,5,9
"""
import argparse
import numpy as np
import figlib as F
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.ndimage import gaussian_filter


def phase_space(prefix, p):
    rows, az, trf = F.read_dump(f"{prefix}_p{p:02d}_exit.bin")
    E = rows[:, 0]; t = rows[:, 5]
    dphi = 360.0 * (t - t.mean()) / trf
    return dphi, E - E.mean(), E.mean(), E.std(), dphi.std()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--on", required=True, help="dump prefix, interaction on")
    ap.add_argument("--off", default=None, help="dump prefix, interaction off (contours)")
    ap.add_argument("--passes", default="1,2,5,9"); ap.add_argument("--out", default=".")
    ap.add_argument("--bins", type=int, default=160)
    a = ap.parse_args()
    F.style()
    ps = [int(v) for v in a.passes.split(",")]
    fig, axs = plt.subplots(1, len(ps), figsize=(F.COL2, 1.95), sharey=False)
    fig.subplots_adjust(wspace=0.38)
    for ax, p, pl in zip(axs, ps, "abcdefgh"):
        x, y, Em, Es, Ps = phase_space(a.on, p)
        xr = np.percentile(x, [0.1, 99.9]); yr = np.percentile(y, [0.1, 99.9])
        padx, pady = 0.1 * (xr[1] - xr[0]), 0.1 * (yr[1] - yr[0])
        rng = [[xr[0] - padx, xr[1] + padx], [yr[0] - pady, yr[1] + pady]]
        H, xe, ye = np.histogram2d(x, y, bins=a.bins, range=rng)
        H = H / H.max()
        ax.pcolormesh(xe, ye, np.ma.masked_less_equal(H.T, 0), cmap="Blues", norm=LogNorm(1e-3, 1),
                      rasterized=True)
        if a.off:
            x2, y2, *_ = phase_space(a.off, p)
            H2, _, _ = np.histogram2d(x2, y2, bins=[xe, ye])
            H2 = gaussian_filter(H2, 1.5); H2 = H2 / H2.max()
            xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
            ax.contour(xc, yc, H2.T, levels=[0.01, 0.1], colors=[F.OFF], linewidths=[0.5, 0.8])
        ax.set_xlabel("$\\Delta\\phi$ (deg)")
        if pl == "a":
            ax.set_ylabel("$\\Delta E$ (keV)")
        ax.set_title(f"M{p} entrance, {Em / 1000:.2f} MeV", fontsize=7, pad=3)
        ax.text(0.04, 0.04, f"$\\sigma_E$ {Es:.0f} keV\n$\\sigma_\\phi$ {Ps:.1f}$^\\circ$", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=6)
        F.panel_label(ax, pl, x=0.04)
    F.save(fig, "fig_longitudinal", a.out)


if __name__ == "__main__":
    main()
