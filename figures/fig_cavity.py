#!/usr/bin/env python3
"""fig_cavity.py -- Fig. cavity (Sec. II B): the cavity fields the beam sees, read and evaluated exactly
as the tracker does (the Cavity and Holes classes of v1_energy_gain.py, which mirror cavity_field.cuh
and aperture_field.cuh).

  (a) accelerating field along a crossing line (on axis, mid-plane) at the crest, with and without the
      aperture corrections; sharp field walls at the outer wall and the inner conductor
  (b) aperture-lens corrections against s for the outer-wall and inner-conductor tables, per unit wall
      field: longitudinal dE_s on axis and radial dE_r at 5 and 10 mm
  (c) the hand-off at the wall: the pipe-side part of the outer-wall aperture lens, integrated over s > t_wall,
      that the tracker applies as one kick (K_s, K_r against radius)

Usage (in the run folder, with v1_energy_gain.py next to it):
  python3 fig_cavity.py --bin cavity_field_ap20.0_pipe25.0_pat10-18_ICclosed.bin --apfile aperture_fields.bin
"""
import argparse, os, sys
import numpy as np
import figlib as F
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True); ap.add_argument("--apfile", default="aperture_fields.bin")
    ap.add_argument("--escale", type=float, default=1.5e6); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
    import v1_energy_gain as V
    F.style()
    cav = V.Cavity(a.bin, a.escale); holes = V.Holes(a.apfile, cav, wall=True)
    M = V.Machine(cav, holes, 1.425, wall=True)
    cav.phi0 = 0.0; cav.phi_rot = 0.0
    x = np.linspace(-1.08, 1.08, 6001); z0 = np.zeros_like(x)
    Ex_cav = cav.EB(x, z0, z0, z0)[0]
    Ex_tot = M.fields(x, z0, z0, z0)[0]

    fig, axs = plt.subplots(1, 3, figsize=(F.COL2, 2.1))
    fig.subplots_adjust(wspace=0.38)
    ax = axs[0]
    ax.axhline(0, color=F.REF, lw=0.4)
    ax.plot(x, -Ex_tot / 1e6, "-", color=F.REF, lw=1.0, label="with aperture fields")
    ax.plot(x, -Ex_cav / 1e6, "--", color=F.C3, lw=0.8, label="eigenmode only")
    for x0 in (-holes.bcav, -holes.a, holes.a, holes.bcav):
        ax.axvline(x0, color=F.GREY, lw=0.4, ls=":")
    ax.set_xlabel("Position along the crossing (m)"); ax.set_ylabel("$-E_x$ at the crest (MV/m)")
    ax.legend(loc="upper center", fontsize=6, handletextpad=0.3)
    F.panel_label(ax, "a", x=0.03)

    ax = axs[1]
    s = holes.s0 + np.arange(holes.ns) * holes.ds
    for g, name, col in ((0, "outer wall", F.C3), (1, "inner conductor", F.C4)):
        ax.plot(s * 1e3, holes.dEs[g][:, 0], "-", color=col, lw=1.0, label=f"{name}, $\\Delta E_s$ on axis")
        for rr, ls in ((5e-3, "--"), (10e-3, ":")):
            j = int(round(rr / holes.drr))
            ax.plot(s * 1e3, holes.dEr[g][:, j], ls, color=col, lw=0.8,
                    label=f"{name}, $\\Delta E_r$ at {rr * 1e3:.0f} mm")
    ax.axvline(0, color=F.GREY, lw=0.4); ax.axvline(holes.twall * 1e3, color=F.GREY, lw=0.4)
    ax.set_xlim(-60, 60); ax.set_xlabel("$s$ from the cavity-side face (mm)")
    ax.set_ylabel("Correction / wall field")
    ax.legend(loc="lower right", fontsize=5.2, handletextpad=0.3, handlelength=1.6)
    F.panel_label(ax, "b", x=0.03)

    ax = axs[2]
    rho = np.arange(holes.nr) * holes.drr * 1e3
    ax.plot(rho, holes.Ks * 1e3, "-", color=F.REF, label="$K_s$ (longitudinal)")
    ax.plot(rho, holes.Kr * 1e3, "--", color=F.C4, label="$K_r$ (radial)")
    ax.axhline(0, color=F.REF, lw=0.4)
    ax.set_xlabel("Radius (mm)"); ax.set_ylabel("Pipe-side integral (mm)")
    ax.legend(loc="best", fontsize=6, handletextpad=0.3)
    F.panel_label(ax, "c", x=0.03)
    F.save(fig, "fig_cavity", a.out)


if __name__ == "__main__":
    main()
