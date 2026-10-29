#!/usr/bin/env python3
"""fig_layout.py -- Fig. layout (Sec. II A): plan view of the ten-pass recirculating accelerator, drawn from the saved
machine (nominal.mfz: bend, radius and drift of every magnet) and the rose geometry.

Pass k crosses the cavity along the diameter at azimuth phi_k = sum_{j<k} (180 deg + s_j), s_1 = 10 deg
(M1) and s_j = 18 deg (M2-M9), as in the tracker. The beam leaves through the outer wall at phi_k,
drifts d_k to its magnet, bends by 180 deg + s_k on radius rho_k and re-enters at phi_k + s_k. The
injector (gun, solenoid with its MuMetal shield) sits on the pass-1 line. Distances in metres.

Usage:
  python3 fig_layout.py --mfz nominal.mfz
"""
import argparse
import numpy as np
import figlib as F
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon

A_IN, B_CAV, B_OUT, T_WALL = 0.3333, 1.000, 1.050, 0.003


def read_mfz(fn):
    m = {}
    for ln in open(F.need(fn)):
        if ln.startswith("#") or not ln.strip():
            continue
        v = ln.split()
        m[int(v[0])] = dict(theta=float(v[1]), rho=float(v[2]), drift=abs(float(v[3])))
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mfz", default="nominal.mfz")
    ap.add_argument("--step1", type=float, default=10.0); ap.add_argument("--step", type=float, default=18.0)
    ap.add_argument("--xgun", type=float, default=-0.50); ap.add_argument("--xcav", type=float, default=1.425)
    ap.add_argument("--lsol", type=float, default=0.60); ap.add_argument("--shield", type=float, default=0.07)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    M = read_mfz(a.mfz)
    RH = B_CAV + T_WALL
    fig, ax = plt.subplots(figsize=(F.COL1, 3.0))
    ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Circle((0, 0), B_OUT, fc="#f2f2f0", ec=F.REF, lw=0.8, zorder=0))
    ax.add_patch(Circle((0, 0), B_CAV, fc="white", ec=F.REF, lw=0.5, zorder=0))
    ax.add_patch(Circle((0, 0), A_IN, fc="#d9d9d6", ec=F.REF, lw=0.6, zorder=1))
    az = 0.0
    for k in range(1, 11):
        u = np.array([np.cos(np.radians(az)), np.sin(np.radians(az))])
        ax.plot([-RH * u[0], RH * u[0]], [-RH * u[1], RH * u[1]], "-", color=F.ON, lw=0.6, zorder=2)
        if k == 10:
            ax.annotate("", xy=(1.45 * u[0], 1.45 * u[1]), xytext=(RH * u[0], RH * u[1]),
                        arrowprops=dict(arrowstyle="-|>", color=F.ON, lw=0.6, mutation_scale=6))
            ax.text(1.5 * u[0], 1.5 * u[1] - 0.04, "output", fontsize=6, ha="left", va="top")
        if k <= 9 and k in M:
            m = M[k]; s = a.step1 if k == 1 else a.step
            th = m["theta"]; rho = m["rho"]; d = m["drift"]
            n = np.array([-u[1], u[0]])                                # left of the beam
            P1 = (RH + d) * u; C = P1 + rho * n
            ang = np.radians(az - 90) + np.linspace(0, th, 120)
            arc = C[None, :] + rho * np.c_[np.cos(ang), np.sin(ang)]
            P2 = arc[-1]
            back = np.radians(az + s)
            R2 = RH * np.array([np.cos(back), np.sin(back)])
            ax.plot([RH * u[0], P1[0]], [RH * u[1], P1[1]], "-", color=F.ON, lw=0.6, zorder=2)
            ax.plot(arc[:, 0], arc[:, 1], "-", color=F.ON, lw=0.6, zorder=2)
            ax.plot([P2[0], R2[0]], [P2[1], R2[1]], "-", color=F.ON, lw=0.6, zorder=2)
            pole = C[None, :] + (rho + 0.045) * np.c_[np.cos(np.radians(az - 90) + np.linspace(-0.05, th + 0.05, 120)),
                                                      np.sin(np.radians(az - 90) + np.linspace(-0.05, th + 0.05, 120))]
            ax.add_patch(Polygon(pole, closed=True, fc="#e3e0f7", ec=F.C4, lw=0.5, zorder=1))
            far = C + (rho + 0.17) * (C / np.linalg.norm(C))
            ax.text(far[0], far[1], f"M{k}", fontsize=6, ha="center", va="center", color=F.C4)
            az = (az + 180.0 + s) % 360.0
        else:
            az = (az + 180.0 + a.step) % 360.0
    # injector on the pass-1 line (beam along +x, cavity centre at xcav)
    xg = a.xgun - a.xcav; xs0 = -a.xcav - a.lsol / 2
    ax.plot([xg, -RH], [0, 0], "-", color=F.ON, lw=0.8, zorder=2)
    ax.add_patch(Rectangle((xs0 - a.shield, -0.09), a.lsol + 2 * a.shield, 0.18, fc="#f2f2f0", ec=F.GREY, lw=0.5))
    ax.add_patch(Rectangle((xs0, -0.07), a.lsol, 0.14, fc="#d9d9d6", ec=F.REF, lw=0.5))
    ax.add_patch(Rectangle((xg - 0.05, -0.05), 0.05, 0.10, fc=F.REF, ec=F.REF, lw=0.5))
    ax.text(xg - 0.03, 0.12, "gun", fontsize=6, ha="center", va="bottom")
    ax.text(xs0 + a.lsol / 2, 0.13, "solenoid", fontsize=6, ha="center", va="bottom")
    ax.plot([0.6, 1.1], [-1.75, -1.75], "-", color=F.REF, lw=1.0)
    ax.text(0.85, -1.79, "0.5 m", fontsize=6, ha="center", va="top")
    ax.set_xlim(-2.05, 1.75); ax.set_ylim(-1.85, 1.85)
    F.save(fig, "fig_layout", a.out)


if __name__ == "__main__":
    main()
