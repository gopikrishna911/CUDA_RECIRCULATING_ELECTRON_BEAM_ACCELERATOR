#!/usr/bin/env python3
"""fig_spacecharge.py -- Fig. spacecharge (Secs. V A and V F): intrabunch space charge and beam current.

  (a) pass-1 rms radius along the crossing with space charge on and off, and the particles lost per mm,
      from the pass-1 profile blocks (P lines) of two logs run with --set profile, without the interaction
  (b) end-to-end transmission against gun current (multiple of the nominal 0.96 A peak, 160 mA average)
  (c) delivered current, T x 160 mA x multiple
  Series in (b, c): final operating point with and without the interaction, built machine with it.
  Crossing-on points come from their rounds by the paper's rule; every value used is printed.

Usage (in the run folder):
  python3 fig_spacecharge.py --sc-on "scan_<tag>__phi=250.5.log" --sc-off "scan_SC1__phi=250.5.log"
"""
import argparse
import numpy as np
import figlib as F
import matplotlib.pyplot as plt

A_IN, B_CAV, T_WALL, R_BORE, R_PIPE = 0.3333, 1.000, 0.003, 20.0, 30.0
I_AVG = 160.0                                    # mA delivered per 100 % at the nominal gun current
FIN_ON = "0.5:sc2fi048,1:sc2fi096,1.5:sc2fi144,2:sc2fi192"
FIN_OFF = "1:sc2fi096_xoff,1.5:sc2fi144_xoff,2:sc2fi192_xoff"
BUILT_ON = "0.5:sc2i048,1:xs8,1.5:sc2i144,2:sc2i192"


def scan(spec, folder, name):
    out = []
    for m, tags in F.pairs(spec):
        p = F.point(tags, folder)
        out.append((m, p["final"]))
        print(f"  {name:22s} x{m:<4g} {F.describe(p)}   delivered {p['final'] / 100 * I_AVG * m:5.0f} mA")
    return np.array(sorted(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sc-on", required=True, help="profile log, space charge on (passes 1-2), no interaction")
    ap.add_argument("--sc-off", required=True, help="profile log, space charge off (SC1)")
    ap.add_argument("--final-on", default=FIN_ON); ap.add_argument("--final-off", default=FIN_OFF)
    ap.add_argument("--built-on", default=BUILT_ON)
    ap.add_argument("--xcav", type=float, default=1.425)
    ap.add_argument("--folder", default="."); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    fig = plt.figure(figsize=(F.COL1, 4.3))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.9, 1.25], hspace=0.38)
    top = outer[0].subgridspec(2, 1, height_ratios=[1.15, 0.75], hspace=0.08)
    bot = outer[1].subgridspec(1, 2, wspace=0.42)

    # (a) pass-1 envelope and losses
    axe = fig.add_subplot(top[0]); axl = fig.add_subplot(top[1], sharex=axe)
    x = np.linspace(-2.0, 1.1, 3000)
    ap_r = np.where(np.abs(x) < A_IN, R_BORE, np.where(np.abs(x) < B_CAV, np.nan,
                    np.where(np.abs(x) <= B_CAV + T_WALL, R_BORE, R_PIPE)))
    axe.fill_between(x, ap_r, 40, where=~np.isnan(ap_r), color=F.GREY, alpha=0.25, lw=0, step="mid")
    for log, col, ls, lab in ((a.sc_on, F.REF, "-", "space charge on"), (a.sc_off, F.C3, "--", "space charge off")):
        P = F.profile(log)["P"]
        if not len(P):
            raise SystemExit(f"{log}: no pass-1 profile block (run with --set profile)")
        ntot = F.summary(log)["ntot"]
        xs = P[:, 0] - a.xcav; m = P[:, 2] > 0
        axe.plot(xs[m], P[m, 1], ls, color=col, lw=1.0, label=lab)
        dx = np.median(np.diff(P[:, 0])) * 1e3
        axl.step(xs, P[:, 3] / ntot * 100 / dx, where="mid", color=col, lw=0.8, ls=ls)
        i1 = F.summary(log)["stages"][0]["cum"]
        print(f"  {lab}: pass 1 {i1:.2f} %, lost in pass 1 {P[:, 3].sum() / ntot * 100:.2f} % of injected")
    axe.set_ylim(0, 40); axe.set_ylabel("rms radius (mm)")
    axe.text(0, 37, "inner conductor", ha="center", va="top", fontsize=6)
    axe.legend(loc="upper left", fontsize=6, handletextpad=0.3, bbox_to_anchor=(0.0, 0.86))
    axl.set_yscale("log"); axl.set_ylim(1e-4, 10); axl.set_ylabel("Lost (% per mm)")
    axl.set_xlim(-1.95, 1.05); axl.set_xlabel("Position along pass 1 from the cavity centre (m)")
    for x0 in (-A_IN, A_IN, -B_CAV, B_CAV):
        for aa in (axe, axl):
            aa.axvline(x0, color=F.GREY, lw=0.4, ls=":")
    plt.setp(axe.get_xticklabels(), visible=False)
    F.panel_label(axe, "a", x=0.93)

    # (b, c) current
    ax1 = fig.add_subplot(bot[0]); ax2 = fig.add_subplot(bot[1])
    S = [("final, with", scan(a.final_on, a.folder, "final, with"), F.ON, "o", "-"),
         ("final, without", scan(a.final_off, a.folder, "final, without"), F.OFF, "s", "-"),
         ("built, with", scan(a.built_on, a.folder, "built, with"), F.ON, "o", "--")]
    for name, d, col, mk, ls in S:
        kw = dict(color=col, marker=mk, ms=3, lw=0.9, ls=ls, mfc=col if ls == "-" else "white")
        ax1.plot(d[:, 0], d[:, 1], label=name, **kw)
        ax2.plot(d[:, 0], d[:, 1] / 100 * I_AVG * d[:, 0], **kw)
    mm = np.linspace(0, 2.1, 10)
    ax2.plot(mm, I_AVG * mm, ":", color=F.GREY, lw=0.7)
    ax2.text(0.62, I_AVG * 0.62 * 1.04, "gun", fontsize=5.5, color=F.GREY, rotation=0, ha="right")
    ax1.set_ylabel("Transmission (%)"); ax2.set_ylabel("Delivered (mA)")
    for ax in (ax1, ax2):
        ax.set_xlabel("Gun current (× nominal)"); ax.set_xlim(0.3, 2.2); ax.set_xticks([0.5, 1, 1.5, 2])
    ax2.set_ylim(0, 200)
    ax1.legend(loc="lower left", fontsize=5.5, handletextpad=0.3)
    F.panel_label(ax1, "b", x=0.8); F.panel_label(ax2, "c", x=0.05)
    F.save(fig, "fig_spacecharge", a.out)


if __name__ == "__main__":
    main()
