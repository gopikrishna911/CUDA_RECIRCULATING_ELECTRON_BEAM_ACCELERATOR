#!/usr/bin/env python3
"""fig_envelope.py -- Fig. envelope (Sec. IV C): beam envelope and loss histogram along passes 1-3,
from the profile blocks of a production log run with --set profile (P lines: pass 1 from the gun;
Q lines: one block per later pass, from the staging plane).

  (a) rms radius sqrt(<y^2 + z^2>) against position along the crossing, passes 1-3, with the apertures
  (b) particles lost per millimetre, as % of the particles injected into that pass

Positions are relative to the cavity centre (x - xcav). Apertures drawn: 20 mm through the inner
conductor (|x| < a) and through the outer-wall holes (b_cav to b_cav + t_wall), 30 mm in the injector
pipe; the gap between the conductors is open (200 mm).

Usage:
  python3 fig_envelope.py --log "scan_prodf_xon__phi=248.5.log" [--off "scan_prodf_xoff__phi=248.5.log"]
"""
import argparse
import numpy as np
import figlib as F
import matplotlib.pyplot as plt

A_IN, B_CAV, T_WALL, R_BORE, R_PIPE = 0.3333, 1.000, 0.003, 20.0, 30.0


def blocks(log, npass):
    pr = F.profile(log)
    _, P = F.pass_losses(log)
    out = []
    if len(pr["P"]):
        out.append((1, pr["P"], P[1]["injected"] if 1 in P else np.nan))
    for i, q in enumerate(pr["Q"][:max(npass - 1, 0)]):
        k = i + 2
        out.append((k, q, P[k]["injected"] if k in P else np.nan))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, help="profile log, interaction on")
    ap.add_argument("--off", default=None, help="optional second profile log, interaction off (dashed)")
    ap.add_argument("--npass", type=int, default=3); ap.add_argument("--xcav", type=float, default=1.425)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    cols = [F.ON, F.OFF, F.C3, F.C4]
    fig, axs = plt.subplots(2, 1, figsize=(F.COL1, 3.3), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
    fig.subplots_adjust(hspace=0.08)
    ax = axs[0]
    # apertures
    x = np.linspace(-2.0, 1.1, 3000)
    ap_r = np.where(np.abs(x) < A_IN, R_BORE, np.where(np.abs(x) < B_CAV, np.nan,
                    np.where(np.abs(x) <= B_CAV + T_WALL, R_BORE, R_PIPE)))
    ax.fill_between(x, ap_r, 40, where=~np.isnan(ap_r), color=F.GREY, alpha=0.25, lw=0, step="mid")
    for x0 in (-B_CAV, B_CAV):
        ax.fill_between([x0 - 0.004, x0 + T_WALL + 0.004] if x0 > 0 else [x0 - T_WALL - 0.004, x0 + 0.004],
                        R_BORE, 40, color=F.GREY, alpha=0.6, lw=0)
    ax.text(0, 37, "inner conductor", ha="center", va="top", fontsize=6)
    for ir, (run, ls) in enumerate(((a.log, "-"), (a.off, "--"))):
        if run is None:
            continue
        for k, b, ninj in blocks(run, a.npass):
            xs = b[:, 0] - a.xcav; m = b[:, 2] > 0
            ax.plot(xs[m], b[m, 1], ls, color=cols[k - 1], lw=1.0 if ir == 0 else 0.8,
                    label=f"pass {k}" if ir == 0 else None)
            if ir == 0:
                dx = np.median(np.diff(b[:, 0])) * 1e3       # mm per bin
                axs[1].step(xs, b[:, 3] / ninj * 100 / dx, where="mid", color=cols[k - 1], lw=0.8)
    ax.set_ylim(0, 40); ax.set_ylabel("rms radius (mm)")
    ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.3, ncol=1, bbox_to_anchor=(0.0, 0.88))
    if a.off:
        ax.plot([], [], "--", color=F.REF, lw=1.0, label="without interaction")
        ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.3, bbox_to_anchor=(0.0, 0.88))
    F.panel_label(ax, "a", x=0.93)
    ax = axs[1]
    ax.set_yscale("log"); ax.set_ylim(1e-4, 10)
    ax.set_ylabel("Lost (% per mm)")
    ax.set_xlabel("Position from the cavity centre (m)")
    ax.set_xlim(-1.95, 1.05)
    for x0 in (-A_IN, A_IN, -B_CAV, B_CAV):
        for aa in axs:
            aa.axvline(x0, color=F.GREY, lw=0.4, ls=":")
    F.panel_label(ax, "b", x=0.93)
    F.save(fig, "fig_envelope", a.out)


if __name__ == "__main__":
    main()
