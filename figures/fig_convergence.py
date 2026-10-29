#!/usr/bin/env python3
"""fig_convergence.py -- Fig. convergence (Sec. III D): end-to-end transmission against the numerical
parameters (built machine, 250.5 deg, without the interaction, quarter resolution unless stated).
Every panel shows the change from the production setting (1 ps, 0.15 ps, 16 ps refresh, 1 mm cells,
40 sweeps), in points.

  (a) macroparticle count (N1: space charge in every pass; change from 250 per gun step), binomial errors
  (b) cavity and magnet time steps (N2), against step / production step
  (c) space-charge refresh interval (N3), Richardson fit and its zero-interval limit; with the
      interaction (crossing-on chains at 16 and 8 ps), extrapolated with the same order
  (d) space-charge cell with converged solves (N4), Richardson fit and its zero-cell limit

Reads the scan summaries scan_<tag>_summary.csv. Crossing-on points use the paper's rule on their
rounds (figlib.steady); every value used is printed.

Usage (in the run folder):
  python3 fig_convergence.py
"""
import argparse
import numpy as np
import figlib as F
import matplotlib.pyplot as plt

STEPS = 1551                     # gun steps per bunch at 1 ps (60 deg of RF): macroparticles = ninj * STEPS


def final(tag, folder, **m):
    return F.csv_row(tag, folder, **m)["cum"][-1]


def richardson(h, f):
    """three values at h, 2h, 4h -> (order p, f(0), C) for f = f0 + C h^p"""
    h, f = np.asarray(h, float), np.asarray(f, float)
    o = np.argsort(h); h, f = h[o], f[o]
    p = np.log2((f[2] - f[1]) / (f[1] - f[0]))
    C = (f[1] - f[0]) / (h[1] ** p - h[0] ** p)
    return p, f[0] - C * h[0] ** p, C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="I1b"); ap.add_argument("--base-set", default="phi=250.5")
    ap.add_argument("--n1", default="N1")
    ap.add_argument("--dt", default="0.5:N2dt05,2:N2dt2", help="cavity step (ps):tag")
    ap.add_argument("--mt", default="0.075:N2mt075,0.30:N2mt3", help="magnet step (ps):tag")
    ap.add_argument("--n3", default="N3", help="refresh scan, rows solve=8 and solve=32")
    ap.add_argument("--grid", default="2:N4dy2,1:N4dy1c,0.5:N4dy05c", help="cell (mm):tag, converged solves")
    ap.add_argument("--xon16", default="x248", help="crossing-on chain at 16 ps (rounds a, b, ...)")
    ap.add_argument("--xon8", default="xs8", help="crossing-on chain at 8 ps")
    ap.add_argument("--xset", default="phi=248.5")
    ap.add_argument("--folder", default="."); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    bk, bv = a.base_set.split("=")
    base = final(a.base, a.folder, **{bk: bv})
    print(f"  production setting ({a.base}, {a.base_set}): {base:.2f} %")
    fig, axs = plt.subplots(2, 2, figsize=(F.COL1, 3.2))
    fig.subplots_adjust(wspace=0.08, hspace=0.5)

    # (a) particle count
    ax = axs[0, 0]
    rows = sorted(F.summary_csv(a.n1, a.folder), key=lambda r: float(r["params"]["ninj"]))
    ninj = np.array([float(r["params"]["ninj"]) for r in rows]); T = np.array([r["cum"][-1] for r in rows])
    N = ninj * STEPS; r250 = T[np.argmin(abs(ninj - 250))]
    err = 100 * np.sqrt(T / 100 * (1 - T / 100) / N)
    print("  N1: " + ", ".join(f"{n:.0f} -> {t:.2f}" for n, t in zip(N, T)))
    ax.axhline(0, color=F.REF, lw=0.5)
    ax.errorbar(N, T - r250, yerr=err, fmt="o-", color=F.REF, ms=3, capsize=1.5, lw=0.9)
    ax.set_xscale("log"); ax.set_xlabel("Macroparticles per bunch")
    F.panel_label(ax, "a", x=0.04)

    # (b) time steps
    ax = axs[0, 1]
    ax.axhline(0, color=F.REF, lw=0.5)
    for spec, h0, col, mk, lab in ((a.dt, 1.0, F.C3, "o", "cavity, 1 ps"), (a.mt, 0.15, F.C4, "s", "magnet, 0.15 ps")):
        pts = [(h, final(t, a.folder)) for h, t in F.pairs(spec)] + [(h0, base)]
        pts.sort()
        print(f"  {lab}: " + ", ".join(f"{h:g} -> {t:.2f}" for h, t in pts))
        ax.plot([h / h0 for h, _ in pts], [t - base for _, t in pts], mk + "-", color=col, ms=3, label=lab)
    ax.set_xscale("log", base=2); ax.set_xticks([0.5, 1, 2]); ax.set_xticklabels(["0.5", "1", "2"])
    ax.set_xlabel("Step / production step")
    ax.legend(loc="upper left", fontsize=6, handletextpad=0.3, bbox_to_anchor=(0.0, 0.9))
    F.panel_label(ax, "b", x=0.04)

    # (c) refresh interval
    ax = axs[1, 0]
    t8 = final(a.n3, a.folder, solve=8); t32 = final(a.n3, a.folder, solve=32)
    p, f0, C = richardson([8, 16, 32], [t8, base, t32])
    print(f"  refresh 8/16/32 ps: {t8:.2f}, {base:.2f}, {t32:.2f} -> order {p:.2f}, zero interval {f0:.2f} "
          f"(16 ps reads {base - f0:+.2f})")
    hh = np.linspace(0, 34, 100)
    ax.axhline(0, color=F.REF, lw=0.5)
    ax.plot(hh, f0 + C * hh ** p - base, "-", color=F.OFF, lw=0.7)
    ax.plot([8, 16, 32], np.array([t8, base, t32]) - base, "s", color=F.OFF, ms=3.5, label="without")
    ax.plot([0], [f0 - base], "s", color=F.OFF, mfc="white", ms=3.5)
    xk, xv = a.xset.split("=")
    p16 = F.point(a.xon16, a.folder, **{xk: xv}); p8 = F.point(a.xon8, a.folder, **{xk: xv})
    print("  with the interaction, 16 ps: " + F.describe(p16)); print("  with the interaction,  8 ps: " + F.describe(p8))
    d8 = p8["final"] - p16["final"]
    d0 = d8 * 2 ** p / (2 ** p - 1)                          # same order as without the interaction
    print(f"  with the interaction: 8 ps {d8:+.2f}, zero interval {d0:+.2f} (order {p:.2f} from the scan without)")
    h2 = np.linspace(0, 16, 60)
    ax.plot(h2, d0 * (1 - (h2 / 16) ** p), "--", color=F.ON, lw=0.7)
    ax.plot([8, 16], [d8, 0], "o", color=F.ON, ms=3.5, label="with")
    ax.plot([0], [d0], "o", color=F.ON, mfc="white", ms=3.5)
    ax.set_xticks([0, 8, 16, 32]); ax.set_xlim(-2, 34)
    ax.set_xlabel("Refresh interval (ps)")
    ax.legend(loc="upper left", fontsize=6, handletextpad=0.3, bbox_to_anchor=(0.0, 0.9))
    F.panel_label(ax, "c", x=0.04)

    # (d) cell size
    ax = axs[1, 1]
    g = sorted((h, final(t, a.folder)) for h, t in F.pairs(a.grid))
    p2, g0, C2 = richardson([h for h, _ in g], [t for _, t in g])
    print("  cells: " + ", ".join(f"{h:g} mm -> {t:.2f}" for h, t in g) +
          f" -> order {p2:.2f}, zero cell {g0:.2f} (converged 1 mm reads {dict(g)[1.0] - g0:+.2f})")
    hh = np.linspace(0, 2.1, 100)
    ax.axhline(0, color=F.REF, lw=0.5)
    ax.plot(hh, g0 + C2 * hh ** p2 - base, "-", color=F.REF, lw=0.7)
    ax.plot([h for h, _ in g], [t - base for _, t in g], "D", color=F.REF, ms=3, label="converged solves")
    ax.plot([0], [g0 - base], "D", color=F.REF, mfc="white", ms=3)
    ax.plot([1.0], [0.0], "D", color=F.GREY, ms=3, label="40 sweeps")
    ax.set_xticks([0, 0.5, 1, 2]); ax.set_xticklabels(["0", "0.5", "1", "2"]); ax.set_xlim(-0.12, 2.15)
    ax.set_xlabel("Cell size (mm)")
    ax.legend(loc="lower left", fontsize=6, handletextpad=0.3)
    F.panel_label(ax, "d", x=0.84)

    lo = min(axx.get_ylim()[0] for axx in axs.flat); hi = max(axx.get_ylim()[1] for axx in axs.flat)
    for axx in axs.flat:
        axx.set_ylim(lo, hi)
    for axx in axs[:, 1]:
        axx.set_yticklabels([])
    for axx in axs[:, 0]:
        axx.set_ylabel("Change (points)")
    F.save(fig, "fig_convergence", a.out)


if __name__ == "__main__":
    main()
