#!/usr/bin/env python3
"""fig_interpass.py -- Fig. interpass (Sec. V C): the interpass interaction and its cost.

  (a) vertical kick by pass at the final operating point (kick_split.py output <prefix>_kicksplit.csv):
      total rms kick, whole-bunch lens, per-slice lens, and the true non-linear remainder, against each
      pass's own vertical divergence at the centre
  (b) cumulative transmission per stage: without the interaction and with it at the settings tuned
      without it (built machine, 250.5 deg), and with it at the final operating point (all quarter
      resolution; crossing-on points from their rounds by the paper's rule, stage by stage)
  (c) end-to-end transmission against iteration round, with the steady state each chain gives

Usage (in the run folder):
  python3 fig_interpass.py --split prodf_xon_kicksplit.csv
"""
import argparse, csv
import numpy as np
import figlib as F
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="prodf_xon_kicksplit.csv")
    ap.add_argument("--off", default="I1b", help="without the interaction, built machine")
    ap.add_argument("--off-set", default="phi=250.5")
    ap.add_argument("--single", default="xit1+xit2+xit3+xit4+xit5[xnsrc=20000]", help="with it, settings tuned without it (rounds)")
    ap.add_argument("--single-set", default="phi=250.5")
    ap.add_argument("--final", default="fop1", help="with it, final operating point (rounds)")
    ap.add_argument("--final-set", default="phi=248.5")
    ap.add_argument("--iter2", default="xh1+xh2+xh3+xh4", help="second chain for (c)")
    ap.add_argument("--iter2-set", default="phi=254.5")
    ap.add_argument("--folder", default="."); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    fig = plt.figure(figsize=(F.COL1, 4.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.2, 1.2, 1.0], hspace=0.42)

    # (a) kick split
    ax = fig.add_subplot(gs[0])
    R = sorted(csv.DictReader(open(F.need(a.split))), key=lambda r: int(r["pass_"]))
    k = np.array([int(r["pass_"]) for r in R])
    g = lambda c: np.array([float(r[c]) for r in R])
    print("  pass  divergence  kick  whole-lens  slice-lens  remainder (mrad, vertical)")
    for i in range(len(k)):
        print(f"  {k[i]:4d}  {g('zp_rms_mrad')[i]:9.2f}  {g('z_kick_rms')[i]:5.3f}  {g('z_whole_lens')[i]:9.3f}"
              f"  {g('z_slice_lens')[i]:9.3f}  {g('z_slice_rem')[i]:9.3f}")
    ax.plot(k, g("zp_rms_mrad"), "-.", color=F.GREY, lw=1.0, label="own divergence")
    ax.plot(k, g("z_kick_rms"), "o-", color=F.REF, ms=3, label="kick")
    ax.plot(k, g("z_whole_lens"), "s--", color=F.C4, ms=3, mfc="white", label="whole-bunch lens")
    ax.plot(k, g("z_slice_lens"), "^-", color=F.C3, ms=3, label="per-slice lens")
    ax.plot(k, g("z_slice_rem"), "x:", color=F.REF, ms=3.5, label="remainder")
    ax.set_yscale("log"); ax.set_ylabel("rms (mrad)"); ax.set_xticks(k); ax.set_xlabel("Pass")
    ax.legend(loc="upper right", fontsize=5.8, ncol=2, handletextpad=0.3, columnspacing=0.8)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi * 4)
    F.panel_label(ax, "a", x=0.03)

    # (b) cumulative per stage
    ax = fig.add_subplot(gs[1])
    sk, sv = a.off_set.split("=")
    off = F.csv_row(a.off, a.folder, **{sk: sv})["cum"]
    print(f"  without the interaction ({a.off}, {a.off_set}): " + " ".join(f"{c:.2f}" for c in off))
    curves = [("without the interaction", off, F.OFF, "s", "-")]
    for name, spec, st, col, mk, ls in (("with it, tuned without it", a.single, a.single_set, F.ON, "o", "-"),
                                        ("with it, final operating point", a.final, a.final_set, F.C3, "D", "--")):
        tags = spec.split("+") if "+" in spec else spec
        k_, v_ = st.split("=")
        p = F.point(tags, a.folder, **{k_: v_})
        print(f"  {name}: " + F.describe(p))
        print("     per stage: " + " ".join(f"{v:.2f}[{b.split(',')[0]}]" for v, b in zip(p["value"], p["branch"])))
        curves.append((name, p["value"], col, mk, ls))
    n = min(len(c[1]) for c in curves)
    for name, c, col, mk, ls in curves:
        ax.plot(np.arange(1, n + 1), c[:n], mk + ls, color=col, ms=3, label=f"{name}, {c[n - 1]:.1f}%")
    ax.set_xticks(range(1, n + 1)); ax.set_xlabel("Pass"); ax.set_ylabel("Cumulative (%)")
    ax.legend(loc="upper right", fontsize=5.8, handletextpad=0.3)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.45 * (hi - lo))
    F.panel_label(ax, "b", x=0.03)

    # (c) iteration
    ax = fig.add_subplot(gs[2])
    for spec, st, col, mk in ((a.single, a.single_set, F.ON, "o"), (a.iter2, a.iter2_set, F.C4, "s")):
        tags = spec.split("+") if "+" in spec else spec
        k_, v_ = st.split("=")
        p = F.point(tags, a.folder, **{k_: v_})
        r = p["final_rounds"]; x = np.arange(1, len(r) + 1)
        ax.plot(x, r, mk + "-", color=col, ms=3, lw=0.9, label=f"{float(v_):g}$^\\circ$")
        if len(r) >= 3:                                         # steady state from the first three rounds
            v3, b3 = F.steady(r[:3])
            ax.plot([4.25], [v3], "D", color=col, mfc="white", ms=3.5)          # estimate from rounds 1-3
            print(f"  iteration {st}: rounds " + ", ".join(f"{q:.2f}" for q in r) +
                  f"; from rounds 1-3 {v3:.2f} [{b3}]" + (f", round 4 {r[3]:.2f}" if len(r) > 3 else ""))
    ax.set_xlabel("Round"); ax.set_ylabel("Transmission (%)")
    ax.set_xticks(range(1, 6)); ax.set_xlim(0.6, 6.6)
    ax.plot([], [], "D", color=F.GREY, mfc="white", ms=3.5, label="from rounds 1–3")
    ax.legend(loc="lower right", fontsize=6, handletextpad=0.3, borderaxespad=0.2)
    F.panel_label(ax, "c", x=0.03)
    F.save(fig, "fig_interpass", a.out)


if __name__ == "__main__":
    main()
