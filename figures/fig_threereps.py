#!/usr/bin/env python3
"""fig_threereps.py -- Fig. threereps (Sec. III B): cumulative transmission per stage through three
representations of the magnetic field (built machine, 250.5 deg, without the interaction, space charge
in passes 1-2, quarter resolution).

  (a) cumulative transmission after each stage: raw fine maps, curl-corrected maps, curved-frame models
  (b) difference from the corrected maps, stage by stage (points)

Reads the scan summaries scan_<tag>_summary.csv; the row is chosen by --set (default phi=250.5).

Usage (in the run folder):
  python3 fig_threereps.py --raw f3raw --corrected I1b --model gmodel
"""
import argparse
import numpy as np
import figlib as F
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="f3raw"); ap.add_argument("--corrected", default="I1b")
    ap.add_argument("--model", default="gmodel")
    ap.add_argument("--set", default="phi=250.5", help="name=value selecting the row in each summary")
    ap.add_argument("--folder", default="."); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    k, v = a.set.split("=")
    runs = [("raw maps", a.raw, F.C3, "s"), ("curl-corrected maps", a.corrected, F.REF, "o"),
            ("curved-frame models", a.model, F.C4, "^")]
    rows = {}
    for name, tag, _, _ in runs:
        r = F.csv_row(tag, a.folder, **{k: v})
        rows[name] = r
        print(f"  {name:20s} {tag:8s} [{r['setting']}]  " + "  ".join(f"{c:.2f}" for c in r["cum"]))
    n = min(len(r["cum"]) for r in rows.values())
    st = np.arange(1, n + 1)
    fig, axs = plt.subplots(2, 1, figsize=(F.COL1, 3.0), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1]))
    fig.subplots_adjust(hspace=0.08)
    ref = rows["curl-corrected maps"]["cum"][:n]
    for name, tag, col, mk in runs:
        c = rows[name]["cum"][:n]
        axs[0].plot(st, c, mk + "-", color=col, ms=3.5, label=f"{name}, {c[-1]:.2f}%")
        if name != "curl-corrected maps":
            axs[1].plot(st, c - ref, mk + "-", color=col, ms=3.5)
    axs[0].set_ylabel("Transmission (%)")
    axs[0].legend(loc="upper right", fontsize=6.5, handletextpad=0.3)
    F.panel_label(axs[0], "a", x=0.03, y=0.08)
    axs[1].axhline(0, color=F.REF, lw=0.6)
    axs[1].set_ylabel("Difference (points)")
    fig.align_ylabels(axs)
    axs[1].set_xticks(st); axs[1].set_xlabel("Pass (stage: magnet before it, then the pass)")
    F.panel_label(axs[1], "b", x=0.03)
    F.save(fig, "fig_threereps", a.out)


if __name__ == "__main__":
    main()
