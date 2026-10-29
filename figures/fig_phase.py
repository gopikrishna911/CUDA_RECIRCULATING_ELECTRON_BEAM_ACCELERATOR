#!/usr/bin/env python3
"""fig_phase.py -- Fig. phase (Sec. V D): transmission against injection phase, with and without the
interaction (quarter resolution; crossing-on points from their rounds by the paper's rule, applied to
each stage, so pass 1 and end to end each get their own branch).

  (a) end-to-end transmission   (b) pass-1 transmission   (c) end to end over pass 1
  (d) the interaction's cost on the re-closed built machine (without minus with)

Series:
  re-closed built machine, without the interaction   one summary with a row per phase (I1b)
  re-closed built machine, with it                    one chain per phase
  frozen built machine (248.5 deg closure), with it   one chain per phase (optional, --frozen-built '')
  frozen final operating point, with it               one chain per phase
The phase of each point is read from its summary row and printed.

Usage (in the run folder):
  python3 fig_phase.py
"""
import argparse
import numpy as np
import figlib as F
import matplotlib.pyplot as plt

ON_RECLOSED = "x244,x246,x248,xit1+xit2+xit3+xit4+xit5[xnsrc=20000],x252,xh1+xh2+xh3+xh4"
FROZEN_BUILT = "t2p2445,t2p2465,frz0,t2p2505,t2p2525,t2p2545,t2p2565"
FROZEN_FINAL = "ft2p2445,ft2p2465,fop1,ft2p2505,ft2p2525"


def series(spec, folder, name):
    out = []
    for item in spec.split(","):
        tags = item.split("+") if "+" in item else item
        p = F.point(tags, folder)
        phi = float(p["params"]["phi"]); i1 = F.stage_index(p["labels"], 1)
        out.append((phi, p["value"][i1], p["value"][-1]))
        print(f"  {name:20s} {phi:6.1f}  pass 1 {p['value'][i1]:6.2f} [{p['branch'][i1]}]")
        print(f"  {'':27s} end {F.describe(p)}")
    return np.array(sorted(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--off", default="I1b", help="re-closed, without the interaction: one row per phase")
    ap.add_argument("--on", default=ON_RECLOSED)
    ap.add_argument("--frozen-built", default=FROZEN_BUILT)
    ap.add_argument("--frozen-final", default=FROZEN_FINAL)
    ap.add_argument("--folder", default="."); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    rows = F.summary_csv(a.off, a.folder)
    off = []
    for r in rows:
        i1 = F.stage_index(r["labels"], 1)
        off.append((float(r["params"]["phi"]), r["cum"][i1], r["cum"][-1]))
        print(f"  {'re-closed, without':22s} {off[-1][0]:6.1f}  pass 1 {off[-1][1]:6.2f}   end {off[-1][2]:6.2f}")
    off = np.array(sorted(off))
    S = [("re-closed, without", off, F.OFF, "s", "-")]
    S.append(("re-closed, with", series(a.on, a.folder, "re-closed, with"), F.ON, "o", "-"))
    if a.frozen_built:
        S.append(("frozen built, with", series(a.frozen_built, a.folder, "frozen built, with"), F.C3, "^", "--"))
    S.append(("frozen final point, with", series(a.frozen_final, a.folder, "frozen final, with"), F.C4, "D", "--"))

    fig, axs = plt.subplots(2, 2, figsize=(F.COL1, 3.4), sharex=True)
    fig.subplots_adjust(wspace=0.42, hspace=0.1, top=0.87)
    for name, d, col, mk, ls in S:
        kw = dict(color=col, ms=3, lw=0.9, ls=ls, marker=mk, mfc=col if ls == "-" else "white")
        axs[0, 0].plot(d[:, 0], d[:, 2], label=name, **kw)
        axs[0, 1].plot(d[:, 0], d[:, 1], **kw)
        axs[1, 0].plot(d[:, 0], 100 * d[:, 2] / d[:, 1], **kw)
    on = S[1][1]
    common = [p for p in on[:, 0] if np.any(abs(off[:, 0] - p) < 1e-6)]
    cost = [(p, off[abs(off[:, 0] - p) < 1e-6][0, 2] - on[abs(on[:, 0] - p) < 1e-6][0, 2]) for p in common]
    print("  cost (re-closed, without minus with): " + ", ".join(f"{p:.1f} {c:.1f}" for p, c in cost))
    axs[1, 1].plot([c[0] for c in cost], [c[1] for c in cost], "o-", color=F.REF, ms=3, lw=0.9)
    axs[0, 0].set_ylabel("End to end (%)"); axs[0, 1].set_ylabel("Pass 1 (%)")
    axs[1, 0].set_ylabel("End to end / pass 1 (%)"); axs[1, 1].set_ylabel("Cost (points)")
    for ax, l in zip(axs.flat, "abcd"):
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.14 * (hi - lo))        # room for the label
        F.panel_label(ax, l, x=0.04)
    for ax in axs[1]:
        ax.set_xlabel("Injection phase (deg)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=6,
               bbox_to_anchor=(0.5, 0.875), handletextpad=0.3, columnspacing=1.0)
    F.save(fig, "fig_phase", a.out)


if __name__ == "__main__":
    main()
