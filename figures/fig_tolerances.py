#!/usr/bin/env python3
"""fig_tolerances.py -- Fig. tolerances (Sec. VII): change of end-to-end transmission with each error at
the final operating point (quarter resolution, interaction on, three rounds per point, Aitken).

  (a) RF amplitude   (b) injection phase   (c) gun voltage   (d) magnet field errors by family

Every point is read from its scan logs, scan_<tag><round>__phi=<phi>.log, rounds a, b, c (d, ... if
present), and its last three rounds a, b, c give the steady state by the paper's rule (figlib.steady):
c if both changes are under 0.1 point or go the same way; Aitken's Delta^2, Eq. (aitken), if they
alternate and |c - b| <= 0.5 |b - a|; the mean of b and c if they alternate more slowly. The reference
is the fop1 chain at 248.5 deg. Every point is printed with its rounds, the branch it used and the
value; compare the table with Sec. VII before using the figure.

Usage (in the run folder):
  python3 fig_tolerances.py
  python3 fig_tolerances.py --ref fop1 --m2plus fop2
"""
import argparse, glob, os
import numpy as np
import figlib as F
import matplotlib.pyplot as plt

POINTS = {   # panel: [(x, tag, phi)]
    "amp": [(-0.5, "ft1am050", 248.5), (-0.1, "ft1am010", 248.5), (0.1, "ft1ap010", 248.5),
            (0.5, "ft1ap050", 248.5)],
    "phase": [(-4, "ft2p2445", 244.5), (-2, "ft2p2465", 246.5), (2, "ft2p2505", 250.5), (4, "ft2p2525", 252.5)],
    "gun": [(-2, "ft4e48", 253.4), (2, "ft4e52", 243.9)],
}
FIELDS = [("M1", 0.2, "ft3m1m020", "ft3m1p020"), ("M2", 0.2, "ft3m2m020", "M2PLUS"),
          ("M3–M9", 0.1, "ft3m39m010", "ft3m39p010"), ("all nine", 0.1, "ft3allm010", "ft3allp010")]


def final_cum(log):
    st = F.summary(log)["stages"]
    return st[-1]["cum"]


def chain(tag, phi, folder):
    """rounds a, b, c, ... of one point -> (list of final cumulative %, value used, branch)"""
    vals = []
    for r in "abcdefgh":
        f = os.path.join(folder, f"scan_{tag}{r}__phi={phi:g}.log")
        if not os.path.exists(f):
            alt = glob.glob(os.path.join(folder, f"scan_{tag}{r}__phi={phi}*.log"))
            f = alt[0] if alt else None
        if f is None:
            break
        vals.append(final_cum(f))
    used, branch = F.steady(vals)
    return vals, used, branch


def line(label, tag, vals, used, ref):
    r = ", ".join(f"{q:.2f}" for q in vals) or "-"
    return f"  {label:15s} {tag:11s} rounds {r:28s} -> {used:6.2f} %  change {used - ref:+.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="."); ap.add_argument("--ref", default="fop1")
    ap.add_argument("--refphi", type=float, default=248.5)
    ap.add_argument("--m2plus", default="fop2", help="chain of the M2 +0.2 %% point (berr2 0.008)")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    rv, ref, rb = chain(a.ref, a.refphi, a.folder)
    if not rv:
        raise SystemExit(f"no reference logs scan_{a.ref}[abc]__phi={a.refphi:g}.log in {a.folder}")
    print(f"  {'reference':15s} {a.ref:11s} rounds {', '.join(f'{v:.2f}' for v in rv):28s} -> {ref:6.2f} %"
          f"                 [{rb}]")
    res = {}
    for key, pts in POINTS.items():
        res[key] = []
        for x, tag, phi in pts:
            v, u, b = chain(tag, phi, a.folder)
            res[key].append((x, u - ref))
            print(line(f"{key} {x:+.1f}", tag, v, u, ref) + f"  [{b}]")
    fres = []
    for fam, size, tm, tp in FIELDS:
        tp = a.m2plus if tp == "M2PLUS" else tp
        vm, um, bm = chain(tm, 248.5, a.folder); vp, up, bp = chain(tp, 248.5, a.folder)
        fres.append((fam, size, um - ref, up - ref))
        print(line(f"{fam} -{size:.1f} %", tm, vm, um, ref) + f"  [{bm}]")
        print(line(f"{fam} +{size:.1f} %", tp, vp, up, ref) + f"  [{bp}]")

    fig, axs = plt.subplots(2, 2, figsize=(F.COL1, 3.2))
    fig.subplots_adjust(wspace=0.12, hspace=0.55)
    spec = [("amp", "RF amplitude error (%)", "a", (-0.6, 0.6)), ("phase", "Injection phase offset (deg)", "b", (-5, 5)),
            ("gun", "Gun voltage error (kV)", "c", (-3, 3))]
    for ax, (key, xl, pl, xlim) in zip([axs[0, 0], axs[0, 1], axs[1, 0]], spec):
        pts = sorted(res[key] + [(0.0, 0.0)])
        ax.axhline(0, color=F.REF, lw=0.5); ax.axhline(-1, color=F.GREY, lw=0.6, ls="--")
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=F.ON, ms=3.5)
        ax.set_xlim(*xlim); ax.set_xlabel(xl)
        F.panel_label(ax, pl, x=0.04, y=0.96)
    ax = axs[1, 1]
    x = np.arange(len(fres))
    ax.axhline(0, color=F.REF, lw=0.5); ax.axhline(-1, color=F.GREY, lw=0.6, ls="--")
    ax.plot(x - 0.12, [f[2] for f in fres], "v", color=F.OFF, ms=4, label="field low")
    ax.plot(x + 0.12, [f[3] for f in fres], "^", color=F.ON, ms=4, label="field high")
    ax.set_xticks(x); ax.set_xticklabels([f"{f[0]}\n$\\pm${f[1]:.1f}%" for f in fres], fontsize=6)
    ax.set_xlim(-0.5, len(fres) - 0.5)
    ax.legend(loc="lower right", fontsize=6, handletextpad=0.2)
    F.panel_label(ax, "d", x=0.04, y=0.96)
    lo = min(-4.5, min(p[1] for k in res for p in res[k]) - 0.3)
    for axx in axs.flat:
        axx.set_ylim(lo, 2.5)
    axs[0, 1].set_yticklabels([]); axs[1, 1].set_yticklabels([])
    axs[0, 0].set_ylabel("Change (points)"); axs[1, 0].set_ylabel("Change (points)")
    axs[0, 0].text(0.55, -1.0, "one point", fontsize=6, va="bottom", ha="right", color="#52514e",
                   transform=axs[0, 0].get_yaxis_transform())
    F.save(fig, "fig_tolerances", a.out)


if __name__ == "__main__":
    main()
