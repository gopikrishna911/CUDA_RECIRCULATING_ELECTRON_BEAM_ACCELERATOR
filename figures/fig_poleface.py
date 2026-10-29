#!/usr/bin/env python3
"""fig_poleface.py -- Fig. poleface (Secs. VI B and VII C): pole-face response per magnet family, and the
field scans that reach the same plateau (248.5 deg, with the interaction iterated at every point,
quarter resolution).

  (a) built machine, re-closed at each point: transmission against the change of pole angle of M1, M2
      or M3-M9 (reference: the built angles)
  (b) frozen machine: transmission against the M3-M9 field above their trims (M2 at its trim), and
      against the M2 field with M3-M9 at +0.4 %; the band is the plateau the re-angled M3-M9 reach in (a);
      the star is the final operating point (M3-M9 +0.5 %, M2 +0.6 %)

Crossing-on points come from their rounds by the paper's rule; every value used is printed.

Usage (in the run folder):
  python3 fig_poleface.py
"""
import argparse
import figlib as F
import matplotlib.pyplot as plt

ANG = {"M1": "-0.5:m4m1m050,-0.25:m4m1m025,0.25:m4m1p025,0.5:m4m1p050",
       "M2": "-0.5:m4m2m050,-0.25:m4m2m025,0.25:m4m2p025,0.5:m4m2p050",
       "M3–M9": "-0.5:m4m39m050,-0.25:m4m39m025,0.1:m4m39p010,0.25:m4m39p025"}
B39 = ("-0.2:b39m020,-0.1:b39m010,-0.05:b39m005,0.05:b39p005,0.1:b39p010,0.2:b39p020,0.3:b39p030,"
       "0.4:b39p040,0.5:b39p050,0.6:b39p060,0.7:b39p070")
M2 = "0:b39p040,0.2:t3m2p020,0.4:m2bp040,0.6:m2bp060"


def scan(spec, folder, name):
    out = []
    for x, tags in F.pairs(spec):
        p = F.point(tags, folder)
        out.append((x, p["final"]))
        print(f"  {name:8s} {x:+5.2f}: {F.describe(p)}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--built-ref", default="x248"); ap.add_argument("--frozen-ref", default="frz0")
    ap.add_argument("--final", default="fop1")
    ap.add_argument("--b39", default=B39); ap.add_argument("--m2", default=M2)
    ap.add_argument("--folder", default="."); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    pb = F.point(a.built_ref, a.folder); print(f"  built reference: {F.describe(pb)}")
    pf = F.point(a.frozen_ref, a.folder); print(f"  frozen reference: {F.describe(pf)}")
    fig, axs = plt.subplots(2, 1, figsize=(F.COL1, 3.4))
    fig.subplots_adjust(hspace=0.42)

    ax = axs[0]
    plateau = []
    for (fam, spec), col, mk in zip(ANG.items(), (F.C3, F.C4, F.ON), ("s", "^", "o")):
        d = sorted(scan(spec, a.folder, fam) + [(0.0, pb["final"])])
        ax.plot([p[0] for p in d], [p[1] for p in d], mk + "-", color=col, ms=3, lw=0.9, label=fam)
        if fam == "M3–M9":
            plateau = [p[1] for p in d if p[0] < 0]
    ax.axvline(0, color=F.GREY, lw=0.4, ls=":")
    ax.set_xlabel("Pole-angle change (deg)"); ax.set_ylabel("Transmission (%)")
    ax.legend(loc="lower left", fontsize=6, handletextpad=0.3)
    F.panel_label(ax, "a", x=0.9)

    ax = axs[1]
    if plateau:
        ax.axhspan(min(plateau), max(plateau), color=F.GREY, alpha=0.2, lw=0)
        ax.text(-0.2, min(plateau) - 0.15, "plateau of the re-angled M3–M9", fontsize=5.5, color="#52514e", va="top")
    d39 = sorted(scan(a.b39, a.folder, "M3–M9 B") + [(0.0, pf["final"])])
    dm2 = sorted(scan(a.m2, a.folder, "M2 B"))
    ax.plot([p[0] for p in d39], [p[1] for p in d39], "o-", color=F.ON, ms=3, lw=0.9, label="M3–M9 field (M2 at trim)")
    ax.plot([p[0] for p in dm2], [p[1] for p in dm2], "^--", color=F.C4, ms=3, lw=0.9, mfc="white",
            label="M2 field (M3–M9 at +0.4%)")
    pfin = F.point(a.final, a.folder); print(f"  final operating point: {F.describe(pfin)}")
    ax.plot([0.5], [pfin["final"]], "*", color=F.REF, ms=7, label="final point (M3–M9 +0.5%, M2 +0.6%)")
    ax.axvline(0, color=F.GREY, lw=0.4, ls=":")
    ax.set_xlabel("Field above the trim (%)"); ax.set_ylabel("Transmission (%)")
    ax.legend(loc="lower right", fontsize=5.8, handletextpad=0.3)
    F.panel_label(ax, "b", x=0.03)
    F.save(fig, "fig_poleface", a.out)


if __name__ == "__main__":
    main()
