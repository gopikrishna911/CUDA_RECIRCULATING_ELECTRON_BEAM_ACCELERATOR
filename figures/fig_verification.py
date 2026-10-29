#!/usr/bin/env python3
"""fig_verification.py -- Fig. verification (Sec. III A), from the V1-V3 outputs.

  (a) V1, second half of every pass: V1 minus tracker in the mean gain, paired over survivors and with
      the tracker's definition (lost particles' centre energy included), +- one standard error.
  (b) V1, beta -> 1: integrated minus rigid maximum gain against the entry energy.
  (c) V2, manufactured solution: error of phi and of the interior field against cells per radius.
  (d) V2, charged cylinder: E_r against radius, tracker and Gauss's law.
  (e) V2, 1/gamma^2 on a moving uniform cylinder: exact / tracker against gamma.
  (f) V3, transfer matrices: max |difference| per case, synthetic magnets and the nine real maps.

Usage (in the folder with the outputs):
  python3 fig_verification.py --v1b v1_B.txt --v1b2 v1_B2.txt --v1c v1_C.txt --v2 v2_poisson.txt --v3 v3_matrix.txt
"""
import argparse, re
import numpy as np
import figlib as F
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

FLT = r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?"


def v1b(fn):
    """-> {pass: dict(tr, paired, pse, [tdef, tse])} gains in keV, plus survival."""
    out = {}
    for ln in open(F.need(fn)):
        m = re.match(r"^\s+(\d+)\s+(\d+)\s+(\d+)\s+\|(.*)$", ln)
        if not m:
            continue
        p = int(m.group(1)); cols = m.group(4).split("|")
        g = [float(x) for x in re.findall(FLT, cols[0])]
        d = dict(tr=g[0], paired=g[1], pse=g[2])
        if len(cols) == 5:                                  # v1_B2 layout: gain | trk-def | time | trk-def | surv
            t = [float(x) for x in re.findall(FLT, cols[1])]
            d.update(tdef=t[0], tse=t[1])
            s = [float(x) for x in re.findall(FLT, cols[4])]
        else:                                               # v1_B layout: gain | time | surv
            s = [float(x) for x in re.findall(FLT, cols[2])]
        d.update(surv_tr=s[0], surv_v1=s[1])
        out[p] = d
    return out


def v1c(fn):
    rows = []
    for ln in open(F.need(fn)):
        v = re.findall(FLT, ln)
        if len(v) == 8 and float(v[1]) < 1:
            rows.append([float(x) for x in v])
    return np.array(rows)          # KE, beta, rigid, TTF, integrated, TTF, diff, phase


def v2(fn):
    txt = open(F.need(fn)).read()
    ms = []
    for m in re.finditer(r"^\s+([\d.]+)\s+([\d.]+)\s+(\d+) \| (" + FLT + r")\s+(" + FLT + r")\s+\| (" + FLT +
                         r")\s+(" + FLT + r")\s+(" + FLT + r")", txt, re.M):
        ms.append([float(m.group(i)) for i in (1, 2, 4, 5, 6, 7, 8)])
    gauss = []
    blk = txt.split("V2-2", 1)[1].split("V2-3", 1)[0]
    for m in re.finditer(r"^\s+([\d.]+)\s+(" + FLT + r")\s+(" + FLT + r")\s+([\d.]+)\s+(" + FLT + r")\s*$", blk, re.M):
        gauss.append([float(m.group(i)) for i in (1, 2, 3, 4)])
    gam = []
    blk = txt.split("V2-3", 1)[1]
    for m in re.finditer(r"^\s+(\d+)\s+([\d.]+) \|\s+([\d.]+)\s+([\d.]+)\s+\|\s+([\d.]+)\s+([\d.]+)", blk, re.M):
        gam.append([float(m.group(i)) for i in range(1, 7)])
    return np.array(ms), np.array(gauss), np.array(gam)


def v3(fn):
    txt = open(F.need(fn)).read()
    syn = []
    for m in re.finditer(r"^ (M1-like|M3-M9-like): .*?lambda ([\d.]+) mm.*?max \|tracker - analytic\| = (" + FLT +
                         r") with the fringe correction, (" + FLT + r") without.*?symplectic error (" + FLT +
                         r").*?max \|RK4 - tracker\| = (" + FLT + r")", txt, re.S | re.M):
        syn.append((m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)),
                    float(m.group(6))))
    real = []
    for m in re.finditer(r"^\s+(M\d)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+\|.*\|\s+(" + FLT + r")\s+\|\s+(" + FLT +
                         r")\s*$", txt, re.M):
        real.append((m.group(1), float(m.group(2)), float(m.group(3))))
    return syn, real


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1b", default="v1_B.txt"); ap.add_argument("--v1b2", default="v1_B2.txt")
    ap.add_argument("--v1c", default="v1_C.txt"); ap.add_argument("--v2", default="v2_poisson.txt")
    ap.add_argument("--v3", default="v3_matrix.txt"); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    B, B2, C = v1b(a.v1b), v1b(a.v1b2), v1c(a.v1c)
    MS, GA, GM = v2(a.v2)
    SYN, REAL = v3(a.v3)

    fig, axs = plt.subplots(2, 3, figsize=(F.COL2, 4.3))
    fig.subplots_adjust(wspace=0.42, hspace=0.42)

    # (a) V1 second-half gain
    ax = axs[0, 0]
    ps = sorted(B)
    pair, pse, tdef, tse = [], [], [], []
    for p in ps:
        src = B2[p] if p in B2 else B[p]
        pair.append(src["paired"] - src["tr"]); pse.append(src["pse"])
        if "tdef" in src:
            tdef.append(src["tdef"] - src["tr"]); tse.append(src["tse"])
        elif src["surv_v1"] >= 0.99995:                     # no V1 losses: tracker definition = paired
            tdef.append(pair[-1]); tse.append(pse[-1])
        else:
            tdef.append(np.nan); tse.append(np.nan)
    ps = np.array(ps)
    ax.axvspan(0.5, 2.5, color=F.GREY, alpha=0.15, lw=0)
    ax.text(1.5, 0.97, "space\ncharge", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6,
            color="#52514e")
    ax.axhline(0, color=F.REF, lw=0.5)
    ax.errorbar(ps - 0.12, pair, yerr=pse, fmt="o", mfc="white", mec=F.OFF, ecolor=F.OFF, ms=3.5, lw=0.8,
                capsize=1.5, label="paired, survivors")
    ax.errorbar(ps + 0.12, tdef, yerr=tse, fmt="o", color=F.ON, ms=3.5, lw=0.8, capsize=1.5,
                label="tracker's definition")
    ax.set_xticks(range(1, 11)); ax.set_xlim(0.5, 10.5); ax.set_ylim(-2.6, 1.3)
    ax.set_xlabel("Pass"); ax.set_ylabel("V1 $-$ tracker (keV)")
    ax.legend(loc="lower right", handletextpad=0.3)
    F.panel_label(ax, "a", x=0.80, y=0.96)

    # (b) V1 beta -> 1
    ax = axs[0, 1]
    ax.axhline(0, color=F.REF, lw=0.5)
    ax.plot(C[:, 0] / 1e3, C[:, 6], "o-", color=F.ON, ms=4)
    ax.set_xscale("log"); ax.set_xlim(0.7, 13); ax.set_ylim(-0.7, 0.2)
    ax.set_xticks([1, 2, 5, 10]); ax.set_xticklabels(["1", "2", "5", "10"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Entry energy (MeV)"); ax.set_ylabel("Integrated $-$ rigid (keV)")
    ax.text(0.97, 0.06, f"transit-time factor $\\to$ {C[-1, 3]:.3f}", transform=ax.transAxes, ha="right",
            fontsize=6.5)
    F.panel_label(ax, "b")

    # (c) V2 manufactured solution
    ax = axs[0, 2]
    n = MS[:, 1]
    ax.loglog(n, MS[:, 2], "o-", color=F.ON, label="potential")
    ax.loglog(n, MS[:, 5], "s-", color=F.OFF, label="field, $r<R-2$ mm")
    ax.loglog(n, MS[:, 4], "^--", color=F.GREY, mfc="white", label="field, all nodes")
    ref = MS[0, 2] * (n / n[0]) ** -2
    ax.loglog(n, ref * 0.45, ":", color=F.REF, lw=0.8)
    ax.text(n[1] * 0.92, ref[1] * 0.2, "$\\propto N^{-2}$", fontsize=7, ha="right")
    ax.set_xlabel("Cells per radius $N$"); ax.set_ylabel("Max error (relative)")
    ax.set_xlim(6, 40); ax.set_ylim(1e-4, 1.5)
    ax.set_xticks([7.5, 15, 30]); ax.set_xticklabels(["7.5", "15", "30"]); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.58), handletextpad=0.3)
    F.panel_label(ax, "c")

    # (d) V2 Gauss
    ax = axs[1, 0]
    r = np.linspace(0.05, 30, 400); a_ = 10.0293; Ein = GA[0, 2] / GA[0, 0]       # kV/m per mm inside
    gl = np.where(r < a_, Ein * r, Ein * a_ ** 2 / r)
    ax.plot(r, -gl, "-", color=F.REF, lw=0.9, label="Gauss's law")
    ax.plot(GA[:, 0], -GA[:, 1], "o", color=F.ON, ms=3.5, label="tracker kernels")
    ax.axvline(30, color=F.GREY, lw=0.6, ls="--")
    ax.set_xlim(0, 31); ax.set_ylim(0, 5.0)
    ax.set_xlabel("Radius (mm)"); ax.set_ylabel("$|E_r|$ (kV/m)")
    ax.legend(loc="upper right", handletextpad=0.3)
    ax.text(0.97, 0.06, f"max deviation {np.max(np.abs(GA[:, 3] - 1)) * 100:.2f}%", transform=ax.transAxes,
            ha="right", fontsize=6.5)
    F.panel_label(ax, "d")

    # (e) V2 1/gamma^2
    ax = axs[1, 1]
    sharp, ramp = GM[GM[:, 0] == 0], GM[GM[:, 0] > 0]
    ax.plot(sharp[:, 1], sharp[:, 4], "o-", color=F.ON, label="peak $E_\\parallel$, sharp end")
    ax.plot(ramp[:, 1], ramp[:, 4], "s-", color=F.OFF, label="peak $E_\\parallel$, 20 mm ramp")
    ax.plot(ramp[:, 1], ramp[:, 3], "^-", color=F.C3, label="$E_\\perp$, start of ramp")
    ax.plot(sharp[:, 1], sharp[:, 5], "D-", color=F.REF, ms=3, label="potential drop, both")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1, 25); ax.set_ylim(0.85, 45)
    ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_yticks([1, 2, 5, 10, 20]); ax.set_yticklabels(["1", "2", "5", "10", "20"])
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("$\\gamma$"); ax.set_ylabel("Exact / tracker")
    ax.legend(loc="upper left", handletextpad=0.3, fontsize=6.3)
    F.panel_label(ax, "e", x=0.88)

    # (f) V3
    ax = axs[1, 2]
    lab = [f"{'M1' if s[0].startswith('M1') else 'M3'}, {s[1]:.0f} mm" for s in SYN] + [r[0] for r in REAL]
    x = np.arange(len(lab)); ns = len(SYN)
    ax.semilogy(x[:ns], [s[3] for s in SYN], "o", mfc="white", mec=F.OFF, label="tracker $-$ hard edge, no $\\psi$")
    ax.semilogy(x[:ns], [s[2] for s in SYN], "o", color=F.ON, label="tracker $-$ hard edge with $\\psi$")
    ax.semilogy(x, [s[5] for s in SYN] + [r[2] for r in REAL], "D", color=F.C3, ms=3.2, label="RK4 $-$ tracker")
    ax.semilogy(x, [s[4] for s in SYN] + [r[1] for r in REAL], "x", color=F.REF, ms=3.5, label="symplectic error")
    ax.axvline(ns - 0.5, color=F.GREY, lw=0.6, ls="--")
    ax.text((ns - 1) / 2, 2.2, "synthetic", ha="center", fontsize=6.5)
    ax.text(ns + (len(REAL) - 1) / 2, 2.2, "real maps", ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6, rotation=90)
    ax.set_ylim(1e-5, 5); ax.set_xlim(-0.6, len(lab) - 0.4)
    ax.set_ylabel("Max matrix difference")
    ax.legend(loc="upper right", bbox_to_anchor=(0.985, 0.86), handletextpad=0.1, handlelength=1.2,
              fontsize=5.6, ncol=1, borderaxespad=0.2)
    F.panel_label(ax, "f", x=0.90)
    F.save(fig, "fig_verification", a.out)


if __name__ == "__main__":
    main()
