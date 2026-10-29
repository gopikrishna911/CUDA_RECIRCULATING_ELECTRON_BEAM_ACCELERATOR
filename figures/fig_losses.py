#!/usr/bin/env python3
"""fig_losses.py -- Fig. losses (Sec. IV C): the production pair at the final point.

  (a) cumulative transmission after each pass, continuous operation (interaction on) and single bunch
  (b) particles lost per stage by region, continuous operation, as % of the gun bunch, with the stage
      totals of both runs as bars. Stages in beam order: pass 1, M1, pass 2, ... (magnets between)
  (c) lost beam power per stage, both runs

Losses come from the logs with the rules of loss_map_kw.py (exact progress counts where they close).
Power uses that script's <log>_lossmap.csv when it sits next to the log (energies at the loss point,
centre energies from the dumps); otherwise it is recomputed here with the centre energy taken as the
mean of the entry and exit energies, and a note says so.

Usage:
  python3 fig_losses.py --on "scan_prodf_xon__phi=248.5.log" --off "scan_prodf_xoff__phi=248.5.log"
"""
import argparse, csv, os
import numpy as np
import figlib as F
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ORDER = ["inner conductor", "exit aperture", "entrance aperture", "magnets", "other"]


def power_by_stage(log, ipeak):
    """-> {stage label ('1'..'10', 'M1'..'M9'): kW}"""
    csvf = os.path.splitext(log)[0] + "_lossmap.csv"
    out = {}
    if os.path.exists(csvf):
        for r in csv.DictReader(open(csvf)):
            st = r["stage"].replace("pass ", "")
            out[st] = out.get(st, 0.0) + float(r["kW"])
        return out, f"power from {os.path.basename(csvf)}"
    S = F.summary(log); ntot = S["ntot"]
    E_in = {s["k"]: (50.0 if s["k"] == 1 else s["E_in"]) for s in S["stages"]}
    E_out = {s["k"]: s["E_out"] for s in S["stages"]}
    I_mA = ipeak * 1000 / 6
    _, P = F.pass_losses(log)
    for k, d in P.items():
        r = d["regions"]; Ec = 0.5 * (E_in[k] + E_out[k])
        n_E = (r["drift-pipe"] + r["ENTRY-hole"] + r["refl"]) * E_in[k] + (r["bore"] + r["other"]) * Ec \
            + r["EXIT-hole"] * E_out[k]
        out[str(k)] = n_E / ntot * I_mA / 1000
        if d["staged_next"] is not None:
            nm = sum(d["magnet"]) if d["magnet"] else d["exits"] - d["staged_next"]
            out[f"M{k}"] = nm * E_out[k] / ntot * I_mA / 1000
    return out, f"no {os.path.basename(csvf)}: power recomputed, centre energy = mean of entry and exit"


def xpos(lab):
    return 2 * int(lab[1:]) if lab.startswith("M") else 2 * int(lab) - 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--on", required=True, help="log, interaction on (continuous operation)")
    ap.add_argument("--off", required=True, help="log, interaction off (single bunch)")
    ap.add_argument("--ipeak", type=float, default=0.96)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    S = {k: F.summary(v) for k, v in (("on", a.on), ("off", a.off))}
    L = {k: F.lost_by_stage(v) for k, v in (("on", a.on), ("off", a.off))}
    Pw = {}
    for k, v in (("on", a.on), ("off", a.off)):
        Pw[k], note = power_by_stage(v, a.ipeak)
        print(f"  {k}: {note}")

    fig = plt.figure(figsize=(F.COL2, 2.35))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.35, 1.35], wspace=0.38)
    ax = fig.add_subplot(gs[0])
    for key, col, mk, lab in (("on", F.ON, "o", "continuous"), ("off", F.OFF, "s", "single bunch")):
        st = S[key]["stages"]
        k = [0] + [s["k"] for s in st]; c = [100.0] + [s["cum"] for s in st]
        ax.plot(k, c, mk + "-", color=col, ms=3.2, label=lab)
        ax.annotate(f"{c[-1]:.1f}%", (k[-1], c[-1]), textcoords="offset points", xytext=(0, -5 if key == "on" else 5),
                    fontsize=6.5, ha="right", va="top" if key == "on" else "bottom")
    ax.set_xlim(-0.3, 10.6); ax.set_ylim(55, 101); ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("After pass"); ax.set_ylabel("Cumulative transmission (%)")
    ax.legend(loc="upper right", handletextpad=0.3)
    F.panel_label(ax, "a", x=0.04, y=0.08)

    ax = fig.add_subplot(gs[1])
    ntot, rows = L["on"]
    off = {"inner conductor": -0.28, "exit aperture": 0.0, "entrance aperture": 0.28, "magnets": 0.0,
           "other": 0.0}
    mk = {"inner conductor": "o", "exit aperture": "s", "entrance aperture": "^", "magnets": "D", "other": "v"}
    for reg in ORDER:
        xs, ys = [], []
        for lab, d in rows:
            v = d.get(reg, 0.0) / ntot * 100
            if v > 0:
                xs.append(xpos(lab) + off[reg]); ys.append(v)
        if xs:
            ax.plot(xs, ys, mk[reg], color=F.REGION_COL[reg], ms=3.2 if reg != "magnets" else 2.8, label=reg)
    ntot2, rows2 = L["off"]
    tot2 = [(xpos(lab), sum(d.values()) / ntot2 * 100) for lab, d in rows2]
    tot1 = [(xpos(lab), sum(d.values()) / ntot * 100) for lab, d in rows]
    ax.plot([t[0] for t in tot1], [t[1] for t in tot1], "_", color=F.ON, ms=7, mew=1.0, label="total, continuous")
    ax.plot([t[0] for t in tot2], [t[1] for t in tot2], "_", color=F.OFF, ms=7, mew=1.0,
            label="total, single bunch")
    ax.set_yscale("log"); ax.set_ylim(0.005, 400)
    ax.set_xticks([2 * k - 1 for k in range(1, 11)]); ax.set_xticklabels([str(k) for k in range(1, 11)])
    ax.set_xticks([2 * k for k in range(1, 10)], minor=True)
    ax.set_xlim(0, 20); ax.set_xlabel("Pass (magnets between)")
    ax.set_ylabel("Lost, % of the gun bunch")
    ax.legend(loc="upper right", fontsize=5.6, handlelength=1.0, handletextpad=0.3, ncol=2, columnspacing=0.6,
              borderaxespad=0.3)
    F.panel_label(ax, "b", x=0.03, y=0.08)

    ax = fig.add_subplot(gs[2])
    labs = sorted(set(Pw["on"]) | set(Pw["off"]), key=xpos)
    x = np.array([xpos(l) for l in labs], float)
    ax.bar(x - 0.21, [Pw["on"].get(l, 0) for l in labs], width=0.42, color=F.ON, label="continuous",
           edgecolor="white", linewidth=0.3)
    ax.bar(x + 0.21, [Pw["off"].get(l, 0) for l in labs], width=0.42, color=F.OFF, label="single bunch",
           edgecolor="white", linewidth=0.3)
    ax.set_xticks([2 * k - 1 for k in range(1, 11)]); ax.set_xticklabels([str(k) for k in range(1, 11)])
    ax.set_xticks([2 * k for k in range(1, 10)], minor=True)
    ax.set_xlim(0, 20); ax.set_xlabel("Pass (magnets between)"); ax.set_ylabel("Lost beam power (kW)")
    tot = {k: sum(v.values()) for k, v in Pw.items()}
    ax.set_ylim(0, 1.32 * max(max(Pw["on"].values()), max(Pw["off"].values())))
    ax.legend(loc="upper right", handletextpad=0.3,
              labels=[f"continuous, {tot['on']:.1f} kW", f"single bunch, {tot['off']:.1f} kW"])
    F.panel_label(ax, "c", x=0.03)
    F.save(fig, "fig_losses", a.out)


if __name__ == "__main__":
    main()
