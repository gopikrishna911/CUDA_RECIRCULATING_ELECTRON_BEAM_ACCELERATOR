#!/usr/bin/env python3
"""fig_m1.py -- Fig. m1 (Sec. VI A): the real M1 against hard-edge sectors (250.5 deg, without the
interaction, M1 + pass 2 only).

  (a) vertical rms phase-space ellipse at the M1 exit: field map against hard edges at several angles
  (b) the same at the M2 entrance, if the logs print it (runs with npass=2 may stop before M2)
  (c) transmission of the M1 + pass 2 stage against the hard-edge angle, the real M1 as a line

Everything is read from the logs (runs with npass=2 write no summary). The ellipses come from the SIGMA
lines (s33, s34, s44: z in m, z' in rad); the Twiss parameters and geometric emittance are printed, to
compare with Table m1twiss. The stage transmission is the summary's definition, surv x trans:
(staged / N from '[magnet_fieldmap] mag 0: staged S / N') x (pass-2 'trans=' / 100); the split into
M1 and pass-2 losses is printed.

Usage (in the run folder):
  python3 fig_m1.py --map-log scan_M1map__.log --hard "scan_M1hardE__edge=*.log" --extra "5.06:scan_M1hard__.log"
"""
import argparse, glob, re
import numpy as np
import figlib as F
import matplotlib.pyplot as plt


def vsigma(log, where):
    """vertical second moments from the SIGMA line of M1 exit / M2 entrance -> (s33, s34, s44) or None"""
    for ln in F.read(log).splitlines():
        m = F.RE_SIGMA.match(ln)
        if m and (m.group(1), m.group(2)) == where:
            v = [float(x) for x in m.group(3).split()]
            return v[7], v[8], v[9]
    return None


RE_STAGED = re.compile(r"\[magnet_fieldmap\] mag 0: staged (\d+) / (\d+)")
RE_T = re.compile(r"trans=([\d.]+)%")


def m1_stage(log):
    """-> (M1 survival S/N, pass-2 transmission, stage) as fractions, from one npass=2 log"""
    lines = F.read(log).splitlines()
    m = [RE_STAGED.search(l) for l in lines]
    m = [x for x in m if x]
    if not m:
        raise SystemExit(f"{log}: no '[magnet_fieldmap] mag 0: staged S / N' line")
    S, N = (int(x) for x in m[-1].groups())
    i2 = [i for i, l in enumerate(lines) if "PASS 2:" in l]
    if not i2:
        raise SystemExit(f"{log}: no 'PASS 2:' line")
    tr = [float(RE_T.search(l).group(1)) for l in lines[i2[-1]:] if RE_T.search(l)]
    if not tr:
        raise SystemExit(f"{log}: no pass-2 'trans=' line")
    surv, trans = S / N, tr[-1] / 100
    return surv, trans, surv * trans


def ellipse(s33, s34, s44, n=200):
    eps = np.sqrt(max(s33 * s44 - s34 ** 2, 0)); beta = s33 / eps; alpha = -s34 / eps
    t = np.linspace(0, 2 * np.pi, n)
    z = np.sqrt(eps * beta) * np.cos(t); zp = -np.sqrt(eps / beta) * (alpha * np.cos(t) + np.sin(t))
    return z * 1e3, zp * 1e3, alpha, beta, eps * 1e6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map-log", default="scan_M1map__.log", help="log of the field-map M1 run")
    ap.add_argument("--hard", default="scan_M1hardE__edge=*.log", help="hard-edge scan logs, angle from edge=")
    ap.add_argument("--extra", default="5.06:scan_M1hard__.log", help="more hard-edge logs, angle:log,...")
    ap.add_argument("--angles", default="1,2,3,5.06", help="hard-edge angles drawn in (a, b)")
    ap.add_argument("--folder", default="."); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    logs = {}
    for fn in glob.glob(f"{a.folder}/{a.hard}"):
        m = re.search(r"edge=([-+]?\d+(?:\.\d+)?)", fn)
        if m:
            logs[float(m.group(1))] = fn
    for item in filter(None, a.extra.split(",")):
        e, fn = item.split(":", 1)
        logs[float(e)] = F.need(f"{a.folder}/{fn}")
    a.map_log = F.need(f"{a.folder}/{a.map_log}")
    want = [float(x) for x in a.angles.split(",")]
    miss = [w for w in want if not any(abs(w - e) < 1e-6 for e in logs)]
    if miss:
        raise SystemExit(f"no hard-edge log for {miss}; found {sorted(logs)}")
    runs = [("field map", a.map_log, F.REF, "-")]
    cols = ["#9c92e6", "#7d6fe0", "#6250d6", "#3d2d9a"]          # ordered angles: light to dark violet
    for w, col in zip(want, cols):
        e = min(logs, key=lambda q: abs(q - w))
        runs.append((f"hard edge {w:g}$^\\circ$", logs[e], col, "--"))
    wheres = [("M1", "EXIT"), ("M2", "ENTRANCE")]
    have = [all(vsigma(r[1], w) is not None for r in runs) for w in wheres]
    if not have[0]:
        raise SystemExit("no SIGMA M1_EXIT line in " + ", ".join(r[1] for r in runs if vsigma(r[1], wheres[0]) is None))
    npan = 3 if have[1] else 2
    fig, axs = plt.subplots(1, npan, figsize=(F.COL1 if npan == 2 else F.COL2, 2.3 if npan == 2 else 2.2),
                            gridspec_kw=dict(width_ratios=[1] * (npan - 1) + [1.15]))
    fig.subplots_adjust(wspace=0.45 if npan == 2 else 0.32, bottom=0.25)
    print("  vertical Twiss       where       alpha    beta(m)  eps(mm mrad, geometric)")
    for i, w in enumerate(wheres[:npan - 1]):
        ax = axs[i]
        for name, log, col, ls in runs:
            z, zp, al, be, ep = ellipse(*vsigma(log, w))
            ax.plot(z, zp, ls, color=col, lw=0.9 if ls == "-" else 0.8, label=name)
            nm = name.replace("$^\\circ$", " deg")
            print(f"  {nm:18s} {w[0]} {w[1].lower():8s} {al:+7.2f}  {be:7.2f}  {ep:7.2f}")
        ax.set_xlabel("$z$ (mm)"); ax.set_ylabel("$z'$ (mrad)")
        ax.set_title(f"{w[0]} {w[1].lower()}", fontsize=7, pad=2)
        F.panel_label(ax, "ab"[i], x=0.04)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower left", ncol=5 if npan == 3 else 3, fontsize=6,
               bbox_to_anchor=(axs[0].get_position().x0, 0.0), handletextpad=0.3, handlelength=1.8, columnspacing=1.0)

    # (c) stage transmission against the hard-edge angle
    ax = axs[-1]
    print("  M1 + pass 2       M1 survival  pass-2 trans  stage   lost: stage  in M1  in pass 2 (% of M1 entrants)")
    pts = []
    for name, e, log in [("field map", None, a.map_log)] + [(f"hard edge {e:g} deg", e, logs[e]) for e in sorted(logs)]:
        sv, tr, st = m1_stage(log)
        print(f"  {name:18s} {100 * sv:9.2f}  {100 * tr:11.1f}  {100 * st:6.2f}  {100 * (1 - st):10.2f}  "
              f"{100 * (1 - sv):5.2f}  {100 * sv * (1 - tr):8.2f}")
        if e is None:
            st_map = 100 * st
        else:
            pts.append((e, 100 * st))
    ax.axhline(st_map, color=F.REF, lw=0.9, label="field map")
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o--", color=F.C4, ms=3, mfc="white", lw=0.8, label="hard edge")
    ax.axvline(5.06, color=F.GREY, lw=0.5, ls=":")
    ax.text(5.0, 0.04, "5.06$^\\circ$", transform=ax.get_xaxis_transform(), fontsize=5.5, ha="right", color=F.GREY)
    ax.set_xlabel("Hard-edge angle (deg)"); ax.set_ylabel("M1 + pass 2 (%)")
    ax.legend(loc="lower center", fontsize=5.5, handletextpad=0.3)
    F.panel_label(ax, "abc"[npan - 1], x=0.82)
    F.save(fig, "fig_m1", a.out)


if __name__ == "__main__":
    main()
