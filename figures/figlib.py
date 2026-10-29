"""figlib.py -- shared style, palette and log/dump readers for the manuscript figures.

Every fig_*.py imports this module; keep it next to them. Figures are written as vector PDF at the
REVTeX two-column sizes (single column 3.375 in, double 7.0 in) with Times-like STIX fonts.

Colour roles, the same in every figure:
  ON    with the interpass interaction (continuous operation)      blue
  OFF   without it (single bunch)                                    orange
  C3    a third series (curved models, a third setting)             aqua
  REF   reference / analytic / tracker baseline                      near-black
Region colours (losses) are a separate fixed set, in a fixed order.
"""
import csv, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------- style
COL1, COL2 = 3.375, 7.0                                    # inches, REVTeX column / page width
ON, OFF, C3, C4, REF, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#1a1a1a", "#8c8c8c"
# regions use hues not taken by the run colours, each with its own marker (secondary encoding)
REGION_COL = {"inner conductor": "#6250d6", "exit aperture": "#008300", "entrance aperture": "#eda100",
              "magnets": "#e87ba4", "other": "#8c8c8c"}


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.direction": "in",
        "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "lines.linewidth": 1.2, "lines.markersize": 4, "legend.frameon": False,
        "axes.grid": False, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })


def panel_label(ax, s, x=0.02, y=0.96, **kw):
    ax.text(x, y, f"({s})", transform=ax.transAxes, ha="left", va="top", fontsize=8, **kw)


def save(fig, name, outdir="."):
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"))
    print(f"  written: {os.path.join(outdir, name)}.pdf (+ .png preview)")


def need(path):
    if not os.path.exists(path):
        sys.exit(f"missing input: {path}")
    return path


# ----------------------------------------------------------------------------- tracker logs
RE_TOT = re.compile(r"cumulative = fraction of all (\d+) particles")
RE_P1 = re.compile(r"^\s+pass 1\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)\s+([\d.]+)%")
RE_MR = re.compile(r"^\s+M(\d) \+ pass\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s*->\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)%"
                   r"\s+([\d.]+)\s+([\d.]+)%\s*([-+\d.]*)")
RE_ENT = re.compile(r"^\s+M(\d)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$")
RE_SIGMA = re.compile(r"^SIGMA (M\d)_(ENTRANCE|EXIT) (.*)$")
RE_PASS = re.compile(r"PASS (\d+): staged (\d+), injected (\d+)")
RE_TRANS = re.compile(r"trans=([\d.]+)%\s+E=([\d.]+)\+-([\d.]+)")
RE_LOSS = re.compile(r"LOSSES: drift-pipe ([\d.]+)% \| ENTRY-hole ([\d.]+)% \| bore ([\d.]+)% \| "
                     r"EXIT-hole ([\d.]+)% \| other ([\d.]+)% \| refl ([\d.]+)%")
RE_PROG = re.compile(r"\[(?:shot|pass\d+)\]\s+\d+%\s+exit (\d+)\s+lost pipe/entry/bore/exit (\d+)/(\d+)/(\d+)/(\d+)")
RE_MAG = re.compile(r"\[magnet_fieldmap\] mag (\d+): staged (\d+) / (\d+)\s+\(lost: gap=(\d+)\s+radial=(\d+)"
                    r"\s+off-axis=(\d+)\s+no-exit=(\d+)\s+runaway=(\d+)\)")
RE_DUMPX = re.compile(r"\[dump\] \S+_p(\d+)_exit\.bin\s+(\d+) records")
RE_PROF = re.compile(r"^\s+([PQ]) ([-\d.]+) ([\d.]+) (\d+) (\d+) ([\d.]+)\s*$")
REGIONS = ["drift-pipe", "ENTRY-hole", "bore", "EXIT-hole", "other", "refl"]


def read(log):
    return open(need(log)).read()


def summary(log):
    """RECIRCULATION SUMMARY -> dict(ntot, stages=[dict(k, E_in, E_out, stage, cum, slip, rho,
    d_an, d_used)], entrance={magnet: (E, y_rms, z_rms, eyn, ezn)})"""
    txt = read(log)
    if "RECIRCULATION SUMMARY" not in txt:
        sys.exit(f"{log}: unfinished (no RECIRCULATION SUMMARY)")
    ntot = int(RE_TOT.search(txt).group(1))
    blk = txt.split("RECIRCULATION SUMMARY", 1)[1]
    head, tail = blk.split("beam at each magnet", 1) if "beam at each magnet" in blk else (blk, "")
    st = []
    for ln in head.splitlines():
        a = RE_P1.match(ln)
        if a:
            st.append(dict(k=1, E_in=float(a.group(1)), stage=float(a.group(2)), E_out=float(a.group(3)),
                           cum=float(a.group(4)), slip=np.nan, rho=np.nan, d_an=np.nan, d_used=np.nan))
        b = RE_MR.match(ln)
        if b:
            st.append(dict(k=int(b.group(2)), E_in=float(b.group(3)), d_an=float(b.group(4)),
                           d_used=float(b.group(5)), rho=float(b.group(6)), stage=float(b.group(7)),
                           E_out=float(b.group(8)), cum=float(b.group(9)),
                           slip=float(b.group(10)) if b.group(10) not in ("", "+", "-") else np.nan))
    ent = {}
    for ln in tail.splitlines():
        m = RE_ENT.match(ln)
        if m:
            ent[f"M{m.group(1)}"] = tuple(float(x) for x in m.groups()[1:])
    return dict(ntot=ntot, stages=st, entrance=ent)


def sigma_lines(log):
    """SIGMA <M>_<ENTRANCE|EXIT> KE s11 s12 s22 s16 s26 s66 s33 s34 s44 -> dict[(magnet, where)] = dict.
    Second moments in m, rad (s16, s26 against delta = dp/p), as the tracker prints them."""
    out = {}
    for ln in read(log).splitlines():
        m = RE_SIGMA.match(ln)
        if not m:
            continue
        v = [float(x) for x in m.group(3).split()]
        KE, s11, s12, s22, s16, s26, s66, s33, s34, s44 = v[:10]
        g = 1 + KE / 510.99895; bg = np.sqrt(g * g - 1)
        # betatron (dispersion removed) horizontal, plain vertical
        b11 = s11 - s16 ** 2 / s66 if s66 > 0 else s11
        b12 = s12 - s16 * s26 / s66 if s66 > 0 else s12
        b22 = s22 - s26 ** 2 / s66 if s66 > 0 else s22
        ey = np.sqrt(max(b11 * b22 - b12 ** 2, 0)); ez = np.sqrt(max(s33 * s44 - s34 ** 2, 0))
        out[(m.group(1), m.group(2).lower())] = dict(
            KE=KE, bg=bg, y_rms=np.sqrt(s11), z_rms=np.sqrt(s33), yp_rms=np.sqrt(s22), zp_rms=np.sqrt(s44),
            delta_rms=np.sqrt(s66), eyn=bg * ey * 1e6, ezn=bg * ez * 1e6, ey=ey * 1e6, ez=ez * 1e6)
    return out


def pass_losses(log):
    """Per pass: injected, exit records, loss counts per region (exact when the progress counts close),
    and the per-magnet lost counts. Same rules as loss_map_kw.py."""
    txt = read(log); lines = txt.splitlines()
    S = summary(log); ntot = S["ntot"]; cum = {s["k"]: s["cum"] for s in S["stages"]}
    cur, staged, injected, losses, p1cand, last_trans, prog = 1, {}, {}, {}, [], None, None
    exits, maglost = {}, {}
    for ln in lines:
        p = RE_PROG.findall(ln)
        if p:
            prog = [int(x) for x in p[-1]]
        g = RE_MAG.search(ln)
        if g:
            k = int(g.group(1)) + 1
            exits[k] = int(g.group(3)); maglost[k] = [int(x) for x in g.groups()[3:]]
            continue
        d = RE_DUMPX.search(ln)
        if d:
            exits.setdefault(int(d.group(1)), int(d.group(2))); continue
        a = RE_PASS.search(ln)
        if a:
            cur = int(a.group(1)); staged[cur] = int(a.group(2)); injected[cur] = int(a.group(3)); continue
        t = RE_TRANS.search(ln)
        if t:
            last_trans = float(t.group(1)); continue
        l = RE_LOSS.search(ln)
        if l:
            v = ([float(x) for x in l.groups()], prog)
            if cur == 1:
                p1cand.append((last_trans, v))
            else:
                losses[cur] = v
            prog = None
    if 1 in cum and p1cand:
        losses[1] = min(p1cand, key=lambda c: abs((c[0] if c[0] is not None else -1e9) - cum[1]))[1]
    injected[1] = ntot
    for k in cum:
        exits.setdefault(k, round(cum[k] / 100.0 * ntot))
    out = {}
    for k in sorted(losses):
        if k not in cum:
            continue
        lost = injected[k] - exits[k]
        pct, pr = losses[k]
        if pr is not None and pr[0] == exits[k] and pr[0] + sum(pr[1:]) == injected[k]:
            n = dict(zip(REGIONS, pr[1:] + [0, 0]))
        else:
            raw = np.array(pct) / 100.0 * injected[k]; sc = lost / raw.sum() if raw.sum() > 0 else 0.0
            n = dict(zip(REGIONS, raw * sc))
        out[k] = dict(injected=injected[k], exits=exits[k], regions=n,
                      magnet=maglost.get(k), staged_next=staged.get(k + 1))
    return ntot, out


def lost_by_stage(log):
    """-> list of (stage label, dict(region -> lost particles)), stages 'pass k' and 'Mk' in beam order,
    regions merged to: inner conductor, entrance aperture, exit aperture, magnets, other."""
    ntot, P = pass_losses(log)
    rows = []
    for k in sorted(P):
        r = P[k]["regions"]
        rows.append((f"{k}", {"inner conductor": r["bore"], "entrance aperture": r["ENTRY-hole"],
                               "exit aperture": r["EXIT-hole"],
                               "other": r["drift-pipe"] + r["other"] + r["refl"]}))
        if P[k]["staged_next"] is not None:
            m = P[k]["magnet"]
            nm = sum(m) if m is not None else P[k]["exits"] - P[k]["staged_next"]
            rows.append((f"M{k}", {"magnets": nm}))
    return ntot, rows


def profile(log):
    """--set profile blocks -> {'P': [(x, rt_rms_mm, n, lost, ap_mm)], 'Q': [[...] per pass >= 2]}"""
    P, Q, cur = [], [], None
    for ln in read(log).splitlines():
        if "PROFILE  x[m]" in ln:
            cur = P; continue
        if "PROFILE2  x[m]" in ln:
            Q.append([]); cur = Q[-1]; continue
        m = RE_PROF.match(ln)
        if m and cur is not None:
            cur.append(tuple(float(x) for x in m.groups()[1:]))
        elif cur is not None and ln.strip() and not ln.lstrip().startswith(("P ", "Q ")):
            cur = None
    return dict(P=np.array(P), Q=[np.array(q) for q in Q])


def steady(vals, small=0.1):
    """Steady state of an iterated crossing-on point from its rounds (the paper's rule), applied to
    the last three rounds a, b, c with d1 = b - a, d2 = c - b:
      both changes under `small` (0.1 point)            -> c          branch 'c, both <0.1'
      changes in the same direction                      -> c          branch 'c, same sign'
      alternating and |d2| <= 0.5 |d1|                   -> Aitken     branch 'Aitken'
      alternating more slowly                            -> (b + c)/2  branch 'mean(b,c)'
    Fewer than three rounds: the last one ('1 run' / '2 rounds'). Returns (value, branch)."""
    vals = list(vals)
    if not vals:
        return np.nan, "none"
    if len(vals) < 3:
        return vals[-1], "1 run" if len(vals) == 1 else "2 rounds"
    a, b, c = vals[-3:]
    d1, d2 = b - a, c - b
    if abs(d1) < small and abs(d2) < small:
        return c, "c, both <0.1"
    if d1 * d2 >= 0:
        return c, "c, same sign"
    if abs(d2) <= 0.5 * abs(d1):
        return c - d2 * d2 / (d2 - d1), "Aitken"
    return 0.5 * (b + c), "mean(b,c)"


# ----------------------------------------------------------------------------- summary CSVs
def summary_csv(tag, folder="."):
    """scan_<tag>_summary.csv (scan_run.py) -> list of rows dict(setting, params, labels, cum, E_out, slip).
    cum: cumulative transmission (%) after each stage, in beam order."""
    fn = os.path.join(folder, f"scan_{tag}_summary.csv")
    rows = list(csv.reader(open(need(fn))))
    labels = [s.strip() for s in rows[0][1:-2]]
    out = []
    for r in rows[1:]:
        if len(r) != len(rows[0]):
            continue
        setting = r[0].strip()
        params = dict(p.split("=", 1) for p in setting.split() if "=" in p)
        out.append(dict(setting=setting, params=params, labels=labels,
                        cum=np.array([float(x) for x in r[1:-2]]), E_out=float(r[-2]), slip=float(r[-1])))
    return out


def has_csv(tag, folder="."):
    return os.path.exists(os.path.join(folder, f"scan_{tag}_summary.csv"))


def csv_row(tag, folder=".", **match):
    """the one row of scan_<tag>_summary.csv whose setting matches name=value (numbers compared as numbers)"""
    rows = summary_csv(tag, folder)
    def ok(r):
        for k, v in match.items():
            if k not in r["params"]:
                return False
            try:
                if abs(float(r["params"][k]) - float(v)) > 1e-9:
                    return False
            except ValueError:
                if r["params"][k] != str(v):
                    return False
        return True
    sel = [r for r in rows if ok(r)]
    if not match and len(rows) == 1:
        sel = rows
    if len(sel) != 1:
        sys.exit(f"scan_{tag}_summary.csv: {len(sel)} rows match {match or 'nothing given'} "
                 f"(settings: {', '.join(r['setting'] for r in rows)})")
    return sel[0]


def round_tags(base, folder="."):
    """tags of an iterated point: base+a, base+b, ... that exist; else [base] if it is a single run"""
    tags = [base + r for r in "abcdefgh" if has_csv(base + r, folder)]
    if tags:
        return tags
    if has_csv(base, folder):
        return [base]
    sys.exit(f"no scan_{base}[a-h]_summary.csv or scan_{base}_summary.csv in {folder}")


def point(tags, folder=".", **match):
    """steady state of one setting from its rounds (list of tags, or a base name), stage by stage. A tag
    written tag[name=value] takes the row of its summary with that setting instead of `match`.
    -> dict(tags, labels, rounds = array (nround, nstage), value = array per stage, branch per stage,
            final, final_branch, final_rounds)"""
    if isinstance(tags, str):
        tags = round_tags(tags, folder)
    rows = []
    for t in tags:                          # a tag may pick its own row: xit5[xnsrc=20000]
        m = re.match(r"^([^\[]+)\[(.+)\]$", t)
        if m:
            sel = dict(p.split("=", 1) for p in m.group(2).split(";"))
            rows.append(csv_row(m.group(1), folder, **sel))
        else:
            rows.append(csv_row(t, folder, **match))
    labels = rows[-1]["labels"]
    n = min(len(r["cum"]) for r in rows)
    R = np.array([r["cum"][:n] for r in rows])
    vb = [steady(R[:, j]) for j in range(n)]
    return dict(tags=tags, labels=labels[:n], rounds=R, value=np.array([v for v, _ in vb]),
                branch=[b for _, b in vb], final=vb[-1][0], final_branch=vb[-1][1], final_rounds=R[:, -1],
                E_out=rows[-1]["E_out"], slip=rows[-1]["slip"],
                params={k: v for r in rows for k, v in r["params"].items()})


def stage_index(labels, k):
    """column of the stage that ends with pass k ('pass 1', 'M1 + pass 2', ...)"""
    for i, l in enumerate(labels):
        if re.search(rf"pass\s+{k}$", l.strip()):
            return i
    sys.exit(f"no stage for pass {k} in {labels}")


def pairs(spec):
    """'x1:tag1,x2:tag2' -> [(x1, tag1), ...]; a tag may list its rounds explicitly as t1+t2+t3"""
    out = []
    for item in spec.split(","):
        x, t = item.split(":", 1)
        out.append((float(x), t.split("+") if "+" in t else t))
    return out


def describe(p, stage=-1):
    """one-line printout of a point: rounds, branch, value (stage -1 = end to end)"""
    r = ", ".join(f"{x:.2f}" for x in p["rounds"][:, stage])
    t = p["tags"][0] if len(p["tags"]) == 1 else f"{p['tags'][0]}-{p['tags'][-1]}"
    return f"{t:22s} rounds {r:36s} -> {p['value'][stage]:6.2f} %  [{p['branch'][stage]}]"


# ----------------------------------------------------------------------------- dumps
def read_dump(fn):
    with open(need(fn), "rb") as f:
        n, ncol = np.fromfile(f, dtype=np.int32, count=2)
        az, trf = np.fromfile(f, dtype=np.float64, count=2)
        rows = np.fromfile(f, dtype=np.float64, count=int(n) * int(ncol)).reshape(int(n), int(ncol))
    return rows, float(az), float(trf)


def stage_labels(rows):
    return [r[0] for r in rows]
