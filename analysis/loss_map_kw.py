#!/usr/bin/env python3
"""loss_map_kw.py -- lost beam power by stage and region, in kW, from tracker logs.

The dumps hold survivors only, so the losses come from the log. Counts, best source first:
  * per pass: the last progress line of the pass ("exit N  lost pipe/entry/bore/exit a/b/c/d").
    When exit + a + b + c + d equals the injected count the pass is EXACT and those counts are
    used. Otherwise (the pass finished after the last progress update) the LOSSES line is used
    (% of the particles injected into that pass, 0.1 % rounding), rescaled to the exact number
    lost; the size of that correction is printed.
  * exits of pass k: the "[magnet_fieldmap] mag k-1: staged A / B" line (B), else the exit
    dump's record count, else the summary's cumulative %.
  * per magnet: the same line's "lost: gap= radial= off-axis= no-exit= runaway=" counts.
  * energies and the gun count from the RECIRCULATION SUMMARY.
Each loss is charged at the energy where it happens:
    drift-pipe, ENTRY-hole, refl   -> energy entering the pass (50 keV for pass 1)
    bore (inner conductor, no RF)  -> energy at the cavity centre: the mean of the centre dump
                                      when --dump is given, else the mean of entry and exit
    EXIT-hole                      -> energy leaving the pass
    other                          -> energy at the centre (location not recorded)
    magnet k                       -> energy leaving pass k
These are the survivors' mean energies. Lost particles are often off-energy (mostly low), so
the map is an upper estimate. Power = (lost / gun particles) x I_avg x E, I_avg = ipeak/6
(a 60-degree bunch every RF period): 0.96 A gives 160 mA, so 1 % at 1 MeV is 1.6 kW.

Usage:  python3 loss_map_kw.py scan_prod_xon__sc_hi=1.log scan_prod_xoff__sc_hi=1.log \
            --dump prod_xon prod_xoff
Output: a table per log, a side-by-side summary, and <log>_lossmap.csv per log.
"""
import argparse, csv, os, re, sys
import numpy as np

MC2 = 510.99895
RE_TOT = re.compile(r"cumulative = fraction of all (\d+) particles")
RE_P1 = re.compile(r"^\s+pass 1\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)\s+([\d.]+)%")
RE_MR = re.compile(r"^\s+M(\d) \+ pass\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s*->\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)%"
                   r"\s+([\d.]+)\s+([\d.]+)%")
RE_PASS = re.compile(r"PASS (\d+): staged (\d+), injected (\d+)")
RE_TRANS = re.compile(r"trans=([\d.]+)%\s+E=([\d.]+)")
RE_LOSS = re.compile(r"LOSSES: drift-pipe ([\d.]+)% \| ENTRY-hole ([\d.]+)% \| bore ([\d.]+)% \| "
                     r"EXIT-hole ([\d.]+)% \| other ([\d.]+)% \| refl ([\d.]+)%")
RE_PROG = re.compile(r"\[(?:shot|pass\d+)\]\s+\d+%\s+exit (\d+)\s+lost pipe/entry/bore/exit (\d+)/(\d+)/(\d+)/(\d+)")
RE_MAG = re.compile(r"\[magnet_fieldmap\] mag (\d+): staged (\d+) / (\d+)\s+\(lost: gap=(\d+)\s+radial=(\d+)"
                    r"\s+off-axis=(\d+)\s+no-exit=(\d+)\s+runaway=(\d+)\)")
RE_DUMPX = re.compile(r"\[dump\] \S+_p(\d+)_exit\.bin\s+(\d+) records")
REGIONS = ["drift-pipe", "ENTRY-hole", "bore", "EXIT-hole", "other", "refl"]
MAGREG = ["gap", "radial", "off-axis", "no-exit", "runaway"]


def centre_energy(prefix, k):
    fn = f"{prefix}_p{k:02d}_centre.bin"
    if not os.path.exists(fn):
        return None
    with open(fn, "rb") as f:
        n, ncol = np.fromfile(f, dtype=np.int32, count=2)
        np.fromfile(f, dtype=np.float64, count=2)
        r = np.fromfile(f, dtype=np.float64, count=int(n) * int(ncol)).reshape(int(n), int(ncol))
    p = np.sqrt((r[:, 3:6] ** 2).sum(1)) / 299792458.0
    return float(((np.sqrt(1 + p ** 2) - 1) * MC2).mean())


def parse(log):
    txt = open(log).read()
    lines = txt.splitlines()
    m = RE_TOT.search(txt)
    if not m:
        sys.exit(f"{log}: no RECIRCULATION SUMMARY (cumulative = fraction of all N particles)")
    ntot = int(m.group(1))
    summ = txt.split("RECIRCULATION SUMMARY", 1)[1].split("beam at each magnet", 1)[0]
    E_in, E_out, cum = {}, {}, {}
    for ln in summ.splitlines():
        a = RE_P1.match(ln)
        if a:
            E_in[1], E_out[1], cum[1] = float(a.group(1)), float(a.group(3)), float(a.group(4))
        b = RE_MR.match(ln)
        if b:
            k = int(b.group(2))
            E_in[k], E_out[k], cum[k] = float(b.group(3)), float(b.group(8)), float(b.group(9))
    # pass blocks; pass 1 has no PASS line: take the LOSSES line before PASS 2 whose trans= matches
    cur, staged, injected, losses, p1cand, last_trans, prog = 1, {}, {}, {}, [], None, None
    exits, maglost = {}, {}
    for ln in lines:
        p = RE_PROG.findall(ln)
        if p:
            prog = [int(x) for x in p[-1]]
        g = RE_MAG.search(ln)
        if g:
            k = int(g.group(1)) + 1                     # mag 0 = M1, fed by pass 1
            exits[k] = int(g.group(3))
            maglost[k] = [int(x) for x in g.groups()[3:]]
            continue
        d = RE_DUMPX.search(ln)
        if d:
            exits.setdefault(int(d.group(1)), int(d.group(2)))
            continue
        a = RE_PASS.search(ln)
        if a:
            cur = int(a.group(1)); staged[cur] = int(a.group(2)); injected[cur] = int(a.group(3))
            continue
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
    for k in cum:                                       # exits not printed anywhere: summary %
        exits.setdefault(k, round(cum[k] / 100.0 * ntot))
    return ntot, E_in, E_out, cum, staged, injected, losses, exits, maglost


def lossmap(log, prefix, ipeak):
    ntot, E_in, E_out, cum, staged, injected, losses, exits, maglost = parse(log)
    I_mA = ipeak * 1000.0 / 6.0
    kw = lambda n, E_keV: n / ntot * I_mA * E_keV / 1000.0
    passes = sorted(k for k in losses if k in cum)
    rows, notes = [], []
    for k in passes:
        Ein = 50.0 if k == 1 else E_in[k]
        Eout = E_out[k]
        Ec = centre_energy(prefix, k) if prefix else None
        Ec_src = "dump" if Ec is not None else "mid"
        if Ec is None:
            Ec = 0.5 * (Ein + Eout)
        lost = injected[k] - exits[k]
        pct, prog = losses[k]
        if prog is not None and prog[0] == exits[k] and prog[0] + sum(prog[1:]) == injected[k]:
            n_reg = np.array(prog[1:] + [0, 0], dtype=float)  # other and refl are 0 when this closes
            notes.append(f"pass {k}: EXACT (progress counts close on {injected[k]} injected)")
            src_n = "exact"
        else:
            raw = np.array(pct) / 100.0 * injected[k]
            scale = lost / raw.sum() if raw.sum() > 0 else 0.0
            n_reg = raw * scale
            notes.append(f"pass {k}: from LOSSES %, regions sum to {raw.sum():.0f}, lost {lost} (rescale {scale:.4f})")
            src_n = "pct"
        Ereg = dict(zip(REGIONS, [Ein, Ein, Ec, Eout, Ec, Ein]))
        for r, n in zip(REGIONS, n_reg):
            rows.append(dict(stage=f"pass {k}", region=r, E_keV=Ereg[r], n=round(n), lost_pct=100 * n / ntot,
                             kW=kw(n, Ereg[r]), count=src_n,
                             E_src=Ec_src if r in ("bore", "other") else "summary"))
        if k + 1 in staged:
            if k in maglost:
                parts = maglost[k]
                if sum(parts) != exits[k] - staged[k + 1]:
                    notes.append(f"M{k}: lost parts sum {sum(parts)} != exits - staged {exits[k] - staged[k + 1]}")
                src_m = "exact"
            else:
                parts = [0, exits[k] - staged[k + 1], 0, 0, 0]
                src_m = "exits-staged"
            for r, n in zip(MAGREG, parts):
                if n > 0 or r == "radial":
                    rows.append(dict(stage=f"M{k}", region=f"magnet {r}", E_keV=Eout, n=n, lost_pct=100 * n / ntot,
                                     kW=kw(n, Eout), count=src_m, E_src="summary"))
            n = staged[k + 1] - injected[k + 1]          # staged but never injected (normally 0)
            if n > 0:
                rows.append(dict(stage=f"M{k}", region="not injected", E_keV=Eout, n=n, lost_pct=100 * n / ntot,
                                 kW=kw(n, Eout), count="exact", E_src="summary"))
    last = passes[-1]
    out = dict(P_out=kw(exits[last], E_out[last]), P_gun=I_mA * 50.0 / 1000.0,
               I_out=I_mA * exits[last] / ntot, cum=100.0 * exits[last] / ntot, E_out=E_out[last])
    out["P_lost"] = sum(r["kW"] for r in rows)
    out["P_rf"] = out["P_out"] + out["P_lost"] - out["P_gun"]
    nl = sum(r["n"] for r in rows)
    notes.append(f"check: lost {nl} + out {exits[last]} = {nl + exits[last]} vs gun {ntot}")
    return rows, out, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="tracker logs (scan_run.py's scan_<tag>__....log)")
    ap.add_argument("--dump", nargs="*", default=[], help="dump prefix per log, same order (centre energies)")
    ap.add_argument("--ipeak", type=float, default=0.96, help="gun peak current [A]")
    a = ap.parse_args()
    res = {}
    for i, log in enumerate(a.logs):
        pre = a.dump[i] if i < len(a.dump) else None
        rows, out, notes = lossmap(log, pre, a.ipeak)
        res[log] = (rows, out)
        print(f"\n{log}   (I_avg {a.ipeak*1000/6:.0f} mA; % of gun particles; energy at loss in keV)")
        print("  stage      region            E_keV   lost %      kW   count")
        for r in rows:
            if r["lost_pct"] > 0.0005 or r["region"] == "magnet radial":
                print(f"  {r['stage']:9s}  {r['region']:15s} {r['E_keV']:8.0f}  {r['lost_pct']:7.3f}  {r['kW']:7.2f}   {r['count']}")
        print(f"  lost {sum(r['lost_pct'] for r in rows):.2f} % -> {out['P_lost']:.1f} kW | output {out['cum']:.2f} %,"
              f" {out['I_out']:.1f} mA at {out['E_out']/1000:.3f} MeV = {out['P_out']:.1f} kW | gun {out['P_gun']:.1f} kW"
              f" | RF to beam = out + lost - gun = {out['P_rf']:.1f} kW")
        for n in notes:
            print("   ", n)
        fcsv = os.path.splitext(os.path.basename(log))[0] + "_lossmap.csv"
        with open(fcsv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(f"  written: {fcsv}")
    if len(a.logs) >= 2:
        A, B = a.logs[0], a.logs[1]
        stages = []
        for r in res[A][0] + res[B][0]:
            if r["stage"] not in stages:
                stages.append(r["stage"])
        tot = lambda rows, s: sum(r["kW"] for r in rows if r["stage"] == s)
        print(f"\nlost kW by stage:   {os.path.basename(A)}  |  {os.path.basename(B)}")
        for s in stages:
            print(f"  {s:9s}  {tot(res[A][0], s):8.2f}  |  {tot(res[B][0], s):8.2f}")
        print(f"  total      {res[A][1]['P_lost']:8.1f}  |  {res[B][1]['P_lost']:8.1f}")


if __name__ == "__main__":
    main()
