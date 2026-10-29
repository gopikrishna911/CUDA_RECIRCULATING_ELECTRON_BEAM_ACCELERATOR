#!/usr/bin/env python3
"""scan_run.py -- run a parameter grid through the tracker and rank the results.

Every point runs  ./recirc_tracker scan <base> name=value ...  and keeps its log
(scan_<tag>__name=value__....log). A point whose log already holds a finished summary is
NOT rerun, so an interrupted scan just resumes. Results are ranked by the cumulative
transmission at the last pass tracked (ties: higher final energy).

Example -- solenoid first, then phase at the best solenoid setting:
  python3 scan_run.py --tag ni  --vary ni=1900,2000,2100,2200,2301
  python3 scan_run.py --tag phi --vary phi=244,247,250,253,256 --set ni=2100
"""
import argparse, itertools, os, re, subprocess, sys, time

BASE=("seam=1 step=10 edge=0 map=magnet1_pc06_ni2209.mag map2=m2_e6_5.mag "
      "solve=16 emit=10 r0=6 bin=cavity_field_ap20.0_pipe25.0_pat10-18_ICclosed.bin "
      "aplens=1 m1close=1 wall=1")

ROW=re.compile(r"^\s+(pass 1|M(\d) \+ pass\s+(\d+))\s+(.*)$")
def parse(log):
    """-> dict with rows [(label, E_out, cumulative, slip)], or None if unfinished"""
    try: txt=open(log).read()
    except OSError: return None
    if "RECIRCULATION SUMMARY" not in txt: return None
    block=txt.split("RECIRCULATION SUMMARY",1)[1].split("beam at each magnet",1)[0]
    rows=[]
    for ln in block.splitlines():
        m=ROW.match(ln)
        if not m: continue
        pct=[float(x) for x in re.findall(r"([-\d.]+)%",m.group(4))]
        nums=[float(x) for x in re.findall(r"[-+]?\d+\.\d+",m.group(4).split("(")[0])]
        cum=pct[-1]
        k=len(nums)-1-nums[::-1].index(cum) if cum in nums else -1     # LAST match (pass 1 repeats it)
        eout=nums[k-1] if k>0 else float("nan")
        slip=nums[-1] if m.group(2) and nums[-1]!=cum else float("nan")
        rows.append((m.group(1).replace("  "," "),eout,cum,slip))
    q=re.search(r"bunch: .*?([\d.]+) nC",txt)
    return {"rows":rows,"charge":float(q.group(1)) if q else float("nan")} if rows else None

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag",required=True,help="name for this scan's logs")
    ap.add_argument("--vary",action="append",default=[],help="name=v1,v2,... (repeat for a grid)")
    ap.add_argument("--set",action="append",default=[],help="fixed extra name=value")
    ap.add_argument("--npass",type=int,default=4); ap.add_argument("--ninj",type=int,default=250)
    ap.add_argument("--base",default=BASE,help="fixed arguments (default: current realistic model)")
    ap.add_argument("--exe",default="./recirc_tracker")
    ap.add_argument("--dry",action="store_true",help="print the commands only")
    a=ap.parse_args()
    axes=[(v.split("=",1)[0],v.split("=",1)[1].split(",")) for v in a.vary]
    fixed=" ".join(a.set)
    results=[]
    for combo in itertools.product(*[vals for _,vals in axes]):
        pts=[f"{n}={v}" for (n,_),v in zip(axes,combo)]
        log=f"scan_{a.tag}__"+"__".join(pts)+".log"
        cmd=f"{a.exe} scan {a.base} npass={a.npass} ninj={a.ninj} {fixed} {' '.join(pts)}"
        r=parse(log)
        if r is None:
            if a.dry: print(cmd); continue
            print(f"[run] {' '.join(pts)}  ...",end="",flush=True); t0=time.time()
            with open(log,"w") as f: subprocess.run(cmd.split(),stdout=f,stderr=subprocess.STDOUT)
            r=parse(log); print(f" {time.time()-t0:.0f} s")
        else: print(f"[done already] {' '.join(pts)}")
        if r is None: print(f"   *** no summary in {log} -- check it"); continue
        results.append((pts,r))
    if a.dry or not results: return
    last=lambda r: r["rows"][-1]
    results.sort(key=lambda x:(last(x[1])[2],last(x[1])[1]),reverse=True)
    lab=[row[0] for row in results[0][1]["rows"]]
    print(f"\nRANKED by cumulative transmission after {lab[-1]}  (ninj={a.ninj}; charge check in nC)")
    print("  "+"setting".ljust(26)+"".join(f"{l:>14}" for l in lab)+"   E_out[keV]  M1 slip  charge")
    for pts,r in results:
        m1=[row for row in r["rows"] if row[0].startswith("M1")]
        print("  "+" ".join(pts).ljust(26)+"".join(f"{row[2]:13.2f}%" for row in r["rows"])
              +f"   {last(r)[1]:9.1f}  {(m1[0][3] if m1 else float('nan')):+6.2f}  {r['charge']:.2f}")
    with open(f"scan_{a.tag}_summary.csv","w") as f:
        f.write("setting,"+",".join(lab)+",E_out_keV,M1_slip_deg\n")
        for pts,r in results:
            m1=[row for row in r["rows"] if row[0].startswith("M1")]
            f.write(" ".join(pts)+","+",".join(f"{row[2]:.3f}" for row in r["rows"])
                    +f",{last(r)[1]:.1f},{(m1[0][3] if m1 else float('nan')):.2f}\n")
    print(f"\n  written: scan_{a.tag}_summary.csv")

if __name__=="__main__": main()
