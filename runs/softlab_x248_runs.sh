#!/usr/bin/env bash
# softlab_x248_runs.sh -- lab-frame softening (recirc_tracker, fixed source: cp = om*(P.P + eps^2) + (b_s.P)^2), baseline machine re-closed at 248.5 deg.
# Quarter resolution, curved-frame models, crossing on, 4 rounds; round a starts from the converged
# old-kernel sources (x248gd), each later round from the previous round's dump.
# Compare by the paper's rule on rounds b-d with x248g (59.19 %); interpass-off I1g at 248.5 deg 74.75 %.
# Same settings as the x248g chain; new tags, so nothing of the old chain is overwritten (no msave: bnew248.mfz stays as it is).
# Run from work/ (needs the x248gd dumps):   bash ../runs/softlab_x248_runs.sh > softlab_x248_runs.txt 2>&1

python3 scan_run.py --tag x248sla --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set xsrc=x248gd --set xninj=250 --set xnsrc=5000 --set dump=x248sla --vary phi=248.5
python3 scan_run.py --tag x248slb --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set xsrc=x248sla --set xninj=250 --set xnsrc=5000 --set dump=x248slb --vary phi=248.5
python3 scan_run.py --tag x248slc --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set xsrc=x248slb --set xninj=250 --set xnsrc=5000 --set dump=x248slc --vary phi=248.5
python3 scan_run.py --tag x248sld --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set xsrc=x248slc --set xninj=250 --set xnsrc=5000 --set dump=x248sld --vary phi=248.5
