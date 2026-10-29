#!/usr/bin/env bash
# production_runs.sh -- the selected operating point on the field models: the fgm chain (quarter resolution,
# interaction on, four rounds) and the production pair prodg_xon / prodg_xoff (5.5 M macroparticles, ninj=3550,
# space charge in every pass, with dumps). Run from the repository root:
#   bash runs/production_runs.sh > production_runs.txt 2>&1
#
# Round a of the fgm chain took its sources from fm1d, the last round of the earlier CST-map chain at the same
# point. To start from scratch, use the dump of any converged run at this point, or a crossing-off run
# (e.g. the cmpmod line of blockAg_runs.sh with --set dump=fgm0) and xsrc=fgm0: the chain converges to the same
# steady state under the steady-state rule (README).

python3 scan_run.py --tag fgma --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set xsrc=fm1d --set xninj=250 --set xnsrc=5000 --set dump=fgma --vary phi=251.5
python3 scan_run.py --tag fgmb --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set xsrc=fgma --set xninj=250 --set xnsrc=5000 --set dump=fgmb --vary phi=251.5
python3 scan_run.py --tag fgmc --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set xsrc=fgmb --set xninj=250 --set xnsrc=5000 --set dump=fgmc --vary phi=251.5
python3 scan_run.py --tag fgmd --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set xsrc=fgmc --set xninj=250 --set xnsrc=5000 --set dump=fgmd --vary phi=251.5

python3 scan_run.py --tag prodg_xon --npass 10 --ninj 3550 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set sc_hi=1 --set profile --set xsrc=fgmd --set xninj=250 --set xnsrc=5000 --set dump=prodg_xon --vary phi=251.5
python3 scan_run.py --tag prodg_xoff --npass 10 --ninj 3550 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set sc_hi=1 --set profile --set dump=prodg_xoff --vary phi=251.5
