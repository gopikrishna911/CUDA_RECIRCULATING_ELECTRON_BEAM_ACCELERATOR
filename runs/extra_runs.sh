#!/usr/bin/env bash
# extra_runs.sh -- single runs added after the blocks. Run from the repository root:
#   bash runs/extra_runs.sh > extra_runs.txt 2>&1

# Field past the sleeve ends faded (python3 field_models/shield_maps.py first), selected point, crossing off.
# Reference: cmpmod in blockAg_runs.sh.
python3 scan_run.py --tag sleevefg --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x_sh.mag --set map2r=167.7 --set map3=m3g_e9_0x_sh.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --vary phi=251.5

# Shared M3-M9 map without per-orbit placement, CST maps, built machine at 250.5 deg, crossing off.
# Reference: f3cstg in lapC1_runs.sh. The same with the field models is M2ag in lapC1_runs.sh.
python3 scan_run.py --tag M2acstg --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1f_e5_5c.mag --set map2=m2fine_e8_5c.mag --set map3=m3fine_e9_0c.mag --set phi=250.5 --vary map3r=0

# Rounds d and e of the shi248g chain in deskC2_runs.sh (space charge in passes 3-10, built machine, 248.5 deg).
python3 scan_run.py --tag shi248gd --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set sc_hi=1 --set xsrc=shi248gc --set xninj=250 --set xnsrc=5000 --set dump=shi248gd --vary phi=248.5
python3 scan_run.py --tag shi248ge --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set sc_hi=1 --set xsrc=shi248gd --set xninj=250 --set xnsrc=5000 --set dump=shi248ge --vary phi=248.5
