#!/usr/bin/env bash
# cst_compare_runs.sh -- the tracker side of the CST comparison (Sec. VII D, Table VIII): passes 1-2 at the selected
# operating point, one bunch, no interpass sources, without (sc=0) and with (sc=1) space charge; centre and exit dumps.
# Table VIII uses cstcmp_sc1. About 15 min on the RTX A5000.
# Run from work/:   bash ../runs/cst_compare_runs.sh > cst_compare_runs.txt 2>&1
python3 scan_run.py --tag cstcmp_sc0 --npass 2 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set sc=0 --set dump=cstcmp_sc0 --vary phi=251.5
python3 scan_run.py --tag cstcmp_sc1 --npass 2 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set sc=1 --set dump=cstcmp_sc1 --vary phi=251.5
python3 ../analysis/pass12_stats.py cstcmp_sc0 387750 > pass12_cstcmp_sc0.txt
python3 ../analysis/pass12_stats.py cstcmp_sc1 387750 > pass12_cstcmp_sc1.txt
