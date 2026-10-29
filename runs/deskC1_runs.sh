#!/usr/bin/env bash
# deskC1_runs.sh -- for the desktop while the final-point decision is open: block C runs that don't depend on it.
# Built machine (Bnew) on the curved-frame models, 250.5 deg, crossing off, quarter resolution, main binary only.
# N1 (5 runs), N3 (2), N4 converged-solve reference (1), M1 hard edge (1) and its edge scan (5, two passes each).
# About 5 h. N2 and the other N4 points need rebuilt binaries and come later.
# Run in /mnt/d/INJECTOR_CAVITY:   bash deskC1_runs.sh > deskC1_runs.txt 2>&1

# N1. Macroparticle count, space charge in every pass, built machine (Bnew) at 250.5 deg, crossing off
python3 scan_run.py --tag N1g --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set phi=250.5 --set sc_hi=1 --vary ninj=62,125,250,500,1000

# N3. Space-charge refresh interval (16 steps is the reference)
python3 scan_run.py --tag N3g --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set phi=250.5 --vary solve=8,32

# N4 (main binary). Converged solve on the 1 mm cell, 80 sweeps
python3 scan_run.py --tag N4dy1cg --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set phi=250.5 --set sweeps=80

# Fig. m1: hard-edge M1 at the map's own drift and radius (108.0 mm, 97.20 mm), edge 5.06 deg, then the edge scan; M1 + pass 2 only
python3 scan_run.py --tag M1hardg --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map= --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set phi=250.5 --set edge=5.06 --npass 2
python3 scan_run.py --tag M1hardEg --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map= --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set phi=250.5 --vary edge=0,1,2,3,4 --npass 2
