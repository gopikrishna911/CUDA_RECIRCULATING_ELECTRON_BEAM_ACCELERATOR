#!/usr/bin/env bash
# lapC1_runs.sh -- for the laptop: block C's crossing-off single runs on the built machine (Bnew), curved-frame models.
# Bnew: mexit=1, re-closed at each run's phase, M1 fixed on its CST radius (drift 108.0 mm, rho 97.20 mm), M2-M9
# closed on the beam. Quarter resolution, crossing off. These runs are compared only with each other, so all of them
# stay on the laptop. 19 runs, about 7 h on the desktop.
# Run in ~/INJECTOR_CAVITY on the laptop:   bash lapC1_runs.sh > lapC1_runs.txt 2>&1

# C1. Phase curve without the crossing (I1b on the models): 244.5-254.5 deg; the 248.5 row is the reference for C2, the 250.5 row for C3-C5
python3 scan_run.py --tag I1g --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --vary phi=244.5,246.5,248.5,250.5,252.5,254.5

# C2. Pole-angle errors, one family at a time, +-0.25 deg, at 248.5 deg (reference: I1g row 248.5)
python3 scan_run.py --tag pa1p --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set edge=0.25 --vary phi=248.5
python3 scan_run.py --tag pa1m --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set edge=-0.25 --vary phi=248.5
python3 scan_run.py --tag pa2p --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set edge_hi=0.25 --set edge_m3=-0.25 --vary phi=248.5
python3 scan_run.py --tag pa2m --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set edge_hi=-0.25 --set edge_m3=0.25 --vary phi=248.5
python3 scan_run.py --tag pa39p --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set edge_m3=0.25 --vary phi=248.5
python3 scan_run.py --tag pa39m --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set edge_m3=-0.25 --vary phi=248.5

# C3. Fig. threereps: the CST maps at 250.5 deg, raw and curl-corrected (the models are the I1g row 250.5)
python3 scan_run.py --tag f3rawg --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1f_e5_5.mag --set map2=m2fine_e8_5.mag --set map3=m3fine_e9_0.mag --vary phi=250.5
python3 scan_run.py --tag f3cstg --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1f_e5_5c.mag --set map2=m2fine_e8_5c.mag --set map3=m3fine_e9_0c.mag --vary phi=250.5

# C4. Space charge off, with the profile, and the profile with it on (Fig. spacecharge (a)), 250.5 deg
python3 scan_run.py --tag SC1g --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set profile --set sc=0 --set sc_hi=0 --vary phi=250.5
python3 scan_run.py --tag SC1ong --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set profile --vary phi=250.5

# C5. Shared-map placement (Sec. VI C) and M1 with M1 + pass 2 only (Fig. m1), 250.5 deg
python3 scan_run.py --tag M2ag --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set phi=250.5 --vary map3r=0
python3 scan_run.py --tag M2bg --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set phi=250.5 --set mapr=0 --set map2r=0 --vary map3r=0
python3 scan_run.py --tag M1mapg --npass 10 --ninj 250 --set mapr=97.2 --set map2r=167.7 --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set drift=0.10800417558332537 --set map=m1g_e5_5x.mag --set map2=m2g_e8_5x.mag --set map3=m3g_e9_0x.mag --set phi=250.5 --npass 2
