#!/usr/bin/env bash
# xmode_prod.sh -- one production round at the selected point for each check of the interpass kick, as prodsl_xon
# (rerun_prod.sh): 5.5 M macroparticles (ninj 3550), space charge in every pass, envelope profile, centre and exit dumps.
#   prodx2_xon: rest-frame Poisson grid (xmode=2), sources from fgx2d (the fgx2 chain's last round).
#   prodx1_xon: one rigid Gaussian per pass (xmode=1), sources from fgx1d.
# Point charges: prodsl_xon, 62.70 %. Without the interpass kick: prodg_xoff, 76.42 %.
# Run from work/, after xmode_chains.sh:   bash ../runs/xmode_prod.sh > xmode_prod.txt 2>&1

python3 scan_run.py --tag prodx2_xon --npass 10 --ninj 3550 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set sc_hi=1 --set profile --set xsrc=fgx2d --set xninj=250 --set xnsrc=5000 --set xmode=2 --set dump=prodx2_xon --vary phi=251.5
python3 scan_run.py --tag prodx1_xon --npass 10 --ninj 3550 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set sc_hi=1 --set profile --set xsrc=fgx1d --set xninj=250 --set xnsrc=5000 --set xmode=1 --set dump=prodx1_xon --vary phi=251.5
