#!/usr/bin/env bash
# rerun_prod.sh -- DESKTOP, after rerun_desk1.sh. The two production runs with the interaction, fixed kernel (main binary).
# 5.5 M macroparticles (ninj 3550), space charge in every pass, envelope profile, centre and exit dumps.
#   prodsl_xon:  field models, sources from fgsld (the converged fgsl chain).    Old: prodg_xon (sources fgmd).
#   prodnsl_xon: CST maps (curl-corrected), sources from fmsld (desk1's fmsl chain). Old: prodn_xon (sources fm1d).
# Settings as runs/production_runs.sh (checked against the prodg_xon log on 29 Oct); only the tags and sources change.
# The crossing-off pair (prodg_xoff, prodn_xoff) stands.
# Run from work/:   bash ../runs/rerun_prod.sh > rerun_prod.txt 2>&1

python3 scan_run.py --tag prodsl_xon --npass 10 --ninj 3550 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set sc_hi=1 --set profile --set xsrc=fgsld --set xninj=250 --set xnsrc=5000 --set dump=prodsl_xon --vary phi=251.5
python3 scan_run.py --tag prodnsl_xon --npass 10 --ninj 3550 --set map=m1f_e5_5c.mag --set mapr=97.2 --set map2=m2fine_e8_5c.mag --set map2r=167.7 --set map3=m3fine_e9_0c.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set sc_hi=1 --set profile --set xsrc=fmsld --set xninj=250 --set xnsrc=5000 --set dump=prodnsl_xon --vary phi=251.5
