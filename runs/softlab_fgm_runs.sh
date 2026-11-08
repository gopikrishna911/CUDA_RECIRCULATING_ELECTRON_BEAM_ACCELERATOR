#!/usr/bin/env bash
# softlab_fgm_runs.sh -- lab-frame softening (recirc_tracker, fixed source: cp = om*(P.P + eps^2) + (b_s.P)^2), selected operating point.
# Quarter resolution, curved-frame models, crossing on, 4 rounds; round a starts from the converged
# old-kernel sources (fgmd), each later round from the previous round's dump.
# Compare by the paper's rule on rounds b-d with fgm (65.51 %); interpass-off reference 76.47 %.
# Same settings as the fgm chain; new tags, so nothing of the old chain is overwritten.
# Run from work/ (needs the fgmd dumps):   bash ../runs/softlab_fgm_runs.sh > softlab_fgm_runs.txt 2>&1

python3 scan_run.py --tag fgsla --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set xsrc=fgmd --set xninj=250 --set xnsrc=5000 --set dump=fgsla --vary phi=251.5
python3 scan_run.py --tag fgslb --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set xsrc=fgsla --set xninj=250 --set xnsrc=5000 --set dump=fgslb --vary phi=251.5
python3 scan_run.py --tag fgslc --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set xsrc=fgslb --set xninj=250 --set xnsrc=5000 --set dump=fgslc --vary phi=251.5
python3 scan_run.py --tag fgsld --npass 10 --ninj 250 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set xsrc=fgslc --set xninj=250 --set xnsrc=5000 --set dump=fgsld --vary phi=251.5
