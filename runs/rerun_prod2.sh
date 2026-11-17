#!/usr/bin/env bash
# rerun_prod2.sh -- checks added for the 17 Nov manuscript (Secs. III C and VIII B). Run from work/.
# 1. Second production iteration: prodsl_xon's own centre dumps as the sources (xsrc=prodsl_xon, xninj=3550);
#    otherwise identical to prodsl_xon in rerun_prod.sh. Result: 62.88% against 62.70%.
python3 scan_run.py --tag prodsl2_xon --npass 10 --ninj 3550 --set map=m1g_e5_5x.mag --set mapr=97.2 --set map2=m2g_e8_5x.mag --set map2r=167.7 --set map3=m3g_e9_0x.mag --set map3r=170.5 --set ni=2375 --set ptest=0 --set mexit=1 --set mload=final_mx.mfz --set berr1=0.0060 --set berr2=0.0120 --set berr39=0.0090 --set sc_hi=1 --set profile --set xsrc=prodsl_xon --set xninj=3550 --set xnsrc=5000 --set dump=prodsl2_xon --vary phi=251.5
# 2. Kicks recomputed from the second iteration's own distributions (crossing_prodsl2.txt).
python3 ../analysis/crossing_dump.py --prefix prodsl2_xon --ninj 3550 --soft-lab > crossing_prodsl2.txt
# 3. Thin centre-plane kick against the force spread along the path, on the prodsl_xon dumps (centroid_prodsl.txt).
python3 ../analysis/kick_centroid.py --prefix prodsl_xon --ninj 3550 --passes 1,2 --ntest 20000 --nsrc 5000 > centroid_prodsl.txt
