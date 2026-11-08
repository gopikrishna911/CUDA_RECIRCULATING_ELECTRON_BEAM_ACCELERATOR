#!/usr/bin/env bash
# rerun_cpu.sh -- CPU analyses on the fixed-kernel dumps (lab-frame softening); every crossing_dump.py / kick_split.py
# call has --soft-lab. Run each part once its inputs exist.
# Run from work/:   bash ../runs/rerun_cpu.sh > rerun_cpu.txt 2>&1

# P1. Production at the selected point (after prodsl_xon): Figs. persource, interpass (a), emittance, losses, layout;
#     Tables lens and stages; Secs. V B-V E
python3 ../analysis/crossing_dump.py --prefix prodsl_xon --ninj 3550 --soft-lab > crossing_prodsl.txt
python3 ../analysis/kick_split.py --prefix prodsl_xon --ninj 3550 --soft-lab > kicksplit_prodsl.txt
python3 ../analysis/emittance_by_pass.py --prefix prodsl_xon prodg_xoff --ninj 3550 > emittance_prodsl.txt
python3 ../analysis/loss_map_kw.py "scan_prodsl_xon__phi=251.5.log" "scan_prodg_xoff__phi=251.5.log" --dump prodsl_xon prodg_xoff > lossmap_prodsl.txt
./beam_path final_mx.mfz "scan_prodsl_xon__phi=251.5.log" m1g_e5_5x.mag 97.2 m2g_e8_5x.mag 167.7 m3g_e9_0x.mag 170.5 0.012 0.009 0.006 > beam_path_slx.csv
python3 ../analysis/persource_numbers.py prodsl_xon > persource_prodsl.txt

# P2. CST-map production with the interaction (after prodnsl_xon): Sec. III B emittances, Appendix B model-minus-map
python3 ../analysis/emittance_by_pass.py --prefix prodnsl_xon prodn_xoff --ninj 3550 > emittance_prodnsl.txt

# P3. Baseline and checks (after x248sle and the laptop's I1g run): converged baseline kicks, baseline loss map
#     (Sec. VI B), first-crossing kick (Sec. III C), the reduced-resolution sources of production
python3 ../analysis/crossing_dump.py --prefix x248sle --ninj 250 --soft-lab > crossing_x248sle.txt
python3 ../analysis/loss_map_kw.py "scan_x248sle__phi=248.5.log" "scan_I1g__phi=248.5.log" --dump x248sle > lossmap_x248sle.txt
python3 ../analysis/crossing_dump.py --prefix xcross1g --ninj 250 --soft-lab > crossing_xcross1g_sl.txt
python3 ../analysis/crossing_dump.py --prefix fgsld --ninj 250 --soft-lab > crossing_fgsld.txt

# P4. Softening test for Sec. III C on the production dumps (about 3 h): lab kernel at 0.5, 0.25, 0.125 mm and
#     5000 sources with two seeds; the old kernel at 0.5 and 0.05 mm for the comparison
mkdir -p soft_test2
cd soft_test2
ln -sf ../prodsl_xon_p*_centre.bin .
python3 ../../analysis/crossing_dump.py --prefix prodsl_xon --ninj 3550 --soft-lab --soft 0.5e-3 --nsrc 20000 > softlab_0.5_n20000.txt
python3 ../../analysis/crossing_dump.py --prefix prodsl_xon --ninj 3550 --soft-lab --soft 0.25e-3 --nsrc 20000 > softlab_0.25.txt
python3 ../../analysis/crossing_dump.py --prefix prodsl_xon --ninj 3550 --soft-lab --soft 0.125e-3 --nsrc 20000 > softlab_0.125.txt
python3 ../../analysis/crossing_dump.py --prefix prodsl_xon --ninj 3550 --soft-lab --soft 0.5e-3 --nsrc 5000 > softlab_0.5_n5000.txt
python3 ../../analysis/crossing_dump.py --prefix prodsl_xon --ninj 3550 --soft-lab --soft 0.5e-3 --nsrc 5000 --seed 2 > softlab_0.5_n5000_s2.txt
python3 ../../analysis/crossing_dump.py --prefix prodsl_xon --ninj 3550 --soft 0.5e-3 --nsrc 20000 > oldsoft_0.5.txt
python3 ../../analysis/crossing_dump.py --prefix prodsl_xon --ninj 3550 --soft 0.05e-3 --nsrc 20000 > oldsoft_0.05.txt
cd ..

# P5. Implementation test (Sec. III C): bash ../verification/harness/run_harness.sh  (and ... run_harness.sh old)
