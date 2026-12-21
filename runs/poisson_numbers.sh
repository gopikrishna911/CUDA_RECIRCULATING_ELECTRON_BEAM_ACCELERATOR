#!/usr/bin/env bash
# poisson_numbers.sh -- the paper numbers that come from the runs with the Poisson interpass kick (xmode=2):
# the production run prodx2_xon (with prodg_xoff, which has no interpass kick) and the last rounds of the two
# reduced-resolution chains, fgx2d (selected operating point) and x248x2d (baseline at 248.5 deg).
# Same analyses as rerun_cpu.sh P1 and P3 for prodsl_xon, x248sle and fgsld, with one difference: the kicks are
# recomputed with the tracker's own xmode=2 field code (xkicks, GPU) instead of crossing_dump.py / kick_split.py,
# which use point charges. xkicks_analysis.py writes the same tables and files (<prefix>_crossing.npz,
# <prefix>_kicksplit.csv), so persource_numbers.py and the figure cells read them unchanged.
# Needs work/xkicks (make work/xkicks) and work/beam_path (make verify), and the dumps of xmode_prod.sh, xmode_chains.sh
# and rerun_x2.sh (P5, prodnx2_xon). About 20-30 min, mostly CPU.
# Run from work/:   bash ../runs/poisson_numbers.sh > poisson_numbers.txt 2>&1
mkdir -p poisson_numbers

# 1. Production: kick on every 50th centre record from each source pass separately (Secs. IV A-B, Table lens,
#    Fig. persource, Fig. interpass (a), Table gating, Sec. VII C applied against recalculated)
./xkicks prodx2_xon 3550 2 50 prodx2_xon_x2k > poisson_numbers/xkicks_prodx2.txt
python3 ../analysis/xkicks_analysis.py --prefix prodx2_xon --kicks prodx2_xon_x2k --log "scan_prodx2_xon__phi=251.5.log" > poisson_numbers/kicks_prodx2.txt
python3 ../analysis/persource_numbers.py prodx2_xon > poisson_numbers/persource_prodx2.txt

# 2. Converged reduced-resolution chains: pass-1 kick at the selected point and in the baseline (Sec. V A)
./xkicks fgx2d 250 2 4 fgx2d_x2k > poisson_numbers/xkicks_fgx2d.txt
python3 ../analysis/xkicks_analysis.py --prefix fgx2d --kicks fgx2d_x2k --log "scan_fgx2d__phi=251.5.log" > poisson_numbers/kicks_fgx2d.txt
./xkicks x248x2d 250 2 4 x248x2d_x2k > poisson_numbers/xkicks_x248x2d.txt
python3 ../analysis/xkicks_analysis.py --prefix x248x2d --kicks x248x2d_x2k --log "scan_x248x2d__phi=248.5.log" > poisson_numbers/kicks_x248x2d.txt

# 3. Emittance, size and energy by pass; lost power by stage and region (Secs. III A-B, V A, VIII)
python3 ../analysis/emittance_by_pass.py --prefix prodx2_xon prodg_xoff --ninj 3550 > poisson_numbers/emittance_prodx2.txt
python3 ../analysis/loss_map_kw.py "scan_prodx2_xon__phi=251.5.log" "scan_prodg_xoff__phi=251.5.log" --dump prodx2_xon prodg_xoff > poisson_numbers/lossmap_prodx2.txt
python3 ../analysis/loss_map_kw.py "scan_x248x2d__phi=248.5.log" "scan_I1g__phi=248.5.log" --dump x248x2d > poisson_numbers/lossmap_x248x2d.txt

# 4. Centroid paths through the magnets for Fig. layout
./beam_path final_mx.mfz "scan_prodx2_xon__phi=251.5.log" m1g_e5_5x.mag 97.2 m2g_e8_5x.mag 167.7 m3g_e9_0x.mag 170.5 0.012 0.009 0.006 > beam_path_x2x.csv 2> poisson_numbers/beam_path_x2x.err

# 5. Emittance by pass of the production on the CST maps (rerun_x2.sh P5)
python3 ../analysis/emittance_by_pass.py --prefix prodnx2_xon prodn_xoff --ninj 3550 > poisson_numbers/emittance_prodnx2.txt

# 6. Summaries and log lines the text quotes (phase slips, M1 drift, stage values of the chains)
cp scan_prodx2_xon_summary.csv scan_prodx1_xon_summary.csv scan_prodsl_xon_summary.csv scan_prodg_xoff_summary.csv poisson_numbers/
cp scan_fgx2a_summary.csv scan_fgx2b_summary.csv scan_fgx2c_summary.csv scan_fgx2d_summary.csv poisson_numbers/
cp scan_x248x2a_summary.csv scan_x248x2b_summary.csv scan_x248x2c_summary.csv scan_x248x2d_summary.csv poisson_numbers/
cp scan_cmpmod_summary.csv scan_I1g_summary.csv poisson_numbers/
grep -h "M1 closure\|\[xsrc\]\|slip" "scan_prodx2_xon__phi=251.5.log" > poisson_numbers/prodx2_log_lines.txt
grep -h "M1 closure\|\[xsrc\]\|slip" "scan_prodsl_xon__phi=251.5.log" > poisson_numbers/prodsl_log_lines.txt
echo "poisson_numbers.sh finished"
