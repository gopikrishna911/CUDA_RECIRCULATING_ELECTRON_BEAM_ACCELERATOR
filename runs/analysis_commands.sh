#!/usr/bin/env bash
# analysis_commands.sh -- the post-processing behind the kick, loss and emittance numbers, run in work/
# after the runs that write the dumps. CPU only. Outputs as in results/.

# Interpass kick from a run's own centre dumps (crossing_*.txt and <prefix>_crossing.npz)
python3 ../analysis/crossing_dump.py --prefix xcross1g --ninj 250 > crossing_xcross1g.txt
python3 ../analysis/crossing_dump.py --prefix x248gd --ninj 250 > crossing_x248gd.txt
python3 ../analysis/crossing_dump.py --prefix prodg_xon --ninj 3550 > crossing_prodg.txt

# Lens / remainder split of the kick (kicksplit_*.txt)
python3 ../analysis/kick_split.py --prefix prodg_xon --ninj 3550 > kicksplit_prodg.txt

# Emittance, size and energy by pass (emittance_*.txt)
python3 ../analysis/emittance_by_pass.py --prefix prodg_xon prodg_xoff --ninj 3550 > emittance_prodg.txt

# Lost beam power by stage and region (lossmap_*.txt)
python3 ../analysis/loss_map_kw.py "scan_prodg_xon__phi=251.5.log" "scan_prodg_xoff__phi=251.5.log" --dump prodg_xon prodg_xoff > lossmap_prodg.txt
python3 ../analysis/loss_map_kw.py "scan_x248gd__phi=248.5.log" "scan_I1g__phi=248.5.log" --dump x248gd > lossmap_x248gd.txt
