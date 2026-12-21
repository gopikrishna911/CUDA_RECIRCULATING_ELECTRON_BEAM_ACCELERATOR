# Poisson interpass kick (2-9 Dec 2026)

The article's results with the interpass interaction come from these runs. The kick on each pass is the field of
the other passes' bunches, each deposited on a grid in its own rest frame, with Poisson's equation solved there with
open boundaries (`xmode=2` in `src/recirc_tracker.cu`). Two other kicks are kept for comparison: point charges
(`xmode=0`, tags with `sl`, outputs in `../rerun_fixed_kernel/`; Sec. VIII B) and one rigid Gaussian per bunch
(`xmode=1`, tags with `x1`; Sec. VII C).

Run scripts, all from `work/`:

- `runs/xmode_chains.sh`: base chains, selected point `fgx2` a-d and baseline at 248.5 deg `x248x2` a-d, and the
  same with one Gaussian per bunch (`fgx1`, `x248x1`). Round a starts from the point-charge chains (`fgsld`,
  `x248sld`).
- `runs/xmode_prod.sh`: production at the selected point, `prodx2_xon` (Poisson) and `prodx1_xon` (Gaussian).
- `runs/rerun_x2.sh`: every other interaction-on result, with the settings of the point-charge scripts
  (`rerun_desk1.sh`, `rerun_desk2.sh`, `rerun_lap.sh`, `rerun_prod.sh`); tags `sl` -> `x2`.
- `runs/poisson_numbers.sh`: analyses of the production and of the last rounds `fgx2d`, `x248x2d`.

Steady states at reduced resolution (the paper's rule on rounds b-d): selected point 62.98% (`fgx2`), baseline
56.23% (`x248x2`); with one Gaussian per bunch 62.04% (`fgx1`) and 53.63% (`x248x1`, Aitken). Production with
5.5 million macroparticles: 62.71% (`prodx2_xon`), 61.92% (`prodx1_xon`); point charges 62.70% (`prodsl_xon`);
without the interpass kick 76.42% (`prodg_xoff`).

Files:

- `scan_*_summary.csv`: per-stage transmission of every run of the four scripts.
- `xmode_chains.txt`, `xmode_prod.txt`, `rerun_x2.txt`: the scripts' printed output.
- `bnew248x2.mfz`: the fixed-geometry baseline machine saved by `rerun_x2.sh` P1.
- `xkicks_*.txt`, `kicks_*.txt`, `*_kicksplit.csv`, `*_kicksplit_coef.npz`, `persource_prodx2.txt`: kicks of each
  source pass, kick split into lens and remainder, applied against recalculated kicks.
- `emittance_prodx2.txt`, `prodx2_xon_emittance.csv`, `emittance_prodnx2.txt`, `prodnx2_xon_emittance.csv`:
  emittance, size and energy by pass (models; CST maps).
- `lossmap_*.txt`, `scan_*_lossmap.csv`: lost power by stage and region.
- `beam_path_x2x.csv`, `beam_path_x2x.err`: centroid paths through the magnets (Fig. layout) and the per-magnet
  offsets.
- `prodx2_log_lines.txt`, `prodsl_log_lines.txt`: the log lines the text quotes (phase slips, M1 drift).
- `xcheck/`: implementation test of the `xmode=1,2` kicks, `verification/harness/run_xcheck.sh` on the `fgsld`
  dumps; `compare.txt` gives the largest relative difference from `xref.py`, 1.8e-7 (Gaussian) and 5.4e-8
  (Poisson).

Not included: `<prefix>_crossing.npz` (107-128 MB each, above GitHub's file limit) and the centre dumps.
`runs/poisson_numbers.sh` writes the npz files again from the dumps of `xmode_prod.sh` and `xmode_chains.sh`.
