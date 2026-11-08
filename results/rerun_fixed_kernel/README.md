# Fixed-kernel reruns (30 Oct – 2 Nov 2026)

Every result with the interpass interaction on was rerun after the softening of the interpass kick was moved to the
source rest frame (`src/recirc_tracker.cu`, `xkick_sum`: `cp = om*(P.P + XK_SOFT2) + bP*bP`, i.e. 0.5 mm transverse in
the laboratory for every source). The article's interaction-on numbers come from these runs. Interaction-off results
in `results/` are unaffected.

Run scripts, all from `work/`: `runs/rerun_desk1.sh`, `runs/rerun_prod.sh`, `runs/rerun_desk2.sh`, `runs/rerun_lap.sh`
(tracker) and `runs/rerun_cpu.sh` (analyses). Old-kernel interaction-on outputs elsewhere in `results/` (tags with `g`,
for example `crossing_prodg.txt`, `kicksplit_prodg.txt`) are kept for the record and are superseded by the `sl` tags here.

- `scan_*sl*_summary.csv`: per-stage transmission of every rerun.
- `rerun_*.txt`: the tracker scripts' printed output.
- `crossing_*.txt`, `kicksplit_prodsl.txt`, `persource_*.txt`, `emittance_*.txt`, `lossmap_*.txt`, `beam_path_slx.csv`:
  analyses (`runs/rerun_cpu.sh`).
- `soft_test2/`: softening-length and source-count test (Sec. III C).
- `harness_*.txt`: implementation test, `verification/harness/run_harness.sh`.
- `rerun_results_2nov.md`: steady states by the three-round rule; `rerun_changes_old_new.md`: old against new values.
