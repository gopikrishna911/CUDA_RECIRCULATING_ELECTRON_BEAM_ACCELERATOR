# Checks for the 17 Nov manuscript

Commands: `runs/rerun_prod2.sh`. Full log of the second production run: `logs.tgz` on Zenodo.

| File | What |
|---|---|
| `scan_prodsl2_xon_summary.csv` | Second production iteration (sources: prodsl_xon itself). Output 62.88%, against 62.70% for prodsl_xon; the gain is mostly at M1 and pass 2 (Sec. III C). |
| `xsrc_prodsl2.txt` | Kicks applied in that run: pass 1 2.761, pass 2 1.859 mrad rms (dz'). |
| `crossing_prodsl2.txt` | Kicks recomputed from its own distributions: within 1.6% of those applied on every pass except pass 3 (4.5%). |
| `centroid_prodsl.txt` | Thin centre-plane kick against the force spread along the path, prodsl_xon dumps, passes 1-2: exit positions differ by 0.03 mm rms (at most 0.14 mm); pass-1 loss in the inner-conductor bore 11.00% against 10.93% of the pass (Sec. VIII B and Table XIII). |
