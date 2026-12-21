# CUDA_RECIRCULATING_ELECTRON_BEAM_ACCELERATOR

GPU start-to-end beam dynamics of a ten-pass recirculating electron accelerator: a 107.4 MHz coaxial
half-wave cavity crossed ten times, with nine recirculation magnets between the passes, from a 50 keV gun to
about 9.7 MeV at the output.

## Scope of this repository

This repository holds the tracker source, the field models of the recirculation magnets, every run script and
the run summaries behind the article listed under [Citation](#citation). The large field grids, the cavity
eigenmode field and the run logs are on Zenodo (https://doi.org/10.5281/zenodo.23760493); `data/README.md` lists them with their checksums.

The cavity field is computed with the eigenmode solver
[CUDA_FDFD_HWR](https://github.com/gopikrishna911/CUDA_FDFD_HWR) (Computer Physics Communications, 2026).

## What the tracker does

- **Injector.** 50 keV gun; thick-coil solenoid field multiplied by the measured MuMetal-shield profile, with
  the off-axis field from the paraxial expansion of that shielded on-axis field.
- **Cavity.** The cavity eigenmode on a grid, with aperture-lens corrections at the inner-conductor and
  outer-wall apertures. Time step 1 ps.
- **Space charge.** Cut-cell cloud-in-cell deposition on a grounded cylinder (radius 30 mm, 1 mm transverse cells),
  red-black SOR, refreshed every 16 steps; the field of the bunch at rest is scaled by 1/γ². Passes 1-2 by
  default, every pass with `sc_hi=1`.
- **Recirculation magnets.** Nine magnets (M1, M2, and M3-M9 sharing one field), each with its field and drift set
  from the beam, transported through 3D field grids with a Boris integrator (0.15 ps). The grids are sampled from
  curved-frame field models; CST maps are used only as a comparison.
- **Interpass interaction.** At the cavity centre, each pass is kicked by the bunches of the other passes that
  cross it. Each source bunch is deposited on a grid in its own rest frame (0.5 mm transverse cells) and
  Poisson's equation is solved there with open boundaries (`xmode=2`, the method of the article). The kick is
  computed from the centre dumps of the previous round and iterated to a steady state. Two other kicks are kept
  for comparison: point charges softened by 0.5 mm in each source's rest frame (`xmode=0`, the default) and one
  rigid Gaussian per bunch (`xmode=1`).

## Requirements

- CUDA Toolkit 12 (with cuFFT) and a GPU of compute capability 8.0 or higher. The point-charge runs used an RTX A5000,
  sm_86, and an RTX 4060 Laptop GPU, sm_89, which give the same results to every printed digit; the Poisson runs used
  the RTX A5000.
- GCC with OpenMP, GNU Make.
- Python 3 with NumPy and SciPy.

## Build

```
make                      # work/recirc_tracker, for sm_86
make CUDA_ARCH=sm_89      # another GPU
make verify               # work/v2_poisson, work/v3_magnet_matrix, work/beam_path
make work/recirc_tracker_xlin   # lens-only kick with xmode=1,2 (runs/patch_xlin_xmode.py applied to the source)
make work/xkicks          # kicks of each source pass separately, for runs/poisson_numbers.sh
```

The convergence and tolerance runs use test binaries built from the same source with one setting changed.
Edit `src/constants.h` in a copy, build with the Makefile's `nvcc` line and `-o work/recirc_tracker_<tag>`, and restore
`src/constants.h`:

| Binary | Change |
|---|---|
| `recirc_tracker_dt2`, `_dt05`, `_mt3`, `_mt075`, `_dy2`, `_dy05` | `bash runs/build_nbins.sh` (cavity step 2 / 0.5 ps, magnet step 0.30 / 0.075 ps, space-charge cell 2 / 0.5 mm) |
| `recirc_tracker_t48`, `_t52` (gun 48 / 52 kV) | `T0 = 48.0e3`, `rel_beta0 = 0.405416` / `T0 = 52.0e3`, `rel_beta0 = 0.419755` |
| `recirc_tracker_r60` (space-charge wall at 60 mm) | `R = 0.060`; `INJ_Ny`, `INJ_Nz`, `CAV_Ny`, `CAV_Nz = 121` |

## Running

`work/` is the run folder: `make` puts the binaries there, the field grids and the cavity field from Zenodo go there,
and every run and analysis command starts there. The run scripts are called as `bash ../runs/<script>.sh`.

```
cd work
python3 scan_run.py --tag <tag> --npass 10 --ninj 250 --set name=value ... --vary name=v1,v2,...
```

Each point writes `scan_<tag>__<name>=<value>.log`; a point whose log already holds a finished summary is not
rerun. The ranked table goes to standard output and to `scan_<tag>_summary.csv`. Quarter resolution is
`--ninj 250` (387 750 macroparticles); the production runs use `--ninj 3550` (5.5 million).

Switches used in the run scripts:

| Switch | Meaning |
|---|---|
| `phi` | injection phase (deg) |
| `map`, `map2`, `map3`; `mapr`, `map2r`, `map3r` | field grids of M1, M2 and M3-M9, and the design radius (mm) each grid was built for; 0 turns off the per-orbit placement |
| `mload`, `msave` | load / save a machine file (bend angles, radii, drifts) |
| `berr1`, `berr2`, `berr39` | field of M1, M2, M3-M9 relative to the synchronised machine |
| `mexit=1` | magnet transit ends at the cavity wall |
| `drift` | M1 wall-to-face drift (m) |
| `ni`, `emit` | solenoid ampere-turns; gun normalised rms emittance (mm mrad) |
| `sc`, `sc_hi` | space charge on; also in passes 3-10 |
| `solve`, `sweeps`, `somega` | space-charge refresh (steps), SOR sweeps and over-relaxation factor |
| `ipeak` | gun peak current (A) |
| `aplens` | aperture lenses on / off |
| `edge`, `edge_hi`, `edge_m3` | pole-angle changes (deg): `edge` for M1, `edge_hi` for M2-M9, `edge_m3` for M3-M9 on top of `edge_hi`; `map=` empty with `edge` gives a hard-edge M1 |
| `xsrc`, `xninj`, `xnsrc` | interpass interaction: prefix of the source dumps, their `ninj`, sources per pass |
| `xmode` | interpass kick: 0 point charges (default), 1 one Gaussian per bunch, 2 rest-frame Poisson grid (article) |
| `xwin`, `xevery`, `xlin` | half-length of the kicked path (m), gun firing every k-th RF period, linear-lens kick only |
| `dump`, `profile` | write centre-plane and exit-plane dumps with this prefix; write the envelope profile |
| `rdrift` | drift-pipe and space-charge-wall radius (mm) |
| `ptest=0` | skip the single-particle timing self-test |

**Steady state of a chain.** Each round takes its sources from the previous round's dump. From the last three
rounds a, b, c: if both changes are below 0.1 points, have the same sign, or one is zero, take c; if they
alternate with |c - b| <= |b - a|/2, take the Aitken value c - (c - b)^2 / ((c - b) - (b - a)); otherwise take
the mean of b and c.

## Reproducing the results

Every result with the interpass interaction on comes from the Poisson-kick scripts (tags with `x2`; outputs in
`results/poisson_kick/`). The point-charge runs (tags with `sl`, outputs in `results/rerun_fixed_kernel/`) are the
comparison of Sec. VIII B, and the runs with one Gaussian per bunch (tags with `x1`) that of Sec. VII C. From the
older scripts, the article uses the runs without the interaction; their interaction-on runs (tags with `g`) are
superseded.

| Script (`runs/`) | Content |
|---|---|
| `softlab_fgm_runs.sh`, `softlab_x248_runs.sh` | point-charge base chains: selected point `fgsl` a-d and baseline `x248sl` a-d; their last rounds start the Poisson chains and the point-charge rerun scripts |
| `xmode_chains.sh` | Poisson base chains: selected point `fgx2` a-d and baseline `x248x2` a-d, round a from `fgsld` and `x248sld`; the same with one Gaussian per bunch (`fgx1`, `x248x1`) |
| `xmode_prod.sh` | production at the selected point: `prodx2_xon` (Poisson) and `prodx1_xon` (Gaussian) |
| `rerun_x2.sh` | every other interaction-on result with the Poisson kick, with the settings of `rerun_desk1.sh`, `rerun_desk2.sh`, `rerun_lap.sh` and `rerun_prod.sh`; round a of the CST-map chain starts from `fmsld` (`rerun_desk1.sh`), the others from `fgx2d` and `x248x2d`; part B needs `recirc_tracker_t48`, `_t52` and `_xlin` |
| `poisson_numbers.sh` | post-processing of the Poisson runs: kicks of each source pass, kick split, emittance, lost power, centroid paths |
| `cst_compare_runs.sh` | tracker side of the CST comparison: passes 1-2 without interpass sources, without and with space charge (`cstcmp_sc0`, `cstcmp_sc1`); outputs in `results/cst_compare/` |
| `rerun_desk1.sh` | point charges: CST-map chain `fmsl`, round e of the baseline chain (`x248sle`), space charge in passes 3-10 on the baseline (`shi248sl`), fixed-geometry baseline at 244.5 and 252.5 deg (`t2psl`) |
| `rerun_prod.sh` | point charges: production `prodsl_xon` (models) and `prodnsl_xon` (CST maps) |
| `rerun_prod2.sh` | point charges: second production iteration and the kicks from its own distributions |
| `rerun_desk2.sh` | point charges, selected point: tolerances, M2 and M3-M9 field scans, gated gun, lens-only kick, space charge in passes 3-10, beam current |
| `rerun_lap.sh` | point charges, baseline: iteration and sources, window, re-synchronised phase scan, pole angles, solenoid, gun emittance, beam current |
| `rerun_cpu.sh` | post-processing of the point-charge dumps (`--soft-lab`), per-source numbers, softening test |
| `production_runs.sh` | selected operating point: the converged `fgm` chain and the production pair `prodg_xon` / `prodg_xoff` |
| `blockAg_runs.sh` | field models against CST maps at the selected point; tolerances (magnet fields, RF amplitude and phase, gun voltage); M2 and M3-M9 field scans |
| `blockBg_runs.sh` | shield-end field, aperture lenses off, gated gun, lens-only kick, space charge in passes 3-10, beam current, space-charge wall |
| `lapC1_runs.sh` | phase scan without the interaction, pole angles, field representations, space charge off, shared-map placement, field-model M1 |
| `lapC2_runs.sh` | interaction iterated: re-synchronised and fixed-geometry phase scans, number of sources |
| `lapC3_runs.sh` | interaction window, pole angles with the interaction |
| `lapC4_runs.sh` | solenoid excitation, gun emittance |
| `deskC1_runs.sh` | macroparticle count, refresh interval, SOR sweeps, hard-edge M1 |
| `deskC2_runs.sh` | time steps, cell size, refresh with the interaction, beam current and passes 3-10 space charge on the built machine |
| `extra_runs.sh` | shield-end field at the selected point, shared map on CST maps, last two rounds of `shi248g` |
| `analysis_commands.sh` | kick, kick split, emittance and lost-power post-processing |
| `../verification/v_runs.sh` | verification V1-V3 |
| `../verification/harness/run_harness.sh` | implementation test of the point-charge kick: the tracker's kick code against `analysis/crossing_dump.py`, particle by particle |
| `../verification/harness/run_xcheck.sh` | implementation test of the Poisson and Gaussian kicks: the tracker's code against `verification/harness/xref.py`, particle by particle; `poisson_gridcheck.py` is the grid test |

`results/` holds the outputs: the `*_runs.txt` files with the ranked table of every run, the post-processing
outputs, and `scan_*_summary.csv` for every tag. The field-model runs are those in the scripts above; tags
such as `prodn`, `prodf` and `x248` belong to the earlier CST-map study kept for comparison.

## Field data

- **Field models** (`work/`): `m1e55_curved.npz`, `m2e85_curved.npz`, `m39e90_curved.npz`, curved-frame
  models of M1, M2 and M3-M9, evaluated by `field_models/dipole_model_curved_axisfix.py`.
- **Field grids** (Zenodo): sampled from the models by `field_models/sample_model_to_cst.py` on the node layout
  of the CST exports and converted by `field_models/cst_to_magmap.py`. The faded-shield grids of the shield-end
  test come from `python3 ../field_models/shield_maps.py`, run in `work/`.
- **Cavity field** (Zenodo): `cavity_field_ap20.0_pipe25.0_pat10-18_ICclosed.bin`, from CUDA_FDFD_HWR.
  `aperture_fields.bin` (`work/`) holds the aperture-lens tables from `field_models/make_aperture_tables.py`.
- **Machine file** (`work/`): `final_mx.mfz`, the selected operating point (bend angles, radii and drifts set at 248.5°).

## Source layout

| Path | Content |
|---|---|
| `src/` | tracker source: `recirc_tracker.cu`, `cavity_field.cu`, `magnet.cu`, `magnet_fieldmap.cu` and the headers |
| `work/` | the run folder: `scan_run.py` (runs a parameter grid through the tracker and ranks the results), the run inputs, and the binaries after `make` |
| `runs/` | run scripts |
| `analysis/` | post-processing of dumps and logs |
| `field_models/` | magnet field models, grid sampling and conversion, field checks |
| `verification/` | V1 (energy gain), V2 (space-charge kernels), V3 (magnet transfer matrices), centroid path |
| `results/` | run outputs and summaries |
| `data/` | list of the Zenodo files |

## Citation

If you use this code, please cite the article and the software (`CITATION.cff`):

G. Krishna, P. Jain and A. Dhavale, "Design and Beam Dynamics Study of a Multipass Coaxial Cavity Electron Accelerator",
submitted to Physical Review Accelerators and Beams.

## License

MIT; see `LICENSE`.

## Author

Gopi Krishna, Department of Physics, Indian Institute of Technology Roorkee.
