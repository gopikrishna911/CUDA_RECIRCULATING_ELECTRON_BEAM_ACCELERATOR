# Data on Zenodo

These files are too large for GitHub. Download them from Zenodo (https://doi.org/10.5281/zenodo.23760493) and place them
in the repository root, next to `recirc_tracker`.

| File | Content |
|---|---|
| `m1g_e5_5x.mag`, `m2g_e8_5x.mag`, `m3g_e9_0x.mag` | field grids of M1, M2, M3-M9 sampled from the field models (production) |
| `m1f_e5_5c.mag`, `m2fine_e8_5c.mag`, `m3fine_e9_0c.mag` | CST maps with the curl correction (comparison study) |
| `m1f_e5_5.mag`, `m2fine_e8_5.mag`, `m3fine_e9_0.mag` | CST maps as exported (field representations) |
| `m1c2_e5_5.mag`, `m1fine2_e5_5.mag` | M1 from the two CST solves on a 2 mm grid (model-map split) |
| `cavity_field_ap20.0_pipe25.0_pat10-18_ICclosed.bin` | cavity eigenmode field, from CUDA_FDFD_HWR |
| `logs.tgz` | every log of the run folder (`*.log`), including the tracker log of each run (`scan_<tag>__<name>=<value>.log`) |

Grid conversion (`field_models/cst_to_magmap.py`), the same for the models and the CST exports:

- M1: `--origin 97.2 0 0 --rot-deg 90 --half-z --pipe-mask 97.2 190 24.5 --max-field 0.1`
- M2: `--origin 167.7 0 0 --rot-deg 90 --half-z --pipe-mask 167.7 198 24.5 --max-field 0.1`
- M3-M9: `--origin 170.5 0 0 --rot-deg 90 --half-z --pipe-mask 170.5 198 24.5 --max-field 0.1`

The curl-corrected CST maps (`...c.mag`) also went through `field_models/magmap_curlfix.py`; the model grids did not.

MD5 checksums:

```
7f3d436052eb4a9b4687116a4df3104e  m1g_e5_5x.mag
3724fb6d3eceef2ee22780d74a2e705c  m2g_e8_5x.mag
84601e8c8dc8c33565c4f88deb1a38c6  m3g_e9_0x.mag
7f47b54ca5e58f71e02103403a4f32ee  m1f_e5_5c.mag
b0878c0b4e7b36ad190e600949635191  m2fine_e8_5c.mag
69f2582d3c55a3dd0df2b7d59794a876  m3fine_e9_0c.mag
36694f3785b6363e5c1784401aed60c3  m1f_e5_5.mag
1edd2b0fd29bec287063a78de83677f0  m2fine_e8_5.mag
32d3885d7d4c12168f83b01611a32d6f  m3fine_e9_0.mag
f816d7a3df0e5434136bf2b6f2405e58  m1c2_e5_5.mag
4985ba8dd409636fd05ebb87c75a546d  m1fine2_e5_5.mag
c3254fd441d8f136d82a9a9dff2ae3d0  cavity_field_ap20.0_pipe25.0_pat10-18_ICclosed.bin
e61e5f1059854b014016704c39c44dc6  logs.tgz
```
