#!/usr/bin/env bash
# v_runs.sh -- verification V1-V3. Run in work/ after "make verify", with the cavity field and
# the field grids from Zenodo in work/:   cd work && bash ../verification/v_runs.sh Outputs as in results/ (v1_*.txt, v2_poisson.txt, v3_matrix*.txt).
#
# V1 B needs the centre dumps of a crossing-off run and the phi0 its log prints; the article used scbr30 (CST maps,
# machine nominal.mfz, 248.5 deg, dump=scbr30) with phi0 = 5.323369.

# V1 (CPU)
python3 ../verification/v1_energy_gain.py C --bin cavity_field_ap20.0_pipe25.0_pat10-18_ICclosed.bin --apfile aperture_fields.bin > v1_C.txt
python3 ../verification/v1_energy_gain.py A --bin cavity_field_ap20.0_pipe25.0_pat10-18_ICclosed.bin --apfile aperture_fields.bin --phi0 5.323369 > v1_A.txt
python3 ../verification/v1_energy_gain.py B --bin cavity_field_ap20.0_pipe25.0_pat10-18_ICclosed.bin --apfile aperture_fields.bin --phi0 5.323369 --prefix scbr30 > v1_B.txt

# V2 (GPU)
./v2_poisson > v2_poisson.txt

# V3 (host): synthetic magnets, then the nine magnets of the selected point on the CST maps and on the field models
./v3_magnet_matrix synth > v3_matrix.txt
./v3_magnet_matrix maps final_mx.mfz m1f_e5_5c.mag 97.2 m2fine_e8_5c.mag 167.7 m3fine_e9_0c.mag 170.5 0.012 0.009 0.006 > v3_matrix_mx.txt
./v3_magnet_matrix maps final_mx.mfz m1g_e5_5x.mag 97.2 m2g_e8_5x.mag 167.7 m3g_e9_0x.mag 170.5 0.012 0.009 0.006 > v3_matrix_gx.txt
