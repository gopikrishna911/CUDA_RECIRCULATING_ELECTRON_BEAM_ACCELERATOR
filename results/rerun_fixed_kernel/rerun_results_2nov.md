# Rerun results (2 Nov, 00:40 IST): fixed kernel, interaction on, all runs in

Rule on rounds a, b, c (take c if both changes < 0.1 or same sign or one is zero; Aitken if alternating and |c-b| <= |b-a|/2; else mean of b, c). Chains of 4-5 rounds: last three.
References: selected point fgsl 63.13 (crossing off 76.47); baseline 248.5 x248sl 56.42 (off 74.75).
Desktop complete (rerun_desk2_final.txt, 1 Nov 23:53); laptop complete (rerun_lap.txt + rerun_lap2_final.txt, 2 Nov 00:23). Every steady value recomputed from the logs by script and checked against this table.

## Selected point (desktop), steady state, change against fgsl 63.13

| Run | Steady | Change |
|---|---|---|
| M1 -0.2 / +0.2 % | 63.39 / 62.74 | +0.26 / -0.39 |
| M2 -0.2 / +0.2 % | 63.15 / 62.95 | +0.02 / -0.18 |
| M3-M9 -0.1 / +0.1 % | 63.20 / 62.92 | +0.07 / -0.22 |
| all nine -0.1 / +0.1 % | 63.38 / 62.72 | +0.25 / -0.41 |
| M3-M9 berr39 0.005 / 0.007 / 0.011 / 0.013 | 61.07 / 62.71 / 62.55 / 61.57 | -2.06 / -0.42 / -0.58 / -1.56 |
| M2 berr2 0.006 / 0.009 / 0.015 | 62.88 / 63.19 / 62.86 | -0.25 / +0.06 / -0.27 |
| RF amplitude -0.5 / -0.1 / +0.1 / +0.5 % | 60.22 / 62.68 / 63.39 / 62.43 | -2.91 / -0.45 / +0.26 / -0.70 |
| RF phase 247.5 / 249.5 / 253.5 / 255.5 | 60.59 / 62.02 / 63.93 / 64.24 | -2.54 / -1.11 / +0.80 / +1.11 |
| Gun 48 keV (256.4) / 52 keV (246.9) | 61.80 / 61.27 | -1.33 / -1.86 |
| Gated k = 2 / 3 / 5 | 72.11 / 73.45 / 75.55 | cost 4.36 / 3.02 / 0.92 (33 / 23 / 7 % of 13.34) |
| Lens-only (slxlin) | 63.21 | cost 13.26 against 13.34 full |
| Space charge in passes 3-10 (slshi) | 62.89 | -0.24 |
| Current 1.0x (sc2sl096) | 62.86 | -0.27 against fgsl |
| Current 0.5 / 1.0 / 1.5 / 2.0x (solve 8) | 77.69 / 62.86 / 49.71 / 37.91 | old 78.84 / 65.33 / 53.20 / 40.40 |
| Output current, beam power | 62.2 / 100.6 / 119.3 / 121.3 mA; 603 / 976 / 1157 / 1176 kW | old 62.7 / 104.6 / 127.4 / 129.3 mA |

## Baseline 248.5 (laptop), steady state, change against x248sl 56.42

| Run | Steady | Change |
|---|---|---|
| Re-closed 244.5 / 246.5 / 252.5 | 55.28 / 55.89 / 55.20 | |
| 250.5 chain (xitsl3-5) | 56.07 | |
| 254.5 chain (xhsl2-4) | 53.63 | |
| xitsl5: 20000 / 5000 sources | 55.88 / 55.90 | -0.02 |
| Window +-1.0 m (xwin10sl, one round) | 55.78 | -0.12 against 55.90 |
| Pole angle M1 -0.50 / -0.25 / +0.25 / +0.50 | 55.99 / 56.73 / 55.15 / 53.61 | -0.43 / +0.31 / -1.27 / -2.81 |
| Pole angle M2 -0.50 / -0.25 / +0.25 / +0.50 | 57.33 / 57.23 / 54.64 / 52.81 | +0.91 / +0.81 / -1.78 / -3.61 |
| Pole angle M3-M9 -0.50 / -0.25 / +0.10 / +0.25 | 60.75 / 60.00 / 53.45 / 48.21 | +4.33 / +3.58 / -2.97 / -8.21 |
| One-point angles M1 / M2 / M3-M9 | 0.21 / 0.16 / 0.04 deg | (old 0.19 / 0.16 / 0.04) |
| NI 2175 / 2275 / 2475 | 51.63 / 55.80 / 53.78 | -4.79 / -0.62 / -2.64 |
| Solenoid optimum, one point | 2344 A-turns (+0.16), -115 / +53 | |
| Emittance 5 / 20 mm mrad | 55.58 / 53.67 | -0.84 / -2.75 |
| Emittance parabola peak, one point | 8.3 (+0.13); 4.8 and 14.4 | |
| Current 1.0x (xs8sl, b-d) | 56.15 | -0.27 against x248sl |
| Current 0.5 / 1.0 / 1.5 / 2.0x (solve 8) | 74.64 / 56.15 / 42.04 / 32.30 | old 76.20 / 58.76 / 45.21 / 33.72 |
| Output current, beam power | 59.7 / 89.8 / 100.9 / 103.4 mA; 579 / 869 / 975 / 998 kW | old 60.6 / 94.0 / 108.3 / 107.9 mA |

1.5x and 2.0x chains swing by 5-11 points per round at both points (Aitken; 2.0x at 248.5 is mean of b, c because |c-b| is just over |b-a|/2). Uncertainty about 1 point on those four values.
