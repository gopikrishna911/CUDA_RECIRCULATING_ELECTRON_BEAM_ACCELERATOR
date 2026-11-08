# Rerun on the fixed kernel: what changed (old → new), 2 Nov

Interaction-on results only; interaction-off results are unchanged. Sources: rerun_numbers.md (31 Oct), rerun_results_2nov.md, desktop CPU outputs of 2 Nov.

## Headline

| Quantity | Old | New |
|---|---|---|
| Production transmission, selected point | 65.50% | 62.70% |
| Interaction penalty (against 76.42%) | 10.9 | 13.7 |
| Output current / beam power | 104.8 mA / 1.02 MW | 100.3 mA / 0.97 MW |
| Intercepted power / RF to beam | 84.9 / 1093.7 kW | 93.9 / 1059.2 kW |
| CST-map production / penalty | 65.07% / 12.2 | 62.51% / 14.7 |
| Models − maps, with interaction | +0.43 | +0.19 |
| Reduced, selected point (fgsl) / CST maps (fmsl) | 65.51 / 65.3% | 63.13 / 62.87% |
| Reduced, baseline 248.5° (x248sl) | 59.19% | 56.42% |
| Penalty selected / baseline (reduced) | 10.96 / 15.56 | 13.34 / 18.33 |
| Production − reduced | −0.01 | −0.43 (0.24 sc_hi + 0.19 resolution) |

## Kicks and lens

| Quantity | Old | New |
|---|---|---|
| Production rms kick, pass 1 / 2 / 10 | 2.364 / 1.582 / 0.155 mrad | 2.792 / 1.832 / 0.228 |
| Pass-1 vertical gradient | 0.270 mrad/mm | 0.307 |
| Baseline vs selected pass-1 kick | 2.29 vs 2.34 | 2.67 vs 2.84 (selected 6.5% stronger) |
| First-crossing kick, tracker / independent | 2.84 / 2.82 mrad | 3.57 / 3.53 |
| Mean kick pass 1, vertical / horizontal | 0.05 / 0.40 mrad | 0.05 / 0.39 |
| Largest pass-1 source | pass 2 | pass 9 (0.614), pass 2 next (0.599) |
| Per-source sum / quadrature, pass 1 | 2.46 / 0.92 mrad | 3.01 / 1.12 |
| Pass-2 share / passes 2, 4, 9 share | 24 / 55% | 20 / 54% |
| Gating "kick kept" k = 2 / 3 / 5 | 39 / 32 / 10% | 43 / 32 / 9% |
| Whole-bunch lens share, vertical (pass 1) | 87% | 81% (slices 92%) |
| Lens remainder / focal length | 0.39 mrad / −3.7 m | 0.75 mrad / −3.26 m |
| Lens-only transmission, cost | 64.93–64.98%, 11.5 (more than full 10.96) | 63.21%, 13.26 (full 13.34): reproduces it |

## Beam quality and losses

| Quantity | Old | New |
|---|---|---|
| Output emittance h / v (models) | 94.8 / 259.9 mm·mrad | 107.3 / 287.2 |
| Interaction increase h / v | +57 / +68% | +78 / +86% |
| Maps, with interaction | 90.9 / 236.6 | 102.0 / 261.2 |
| Baseline intercepted power | 128.3 kW | 142.6 kW |
| M2–M9 losses with / without | 60.3 / 14.7 kW | 71.3 / 14.7 kW |
| Selected-point production, M2–M9 | 8.2 kW | 12.9 kW |
| M1 slip / zero-slip drift | — / 122.9 mm | −5.38° / 122.68 mm |

## Numerical checks

| Quantity | Old | New |
|---|---|---|
| Sources 5000 vs 20000 | 59.02 / 58.96%, ≤0.07 per stage, kick ≤0.2% | 55.90 / 55.88%, ≤0.05, kick ≤1% |
| Window ±1.0 m | −0.15 (0.03 / 0.08) | −0.12 (0.02 / 0.07) |
| Solve 8 vs 16 with interaction, selected / baseline | −0.18 / −0.43 | −0.27 / −0.27 |
| Space charge in passes 3–10, selected / baseline | 0.05 / 0.85 | 0.24 / 0.89 |
| Contraction factor | −0.25 (−0.19 to −0.28) | −0.3 (−0.20 to −0.40) |
| Rounds 4 and 5 at 250.5° | within 0.09 | within 0.61 |
| 254.5° Aitken, 3 vs 4 rounds | 56.50 / 56.48% | 53.70 / 53.63% |
| Reused sources, first round | 61.4% | 59.5% |

## Gating, current, phase

| Quantity | Old | New |
|---|---|---|
| Gated k = 2 / 3 / 5, cost | 3.22 / 2.58 / 0.78 | 4.36 / 3.02 / 0.92 |
| Current 0.5/1/1.5/2×, selected | 78.84 / 65.33 / 53.20 / 40.40% | 77.69 / 62.86 / 49.71 / 37.91% |
| Output, selected | 62.7 / 104.6 / 127.4 / 129.3 mA | 62.2 / 100.6 / 119.3 / 121.3 mA |
| Current, baseline | 76.20 / 58.76 / 45.21 / 33.72% | 74.64 / 56.15 / 42.04 / 32.30% |
| Output, baseline | 60.6 / 94.0 / 108.3 / 107.9 mA | 59.7 / 89.8 / 100.9 / 103.4 mA |
| Re-closed phase maximum | 59.2% near 248.9° | 56.4% near 248.7° |
| Frozen baseline 244.5 / 252.5° | — | 52.07 / 58.56% (peak 254.4°) |

## Tolerances, selected point (change in points)

| Parameter | Old | New |
|---|---|---|
| RF −0.5 / −0.1 / +0.1 / +0.5% | −2.88 / −0.48 / +0.44 / +0.09 | −2.91 / −0.45 / +0.26 / −0.70 |
| Phase −4 / −2 / +2 / +4° | −2.66 / −1.15 / +0.82 / +1.13 | −2.54 / −1.11 / +0.80 / +1.11 |
| Gun 48 / 52 kV; one point | −1.15 / −2.23; −1.7, +0.9 kV | −1.33 / −1.86; −1.5, +1.1 kV |
| M1 ∓0.2% | +0.29 / −0.37 | +0.26 / −0.39 |
| M2 ∓0.2% | +0.06 / −0.22 | +0.02 / −0.18 |
| M3–M9 ∓0.1%; trim bounds | +0.14 / −0.18; −0.35, +0.3% | +0.07 / −0.22; −0.27, +0.29% |
| All nine ∓0.1% | +0.43 / −0.48 | +0.25 / −0.41 |
| Trims within best (M2 / M3–M9) | 0.10 / 0.14 | 0.06 / 0.07 |

## Baseline pole angles, solenoid, emittance

| Quantity | Old | New |
|---|---|---|
| M1 angle −0.5 / −0.25 / +0.25 / +0.5° | −0.01 / +0.53 / −1.40 / −3.07 | −0.43 / +0.31 / −1.27 / −2.81 |
| M2 angle | +1.19 / +0.95 / −1.65 / −3.83 | +0.91 / +0.81 / −1.78 / −3.61 |
| M3–M9 angle (−0.5 / −0.25 / +0.1 / +0.25) | +3.61 / +3.11 / −2.83 / −8.08 | +4.33 / +3.58 / −2.97 / −8.21 |
| One-point angles M1 / M2 / M3–M9 | 0.19 / 0.16 / 0.04° | 0.21 / 0.16 / 0.04° |
| Solenoid 2175 / 2275 / 2475 | 54.13 / 58.59 / 56.26% | 51.63 / 55.80 / 53.78% |
| Solenoid optimum, one point | ~2340; −115 / +49 | 2344; −115 / +53 |
| Emittance 5 / 20 mm·mrad | 58.34 / 56.00% | 55.58 / 53.67% |
| Emittance peak, one point | ~8; 4.8 / 13.9 | 8.3; 4.8 / 14.4 |

## Pending

Bunch lengths (fig_longitudinal), old correlations 0.96 / 0.83 against the new 0.91 / 0.89, and the 4e-7 mrad implementation test.
