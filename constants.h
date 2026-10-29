#ifndef CONSTANTS_H
#define CONSTANTS_H

#include <math.h>

/*=============================================================================
 * MERGED constants.h  --  injector (gun+solenoid) -> cavity+magnet, one binary.
 *
 * FRAME CONVENTION (single, for the whole binary):
 *     +x  = beam direction   = solenoid axis
 *     +z  = coax cavity axis  (cavity axial coordinate)
 *     +y  = third axis        = magnet bend / dispersion plane (Stage B)
 *   transverse plane = (y,z) in BOTH stages;  rt = sqrt(y^2 + z^2)
 *   space-charge pipe = cylinder  y^2 + z^2 <= R^2  about the x-axis
 *
 * This is the tracker's native frame.  The injector was authored beam=+z and is
 * being PORTED here to beam=+x (its old z-axis -> x, its old (x,y) -> (y,z)), so
 * that NO runtime coordinate rotation happens at the seam.
 *
 * TWO STAGES run back-to-back, sequentially, in one main:
 *   Stage A (injector) : short box, isotropic 1 mm cells, solenoid focusing.
 *   Stage B (cavity)   : long box, 5 mm beam-axis cells, RF + recirculation.
 * Their transverse box is IDENTICAL (R, 1 mm) but their beam-axis grid is not
 * (different length AND spacing) -- so the beam-axis grid is PER-STAGE
 * (INJ_* / CAV_*), never one shared symbol.  Kernels take the stage grid; they
 * must not hardcode a single N_x/dx.  For Step 1 (injector alone) only INJ_* is
 * exercised.
 *
 * AUTHORITY (the "must not drift" decisions, sourced explicitly):
 *   - shared physics constants : tracker CODATA values (agree to last digits).
 *   - beam / gun / solenoid    : INJECTOR (it is the live stage).
 *   - integrator / Poisson / deposition : TRACKER (newer; fixes injector's
 *     classical-Boris and the deposition tid>=N space-charge bug).
 *   - RF frequency / cavity field shape : the eigensolver BIN header at load
 *     time; the RF_* below are reference-only and asserted against the bin.
 *============================================================================*/

constexpr double PI = 3.14159265358979323846;

/*--- shared physical constants (authoritative: tracker CODATA) --------------*/
constexpr double e_chg    = 1.602176634e-19;   // C
constexpr double permt    = 8.8541878128e-12;  // F/m
constexpr double vel_c    = 299792458.0;       // m/s
constexpr double e_over_m = 1.75882000838e11;  // C/kg  (|q|/m electron)
constexpr double m_e      = 9.1093837015e-31;  // kg
constexpr double rest_mE  = 510.99895e3;       // eV
constexpr double MU_0     = 4.0 * PI * 1e-7;

/*--- transverse space-charge domain (SHARED by both stages) ----------------*/
constexpr double R  = 0.03;                    // SC Poisson pipe radius (m).
                                               // NOT an aperture (see APERTURE).

/*--- beam kinematics (50 keV injection; both stages agree) -----------------*/
constexpr double T0         = 50.0e3;                    // eV injection KE
constexpr double rel_gamma0 = (T0 + rest_mE) / rest_mE;  // ~1.09785
constexpr double rel_beta0  = 0.41268698;                // sqrt(1-1/g0^2) @50keV

/*--- integration timestep (SHARED; both stages step at 1 ps) ---------------*/
constexpr double dt = 1.0e-12;                 // s
/* NOTE: both stages use this same dt, so the seam needs NO longitudinal
 * resampling -- only the absolute-time ORIGIN and the RF phi0 carry across. */

/*=============================================================================
 * BEAM / GUN  (authoritative: INJECTOR -- the live source)
 *===========================================================================*/
constexpr double Ip        = 1000.0;           // mA  (mean beam current, bookkeeping)
constexpr double macro_fac = 1.0e6;            // real electrons per macroparticle.
constexpr double macro_chg = macro_fac * e_chg;// C per macroparticle (ONE weight,
                                               // held end-to-end for SC continuity).
/* PHYSICS FLAG: choosing the injector's weight (1e6) means we simulate the
 * injector's ~1 A slug (~1.5 nC over the injection window) through the cavity --
 * NOT the tracker's original design point (0.93 nC/bunch, macro_fac~5806, 100 mA
 * mean). Charge is continuous across the seam (correct), but "which current do we
 * push through the cavity" is a physics decision, not a transcription one. */

constexpr double R0_beam   = 4.0e-3;           // initial beam radius (m)
constexpr double beam_emit = 30.0e-6 * 1.4142135624; // = sqrt(2) * 30 mm-mrad
/* EMITTANCE CONVENTION (resolved; ref: Bakker et al., NIM A307 (1991) 543, the
 * FELIX 100 kV gun paper this value came from). That paper quotes normalized rms
 * emittance ~27-31 "pi mm-mrad" for a ~1 A beam (design ceiling 50). In accelerator
 * notation "N pi mm-mrad" means eps_n = N mm-mrad -- the pi is a UNIT, NOT a
 * multiplier (its Fig.10 phase space, +-4mm x +-20mrad, only fits eps_n~30).
 * The OLD value 30e-6*PI = 9.42e-5 mis-read "30pi" as 30*pi: ~pi too large, it
 * produced eps_n=67 (above the 50 design ceiling) and an artificial 73.5 mrad
 * divergence. CORRECTED target eps_n = 30 mm-mrad (realistic, ~1 A). The generator
 * makes eps_n = beam_emit/sqrt2, so beam_emit = sqrt2*30e-6 = 4.243e-5, which the
 * generator reproduces as eps_n=30 exactly. Worst-case/margin run: eps_n=50 ->
 * beam_emit = sqrt2*50e-6 = 7.07e-5. All verified in checks/test_envelope.cpp
 * (eps_n=30 opens a ~99% transmission window near NI=1500). It enters the injected
 * divergence linearly; change it deliberately, not silently. */

constexpr double Temp        = 1350.0;                     // K (cathode temperature)
constexpr double k_Boltzmann = 1.380649e-23;              // J/K
constexpr double sigma_th2   = k_Boltzmann * Temp / m_e;  // thermal velocity^2 (m/s)^2

/* injector injection window: N macroparticles/step over the first INJ_INJECT_STEPS
 * steps. N*macro_fac*e_chg/dt = beam current; with N=6 this is ~0.96 A ~ Ip, so N
 * and macro_fac are NOT independent -- they set the current together with dt. */
constexpr int          N               = 6;      // macroparticles injected per step
constexpr unsigned int INJ_INJECT_STEPS = 1550;  // ~1.55 ns slug (~60 deg RF).
                                                 // TODO: derive from desired bunch
                                                 // length / RF phase width, not magic.

/*=============================================================================
 * SOLENOID  (authoritative: INJECTOR;  axis = x in this frame)
 *   on-axis profile is f(x); Biot-Savart argument s = x + L_SOL/2.
 *===========================================================================*/
constexpr double L_SOL      = 0.250;           // solenoid length (m)  [was `L`]
constexpr double a_sol      = 0.032;           // inner winding radius (m)
constexpr double b_sol      = 0.0368;          // outer winding radius (m)
constexpr double NI         = 5500.0;          // Ampere-turns (live excitation)
constexpr double mag_factor = (NI * 1e-7) / (L_SOL * (b_sol - a_sol));
/* f_in / f_out on-axis fit coefficients live in the field code (integrator);
 * use the INJECTOR's coefficients, NOT the tracker's stale dormant copy. */

/*=============================================================================
 * STAGE A GRID  --  INJECTOR (beam +x, isotropic 1 mm)
 *   ported from injector z-axis (H, N_z=439) -> x; old (x,y) -> (y,z).
 *===========================================================================*/
constexpr double L_inj  = 0.438;                          // beam-axis box length (m)
constexpr int    INJ_Nx = 439;                            // along beam (x)  [was N_z]
constexpr int    INJ_Ny = 61;                             // transverse (y)  [was N_x]
constexpr int    INJ_Nz = 61;                             // transverse (z)  [was N_y]
constexpr double INJ_dx = L_inj      / (INJ_Nx - 1);      // ~1 mm
constexpr double INJ_dy = (2.0 * R)  / (INJ_Ny - 1);      // 1 mm
constexpr double INJ_dz = (2.0 * R)  / (INJ_Nz - 1);      // 1 mm
constexpr double INJ_x0 = -0.5 * L_inj;                   // beam-axis origin
constexpr double INJ_y0 = -R;
constexpr double INJ_z0 = -R;
/* per-cell rho unit for Stage A deposition (rho_phys/permt per macroparticle) */
constexpr double INJ_e  = macro_chg / (permt * INJ_dx * INJ_dy * INJ_dz);

/* injector flight/run length (beam now along x) */
constexpr double       INJ_flight_time = L_inj / (vel_c * rel_beta0);
constexpr unsigned int INJ_timesteps   = (unsigned int)(INJ_flight_time / dt);

/*=============================================================================
 * STAGE B GRID  --  CAVITY + MAGNET (beam +x, 5 mm beam axis)
 *   (from the tracker; exercised once the seam is wired -- Step 3.)
 *===========================================================================*/
constexpr double L_beam = 2.40;                           // beam-axis box length (m)
constexpr double CAV_dx = 5.0e-3;                         // 5 mm (coarsened beam axis)
constexpr int    CAV_Nx = (int)(L_beam / CAV_dx) + 1;     // =481 (DERIVED, not the
                                                          // stale "1201" from dx=2mm)
constexpr int    CAV_Ny = 61;                             // transverse (y)
constexpr int    CAV_Nz = 61;                             // transverse (z)
constexpr double CAV_dy = (2.0 * R) / (CAV_Ny - 1);       // 1 mm
constexpr double CAV_dz = (2.0 * R) / (CAV_Nz - 1);       // 1 mm
constexpr double CAV_x0 = -0.5 * L_beam;
constexpr double CAV_y0 = -R;
constexpr double CAV_z0 = -R;
constexpr double CAV_e  = macro_chg / (permt * CAV_dx * CAV_dy * CAV_dz);

/*=============================================================================
 * RF  (reference only; the BIN header value is authoritative at load)
 *===========================================================================*/
constexpr double RF_OMEGA  = 6.749283e8;       // rad/s (107.418 MHz, 30mm solve).
                                               // 20mm solve ~107.47 MHz -- assert
                                               // the loaded bin's omega at runtime.
constexpr double RF_FREQ   = RF_OMEGA / (2.0 * PI);
constexpr double RF_PERIOD = 1.0 / RF_FREQ;

/*=============================================================================
 * CAVITY GEOMETRY (half-wave coaxial)
 *   REFERENCE ONLY: a_inner, b_outer, L_CAV are read from the BIN header at load
 *   (like RF_OMEGA) -- assert-equal there. Source: cavity brief; a_inner/b_outer
 *   corroborated by the R_aper() literals in the tracker's simulation.cuh.
 *   PORTING TODO: R_aper() currently hardcodes 0.3333 and 1.05 as literals --
 *   wire it to CAV_a_inner / CAV_b_outer so the transitions can't drift.
 *===========================================================================*/
constexpr double CAV_a_inner = 0.3333;         // inner conductor radius (m)
constexpr double CAV_b_outer = 1.05;           // outer conductor radius (m)
constexpr double L_CAV       = 1.395;          // cavity axial length (m)  [brief-only]
constexpr double CAVITY_PEAK_ER = 1.5e6;       // V/m peak gradient (FIXED, Phase 1)

/*=============================================================================
 * APERTURE DRIVER  (single source of truth: bin  <->  kill radii must agree)
 *   R_BORE (inner-conductor bore) and R_DRIFT (outer/exit pipe) are KILL radii
 *   (lost if rt > R_aper(x)), NOT field boundaries. They MUST equal the aperture
 *   the eigensolver bin was solved at. Drive both from one constant so they
 *   cannot silently disagree.
 *===========================================================================*/
constexpr double CAVITY_APERTURE = 0.020;      // 20 mm (Phase 1). <=25 mm hard cap.
constexpr double R_BORE  = CAVITY_APERTURE;    // inner-conductor bore  (|x| < a_inner)
constexpr double R_DRIFT = CAVITY_APERTURE;    // outer / exit pipe     (|x| > b_outer)
constexpr double R_GAP   = 0.200;              // open coax gap: no wall (effectively none)
/* Expected bin for this aperture. Assert the loaded bin matches at load time. */
#define CAVITY_BIN_FILE "cavity_field_20.0mm.bin"
static const double CAVITY_V_GAP_IDEAL = 0.366200;

/*=============================================================================
 * SEAM  (Stage A exit  ->  Stage B entrance)
 *===========================================================================*/
/* Cavity entrance/exit planes (Stage B). Brief flags b_outer=1.05 vs coded 1.0;
 * kept at the coded value pending that decision -- these set where the beam
 * first sees cavity field, feeding the waist calc. */
constexpr double X_ENTRANCE = -1.0;            // m  (staged beam delivered here)
constexpr double X_EXIT     =  1.0;            // m  (exit-crossing record plane)

/* solenoid-exit -> cavity-entrance drift. OPTIMIZATION KNOB -> becomes a runtime
 * parameter (field-free straight push advancing position AND clock). Default 0
 * is a placeholder; unused in Step 1 (injector alone). */
constexpr double L_DRIFT_DEFAULT = 0.0;        // m

/* target RF phase the bunch centroid should see (tracker's reference). phi0 is
 * recomputed at the seam from the MEASURED survivor centroid arrival time, not
 * a synthetic gun schedule. */
constexpr double BUNCH_CENTER_PHASE = 3.577925; // rad

/*=============================================================================
 * INVARIANTS (fail the build if a "must not drift" decision is violated)
 *===========================================================================*/
static_assert(CAVITY_APERTURE <= 0.025 + 1e-12,
              "aperture hard cap is 25 mm");
static_assert(R_BORE == CAVITY_APERTURE && R_DRIFT == CAVITY_APERTURE,
              "kill radii must be driven by CAVITY_APERTURE (bin<->aperture tie)");
static_assert(INJ_Ny == CAV_Ny && INJ_Nz == CAV_Nz,
              "transverse grid must be identical across stages (shared box)");
static_assert(INJ_Nx > 1 && INJ_Ny > 1 && INJ_Nz > 1 &&
              CAV_Nx > 1 && CAV_Ny > 1 && CAV_Nz > 1,
              "grid dimensions must be >1");

#endif /* CONSTANTS_H */
