#ifndef MAGNET_CUH
#define MAGNET_CUH

#include "beam_seam.h"

/*=============================================================================
 * Recirculation magnet model for the 10-pass recirculating accelerator.
 *
 * Each magnet bends the beam (M1 190 deg, M2..M9 198 deg) in the horizontal
 * plane (tracker x-y),
 * connecting the exit of pass k to the entry of pass k+1. The bend plane uses
 * tracker-y as its transverse coordinate (gets sector focusing + dispersion);
 * tracker-z is vertical (gets pole-face edge focusing). Energy is unchanged;
 * the magnet advances the clock by the external transit time.
 *
 * First-cut model: ideal hard-edge sector dipole with symmetric drifts and
 * symmetric pole-face rotation (edge focusing). The full transport is
 *     Drift(d) -> Edge(beta) -> Sector(theta,rho) -> Edge(beta) -> Drift(d)
 * applied to (y, y') in the bend plane and (z, z') in the vertical plane, with
 * dispersion coupling delta = dp/p into the bend plane.
 *============================================================================*/

#define N_MAGNETS 9      // 10 passes -> 9 recirculation magnets

/* Field-map slots. M1 is a different magnet from M2..M9 (190 deg / rho 99.2 vs
 * 198 deg / rho ~172), but M2..M9 SHARE ONE DESIGN -- their fields differ only by
 * excitation, which init_folded() trims per magnet via bscale. So two maps, not
 * nine. MAP_SLOT_NONE selects the analytic hard-edge fallback. */
#define MAP_SLOT_NONE   (-1)
#define MAP_SLOT_M1       0
#define MAP_SLOT_M2TO9    1
#define MAP_SLOT_M3TO9    2
#define N_MAP_SLOTS       3

typedef struct {
    double theta;      // bend angle [rad]
    double rho;        // bend radius [m]
    double drift;      // symmetric drift length each side [m]
    double edge;       // pole-face rotation angle [rad] (vertical focusing).
                       // MUST be 0 on the field-map path: the angle is already in
                       // the field and a thin-lens kick would double-count it.
    double ext_path;   // total external path length [m] (= 2*drift + rho*theta)
    double p_design;   // design momentum [kg m/s] (pass-k exit momentum)
    double KE_design;  // design kinetic energy [keV]
    double B_field;    // dipole field [T]
    int    Nrf;        // RF periods of center-to-center transit for this magnet
    /* --- per-magnet apertures. These were the compile-time MT_ZGAP / MT_RAP,
     * which forced every magnet to share M1's pole geometry. --- */
    double zgap;       // pole half-gap [m]        (|z| > zgap -> hits the pole)
    double rap;        // radial half-aperture [m] about the design orbit, enforced
                       // only inside the body
    int    map_slot;   // which loaded field map to use, or MAP_SLOT_NONE
} MagnetParams;

/* Fill the N_MAGNETS magnet parameters from the per-pass kinematics.
 * edge_angle_deg: pole-face rotation (0 = pure sector, >0 = vertical focusing).
 * Prints a summary table. */
void magnet_build_params(MagnetParams* mags, double edge_angle_deg);

/* Apply magnet `mag_index` (0-based) to the exit records of the pass that just
 * finished, producing staged particles for the next pass. Runs on the host
 * (the map is cheap). Returns the number staged (== n_exit). Writes the mean
 * external transit time to *mean_transit and the synchronicity residual (in
 * fractions of an RF period) to *sync_resid. The per-pass local clock is
 * re-centered so the bunch centroid re-injects at t_center_ref. */
int magnet_apply(int mag_index, const MagnetParams* mags,
                 const ExitRecord* h_exit, int n_exit,
                 StagedParticle* h_staged,
                 double* mean_transit, double* sync_resid);

#endif
