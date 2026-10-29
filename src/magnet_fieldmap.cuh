#ifndef MAGNET_FIELDMAP_CUH
#define MAGNET_FIELDMAP_CUH
#include "magnet.cuh"

/* Load a magnet field map into `slot` (0..N_MAP_SLOTS-1).
 *
 * theta_solved_deg / rho_solved_m are the geometry the map was ACTUALLY SOLVED
 * FOR. They are not used for transport -- they exist so that magnet_field_apply
 * can DERIVE whether a magnet is being run on a map that does not match it,
 * rather than relying on a hand-set flag that can drift out of sync with reality.
 * Returns false if the file could not be loaded. */
bool magnet_field_load_slot(const char* path, int slot,
                            double theta_solved_deg, double rho_solved_m);

/* Map placement: `rmap_m` is the reference-orbit (sleeve-axis) radius the map in
 * `slot` was converted on (cst_to_magmap.py --origin). When set (>0), every magnet
 * on that slot is looked up so its own design orbit runs down that axis -- an
 * in-plane scale rmap/rho about the bend centre (magnet_transport.h, sampleB).
 * Unset (0): lookup unchanged. Returns false if the slot is not loaded. */
bool magnet_field_set_rmap(int slot, double rmap_m);
/* Frozen machine: 1 = trim each magnet's field and reference orbit at its saved
 * design energy (MagnetParams.KE_design) rather than the arriving beam's mean energy.
 * Set by the tracker's mload= switch. Default 0 (unchanged behaviour). */
void magnet_field_set_frozen(int on);
/* mtrim=: per magnet (index 0 = M1), the mean arriving energy of the reference run [keV];
 * 0 = keep the frozen trim. Frozen machine only: trim at KE_design + (arriving - reference). */
void magnet_field_set_trimref(const double* Eref_keV, int n);
/* mexit=1: end each magnet transit at the cavity wall (drift past the hard-edge exit face,
 * the mirror of the entrance) instead of drift past the end of the fringe. Default 0. */
void magnet_field_set_exitwall(int on);
/* Field-error knobs: fractional field scale after the trim, per group (M1, M2, M3-M9).
 * Set by the tracker's berr1= / berr2= / berr39= switches. Default 0 (no error). */
void magnet_field_set_berr(double b1, double b2, double b39);
/* Backward-compatible: loads MAP_SLOT_M1, declared as the as-built M1 geometry. */
extern "C" bool magnet_field_load(const char* path);

/* Reference transit [s] through magnet m at kinetic energy KE_keV, from the
 * exit-record plane to the re-entry plane, without transporting beam. -1 on
 * failure. Optionally returns the reference bend in degrees. */
double magnet_field_ref_transit(const MagnetParams* m, double KE_keV,
                                double* bend_deg_out = 0);

/* True if `slot` holds a loaded map. */
bool magnet_field_have(int slot);

/* Drop-in for magnet_apply(). `placeholder_out` (optional) is set to 1 when this
 * magnet ran on a map solved for different geometry -- i.e. the transmission it
 * produces is meaningless. Propagate it into the output line so a PARSED log
 * carries the flag and does not depend on someone reading a banner. */
int magnet_field_apply(int mag_index, const MagnetParams* mags,
                       const ExitRecord* h_exit, int n_exit,
                       StagedParticle* h_staged,
                       double* mean_transit, double* sync_resid,
                       int* placeholder_out = 0);
#endif
