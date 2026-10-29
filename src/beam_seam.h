#ifndef BEAM_SEAM_H
#define BEAM_SEAM_H
/*=============================================================================
 * beam_seam.h -- the two POD structs that cross the cavity/magnet seam.
 *
 * Lifted VERBATIM from simulation.cuh (tracker tree) so that magnet.cuh can be
 * compiled against the merged constants.h without dragging in the tracker's
 * whole simulation header, which describes a different machine (R_BORE=0.030,
 * N_BUNCH=1000, 2 mm grid). Nothing here is new -- field names, types and
 * order are unchanged, so magnet.cu is bit-compatible either way.
 *===========================================================================*/
#include "constants.h"

/* Exit-plane crossing record (one per particle that crosses the exit plane). */
typedef struct {
    double KE_keV;
    double y, z;        // transverse position at crossing
    double yp, zp;      // transverse divergence angles vy/vx, vz/vx
    double t_cross;     // time of crossing
    int    slice_index; // birth step (-> arrival phase)
} ExitRecord;

/* Particle staged for (re-)injection at the cavity entrance for the next pass:
 * transverse phase space + energy + injection time. */
typedef struct {
    double y, z;        // transverse position at entrance [m]
    double yp, zp;      // transverse angles vy/vx, vz/vx [rad]
    double KE_keV;      // kinetic energy [keV]
    double t_inj;       // injection time [s]  (ABSOLUTE lab clock -- magnet.cu
                        // carries the real clock so RF phase is tested, not assumed)
} StagedParticle;

#endif /* BEAM_SEAM_H */
