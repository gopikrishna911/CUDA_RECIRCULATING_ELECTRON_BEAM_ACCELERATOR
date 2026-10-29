#ifndef CAVITY_FIELD_CUH
#define CAVITY_FIELD_CUH

/*=============================================================================
 * cavity_field.cuh   (tracker_x = beam direction)
 *
 * Loads the binary field map produced by `export_cavity_field_map()` and
 * interpolates E and B at any tracker-space point (x, y, z) at time t.
 *
 * Coordinate convention:
 *
 *   tracker  |  cavity
 *   -------- + ----------------------------------------------------
 *      x     |  cavity-X  -- beam direction; beam crosses -b_outer -> +b_outer
 *      y     |  cavity-Y  -- the other transverse-horizontal direction
 *      z     |  cavity-Z  -- cavity axial.  z_cav = z_track + z_cav_offset
 *
 * Cylindrical cavity coordinates:
 *      r_cav   = sqrt(x^2 + y^2)
 *      phi_cav = atan2(y, x)
 *      z_cav   = z_track + z_cav_offset   (default offset = L/2 so midplane is z=0)
 *
 * Beam enters at tracker (-b_outer, 0, 0), exits at (+b_outer, 0, 0).
 *
 * RF time dependence (90 deg shift from Faraday's law):
 *      E(r, t) = E_spatial(r) * cos(omega t + phi0)
 *      B(r, t) = B_spatial(r) * sin(omega t + phi0)
 *
 * cavity_EB_at() is __device__ inline; no relocatable-device-code needed.
 *============================================================================*/

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>

#define CAVITY_FIELD_MAGIC   0xCAFE0001u
#define CAVITY_FIELD_VERSION 2u

typedef struct {
    int    Nr;
    int    Nphi;
    int    Nz_cav;

    double a;            /* inner conductor radius          [m] */
    double b_outer;      /* outer extent of radial grid     [m] */
    double L;            /* cavity axial length             [m] */

    double dr;
    double dphi;
    double dz;
    double inv_dr;
    double inv_dphi;
    double inv_dz;

    double omega;        /* angular RF frequency            [rad/s] */
    double phi0;         /* RF phase offset                 [rad]   */

    double E_scale;      /* multiplies all E components     [V/m] */
    double B_scale;      /* multiplies all B components           */

    double z_cav_offset; /* z_cav = z_track + z_cav_offset   [m]  */

    /* Geometry recorded in the file (v4 header, bytes 120..159). 0 = not recorded,
     * which is always the case for v2/v3 bins. Host-side information: the kernels
     * don't use it, but the driver can -- e.g. b_cavity is the true outer-CONDUCTOR
     * radius, whereas b_outer above is the grid's radial extent (wall + pipe stub). */
    unsigned int version;   /* bin format version (2, 3, 4 or 5)          */
    double b_cavity;        /* outer conductor radius                [m]  */
    double aperture_radius; /* outer-wall hole radius (and, currently,
                               the inner-conductor hole radius)      [m]  */
    double pipe_radius;     /* radial beam pipe radius               [m]  */
    double pipe_length;     /* radial beam pipe length               [m]  */
    double num_passes;      /* passes the hole pattern was built for      */
    /* v5 header, bytes 160..191 (0 for v2-v4). Order confirmed from the first v5
     * file: 0.00814432, 10, 18, 0. */
    double throat_length;      /* outer-wall throat (hole length)     [m]   */
    double pattern_first_deg;  /* first rose step (M1)                [deg] */
    double pattern_step_deg;   /* regular rose step (M2..M9)          [deg] */
    double inner_hole_radius;  /* inner-conductor hole radius; 0 = closed [m] */

    /* PER-PASS CROSSING AZIMUTH [rad]. Every pass is tracked along +x, but pass k
     * really crosses the cavity along its own diameter. The field is looked up at
     * (particle azimuth + phi_rot); the result is converted back to x, y with the
     * particle's own azimuth, since radial/azimuthal components are the same in
     * any rotated frame. 0 = the pass-1 line. Set per pass by the driver. */
    double phi_rot;

    /* SHARP WALLS (set by the driver in wall mode). The grid's last cell straddles the
     * metal, so plain interpolation ramps the field to zero across ~8 mm instead of
     * stopping it at the conductor. With sharp_walls, the field follows the coaxial
     * 1/r law from the nearest node right up to each conductor surface, and is zero
     * beyond the outer wall (b_cavity). The aperture tables then add the exact hole
     * fields on top of this clean no-hole field. */
    int sharp_walls;
} CavityParams;

typedef struct {
    CavityParams p;
    const double* __restrict__ d_Er;
    const double* __restrict__ d_Ephi;
    const double* __restrict__ d_Ez;
    const double* __restrict__ d_Br;
    const double* __restrict__ d_Bphi;
    const double* __restrict__ d_Bz;
} CavityHandle;

#ifdef __cplusplus
extern "C" {
#endif

int  cavity_field_load(const char*   filename,
                       double        peak_Er_V_per_m,
                       double        phi0_rad,
                       double        z_cav_offset_m,
                       CavityHandle* handle);

void cavity_field_free(CavityHandle* handle);

double cavity_field_phi0_for_centroid_at_origin(double omega,
                                                double t_cross_seconds);

#ifdef __cplusplus
}
#endif

/*=============================================================================
 * Device interpolator
 *============================================================================*/

__device__ inline double _cav_trilin(
    const double* __restrict__ F,
    int Nr, int Nphi,
    int i0, int i1, int j0, int j1, int k0, int k1,
    double wr, double wp, double wz)
{
    int sl = Nr * Nphi;
    double c000 = F[i0 + Nr*j0 + sl*k0];
    double c100 = F[i1 + Nr*j0 + sl*k0];
    double c010 = F[i0 + Nr*j1 + sl*k0];
    double c110 = F[i1 + Nr*j1 + sl*k0];
    double c001 = F[i0 + Nr*j0 + sl*k1];
    double c101 = F[i1 + Nr*j0 + sl*k1];
    double c011 = F[i0 + Nr*j1 + sl*k1];
    double c111 = F[i1 + Nr*j1 + sl*k1];

    double c00 = c000 + wr * (c100 - c000);
    double c01 = c001 + wr * (c101 - c001);
    double c10 = c010 + wr * (c110 - c010);
    double c11 = c011 + wr * (c111 - c011);
    double c0  = c00  + wp * (c10  - c00);
    double c1  = c01  + wp * (c11  - c01);
    return       c0   + wz * (c1   - c0);
}

/* Cartesian (tracker-frame) E and B at tracker point (x, y, z) at time t.
 * Returns zeros outside the cavity body. */
__device__ inline void cavity_EB_at(
    const CavityHandle h,
    double x_track, double y_track, double z_track, double t,
    double* Ex, double* Ey, double* Ez,
    double* Bx, double* By, double* Bz)
{
    *Ex = 0.0; *Ey = 0.0; *Ez = 0.0;
    *Bx = 0.0; *By = 0.0; *Bz = 0.0;

    /* tracker -> cavity:  cavity_X = x_track, cavity_Y = y_track,
     *                     cavity_Z = z_track + offset                       */
    const double cx = x_track;
    const double cy = y_track;
    const double zc = z_track + h.p.z_cav_offset;

    if (zc < 0.0 || zc > h.p.L)        return;
    const double r = sqrt(cx*cx + cy*cy);
    if (r < h.p.a || r > h.p.b_outer)  return;

    double phi = atan2(cy, cx) + h.p.phi_rot;     /* look up along this pass's diameter */
    phi = fmod(phi, 2.0 * M_PI);
    if (phi < 0.0) phi += 2.0 * M_PI;

    double fi = (r   - h.p.a) * h.p.inv_dr   - 0.5;
    double sc = 1.0;                          /* 1/r carry to a sharp wall */
    if (h.p.sharp_walls) {
        if (h.p.b_cavity > 0.0) {
            if (r > h.p.b_cavity) return;                         /* in the wall / pipe */
            double fi_in = floor((h.p.b_cavity - h.p.a) * h.p.inv_dr - 0.5);  /* last node inside */
            if (fi > fi_in) { sc = (h.p.a + (fi_in + 0.5) / h.p.inv_dr) / r; fi = fi_in; }
        }
        if (fi < 0.0) sc = (h.p.a + 0.5 / h.p.inv_dr) / r;       /* up to the inner conductor */
    }
    double fj = (phi          ) * h.p.inv_dphi - 0.5;
    double fk = (zc           ) * h.p.inv_dz   - 0.5;

    int i0 = (int)floor(fi);
    int j0 = (int)floor(fj);
    int k0 = (int)floor(fk);
    double wr = fi - (double)i0;
    double wp = fj - (double)j0;
    double wz = fk - (double)k0;

    int i1;
    if (i0 < 0)              { i0 = 0;             i1 = 0;             wr = 0.0; }
    else if (i0 >= h.p.Nr-1) { i0 = h.p.Nr - 1;    i1 = h.p.Nr - 1;    wr = 0.0; }
    else                     { i1 = i0 + 1; }

    int k1;
    if (k0 < 0)                  { k0 = 0;                 k1 = 0;                 wz = 0.0; }
    else if (k0 >= h.p.Nz_cav-1) { k0 = h.p.Nz_cav - 1;    k1 = h.p.Nz_cav - 1;    wz = 0.0; }
    else                         { k1 = k0 + 1; }

    int j1 = j0 + 1;
    j0 = ((j0 % h.p.Nphi) + h.p.Nphi) % h.p.Nphi;
    j1 = ((j1 % h.p.Nphi) + h.p.Nphi) % h.p.Nphi;

    double v_Er   = _cav_trilin(h.d_Er,   h.p.Nr, h.p.Nphi, i0, i1, j0, j1, k0, k1, wr, wp, wz);
    double v_Ephi = _cav_trilin(h.d_Ephi, h.p.Nr, h.p.Nphi, i0, i1, j0, j1, k0, k1, wr, wp, wz);
    double v_Ez   = _cav_trilin(h.d_Ez,   h.p.Nr, h.p.Nphi, i0, i1, j0, j1, k0, k1, wr, wp, wz);
    double v_Br   = _cav_trilin(h.d_Br,   h.p.Nr, h.p.Nphi, i0, i1, j0, j1, k0, k1, wr, wp, wz);
    double v_Bphi = _cav_trilin(h.d_Bphi, h.p.Nr, h.p.Nphi, i0, i1, j0, j1, k0, k1, wr, wp, wz);
    double v_Bz   = _cav_trilin(h.d_Bz,   h.p.Nr, h.p.Nphi, i0, i1, j0, j1, k0, k1, wr, wp, wz);
    v_Er *= sc; v_Ephi *= sc; v_Ez *= sc; v_Br *= sc; v_Bphi *= sc; v_Bz *= sc;

    double phase = h.p.omega * t + h.p.phi0;
    double cosp  = cos(phase);
    double sinp  = sin(phase);
    double Ec    = h.p.E_scale * cosp;
    double Bc    = h.p.B_scale * sinp;

    /* cylindrical -> tracker Cartesian (cavity_X=x, cavity_Y=y, cavity_Z=z) */
    double cosphi = (r > 1e-14) ? (cx / r) : 1.0;
    double sinphi = (r > 1e-14) ? (cy / r) : 0.0;

    *Ex = Ec * (v_Er * cosphi - v_Ephi * sinphi);
    *Ey = Ec * (v_Er * sinphi + v_Ephi * cosphi);
    *Ez = Ec *  v_Ez;
    *Bx = Bc * (v_Br * cosphi - v_Bphi * sinphi);
    *By = Bc * (v_Br * sinphi + v_Bphi * cosphi);
    *Bz = Bc *  v_Bz;
}

#endif /* CAVITY_FIELD_CUH */
