/*=============================================================================
 * cavity_field.cu
 * Host-side loader for cavity_field.bin (header versions 2, 3 and 4).
 *   v2, v3 : 120-byte header, field arrays from byte 120.
 *   v4     : the same 120 bytes, then 5 geometry doubles (bytes 120..159:
 *            b_cavity, aperture_radius, pipe_radius, pipe_length, num_passes;
 *            0 = not recorded), field arrays from byte 160. Nothing else changed:
 *            same arrays, order, collocation and normalisation as v3.
 *   v5     : the v4 layout, then 4 more doubles (bytes 160..191: throat_length,
 *            pattern_first_deg, pattern_step_deg, inner_hole_radius), field arrays
 *            from byte 192. Order confirmed from the first v5 file.
 *============================================================================*/

#include "cavity_field.cuh"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct {
    uint32_t magic;
    uint32_t version;
    int32_t  Nr;
    int32_t  Nphi;
    int32_t  Nz_cav;
    int32_t  _pad0;
    double   a;
    double   b;
    double   L;
    double   dr;
    double   dphi;
    double   dz;
    double   omega;
    double   freq_Hz;
    double   peak_Er_before_norm;
    double   _reserved[3];
} _OnDiskHeader;

static_assert(sizeof(_OnDiskHeader) == 120,
              "_OnDiskHeader must be exactly 120 bytes to match exporter");

static int _check_cuda(cudaError_t e, const char* where) {
    if (e != cudaSuccess) {
        fprintf(stderr, "[cavity_field] CUDA error at %s: %s\n",
                where, cudaGetErrorString(e));
        return 1;
    }
    return 0;
}

static int _read_into(FILE* fp, void* dst, size_t bytes, const char* name) {
    if (fread(dst, 1, bytes, fp) != bytes) {
        fprintf(stderr, "[cavity_field] short read on %s\n", name);
        return 1;
    }
    return 0;
}

extern "C"
int cavity_field_load(const char*   filename,
                      double        peak_Er_V_per_m,
                      double        phi0_rad,
                      double        z_cav_offset_m,
                      CavityHandle* handle)
{
    if (!handle) { fprintf(stderr, "[cavity_field] handle is NULL\n"); return 1; }
    memset(handle, 0, sizeof(*handle));

    FILE* fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "[cavity_field] cannot open '%s'\n", filename);
        return 1;
    }

    _OnDiskHeader hd;
    if (_read_into(fp, &hd, sizeof(hd), "header")) { fclose(fp); return 1; }

    if (hd.magic != CAVITY_FIELD_MAGIC) {
        fprintf(stderr, "[cavity_field] bad magic 0x%08x (expected 0x%08x)\n",
                hd.magic, CAVITY_FIELD_MAGIC);
        fclose(fp); return 1;
    }
    if (hd.version < 2u || hd.version > 5u) {
        fprintf(stderr, "[cavity_field] version %u not supported (expected 2 to 5)\n",
                hd.version);
        fclose(fp); return 1;
    }
    if (hd.version == 2u) {
        printf("[cavity_field] WARNING: v2 bin -- peak|Er|=1 convention, amplitude is\n");
        printf("               aperture-dependent. Rescale with bin_diag.py --rewrite-tem.\n");
    } else {
        printf("    norm: clean Er(a)=1 at antinode (v%u)\n", hd.version);
    }

    /* v4/v5: geometry doubles follow the 120-byte header. Read them BEFORE the
     * field arrays -- this moves the read position to byte 160 (v4) or 192 (v5). */
    double geo[9] = {0.0};   /* b_cavity, aperture, pipe_r, pipe_len, passes, v5 extras x4 */
    const int n_geo = (hd.version == 4u) ? 5 : (hd.version == 5u) ? 9 : 0;
    if (n_geo > 0) {
        if (_read_into(fp, geo, n_geo * sizeof(double), "v4/v5 geometry")) { fclose(fp); return 1; }
        /* Sanity: a recorded wall must lie inside the grid, and radii/lengths must be
         * small. Fails here -- clearly -- if the version field and the layout disagree,
         * instead of misreading 40 bytes of field data as geometry. 0 = not recorded. */
        bool bad = (geo[0] != 0.0 && (geo[0] <= hd.a || geo[0] > hd.b));
        for (int g = 1; g < 4; g++) bad = bad || geo[g] < 0.0 || geo[g] > 0.5;
        bad = bad || geo[4] < 0.0 || geo[4] > 100.0;
        if (n_geo == 9) {   /* v5: throat, first step, step, inner hole */
            bad = bad || geo[5] < 0.0 || geo[5] > 0.1;
            bad = bad || geo[6] < 0.0 || geo[6] > 90.0 || geo[7] < 0.0 || geo[7] > 90.0;
            bad = bad || geo[8] < 0.0 || geo[8] > 0.1;
        }
        if (bad) {
            fprintf(stderr, "[cavity_field] v4 geometry implausible (b_cav=%g m, aperture=%g m, "
                    "pipe=%g m, pipe_len=%g m, passes=%g) -- header says v%u, but is the "
                    "geometry block really there, in this layout?\n",
                    geo[0], geo[1], geo[2], geo[3], geo[4], hd.version);
            fclose(fp); return 1;
        }
    }
    if (hd.Nr <= 0 || hd.Nphi <= 0 || hd.Nz_cav <= 0) {
        fprintf(stderr, "[cavity_field] bad grid sizes: Nr=%d Nphi=%d Nz=%d\n",
                hd.Nr, hd.Nphi, hd.Nz_cav);
        fclose(fp); return 1;
    }

    const size_t N    = (size_t)hd.Nr * (size_t)hd.Nphi * (size_t)hd.Nz_cav;
    const size_t Sz   = N * sizeof(double);
    const double sixN = 6.0 * (double)Sz / (1024.0 * 1024.0);

    printf("[cavity_field] loading '%s'\n", filename);
    printf("    grid: Nr=%d  Nphi=%d  Nz_cav=%d   (%.1f MB)\n",
           hd.Nr, hd.Nphi, hd.Nz_cav, sixN);
    printf("    a=%.4f m  b_outer=%.4f m  L=%.4f m\n", hd.a, hd.b, hd.L);
    printf("    dr=%.4e  dphi=%.4e  dz=%.4e\n", hd.dr, hd.dphi, hd.dz);
    printf("    omega=%.6e rad/s  ( f = %.4f MHz )\n",
           hd.omega, hd.freq_Hz / 1.0e6);
    if (hd.version >= 3u)   /* v3/v4 tail: 88 pre-norm peak, 96 divisor, 104 V_gap, 112 convention */
        printf("    tail: pre-norm peak|Er| %.5f  divisor %.5f  V_gap %.5f  norm convention %.0f\n",
               hd.peak_Er_before_norm, hd._reserved[0], hd._reserved[1], hd._reserved[2]);
    if (hd.version >= 4u)
        printf("    geometry: b_cav=%.4f m  aperture=%.1f mm  pipe=%.1f mm  pipe_len=%.1f mm  passes=%.0f\n",
               geo[0], geo[1]*1e3, geo[2]*1e3, geo[3]*1e3, geo[4]);
    if (hd.version == 5u) {
        char ih[32];
        if (geo[8] > 0.0) snprintf(ih, sizeof(ih), "%.1f mm", geo[8]*1e3);
        else              snprintf(ih, sizeof(ih), "CLOSED");
        printf("    throat=%.2f mm  hole pattern: first step %.1f deg, then %.1f deg  inner holes %s\n",
               geo[5]*1e3, geo[6], geo[7], ih);
    }
    else
        printf("    geometry: not recorded in a v%u bin\n", hd.version);

    double* h_buf = (double*)malloc(Sz);
    if (!h_buf) {
        fprintf(stderr, "[cavity_field] host alloc fail (%.1f MB)\n", Sz/1e6);
        fclose(fp); return 1;
    }

    double* d_arrs[6] = {0};
    const char* names[6] = {"Er","Ephi","Ez","Br","Bphi","Bz"};
    for (int c = 0; c < 6; c++) {
        if (_check_cuda(cudaMalloc(&d_arrs[c], Sz), names[c])) {
            for (int k = 0; k < c; k++) cudaFree(d_arrs[k]);
            free(h_buf); fclose(fp); return 1;
        }
    }

    for (int c = 0; c < 6; c++) {
        if (_read_into(fp, h_buf, Sz, names[c])) {
            for (int k = 0; k < 6; k++) cudaFree(d_arrs[k]);
            free(h_buf); fclose(fp); return 1;
        }
        if (_check_cuda(cudaMemcpy(d_arrs[c], h_buf, Sz, cudaMemcpyHostToDevice),
                        names[c])) {
            for (int k = 0; k < 6; k++) cudaFree(d_arrs[k]);
            free(h_buf); fclose(fp); return 1;
        }
    }
    free(h_buf);
    fclose(fp);

    double z_off = (z_cav_offset_m > 0.0) ? z_cav_offset_m : 0.5 * hd.L;

    handle->p.Nr           = hd.Nr;
    handle->p.Nphi         = hd.Nphi;
    handle->p.Nz_cav       = hd.Nz_cav;
    handle->p.a            = hd.a;
    handle->p.b_outer      = hd.b;
    handle->p.L            = hd.L;
    handle->p.dr           = hd.dr;
    handle->p.dphi         = hd.dphi;
    handle->p.dz           = hd.dz;
    handle->p.inv_dr       = 1.0 / hd.dr;
    handle->p.inv_dphi     = 1.0 / hd.dphi;
    handle->p.inv_dz       = 1.0 / hd.dz;
    handle->p.omega        = hd.omega;
    handle->p.phi0         = phi0_rad;
    handle->p.E_scale      = peak_Er_V_per_m;
    handle->p.version         = hd.version;
    handle->p.b_cavity        = geo[0];
    handle->p.aperture_radius = geo[1];
    handle->p.pipe_radius     = geo[2];
    handle->p.pipe_length     = geo[3];
    handle->p.num_passes      = geo[4];
    handle->p.throat_length     = geo[5];
    handle->p.pattern_first_deg = geo[6];
    handle->p.pattern_step_deg  = geo[7];
    handle->p.inner_hole_radius = geo[8];
    handle->p.phi_rot         = 0.0;   /* pass-1 line; the driver sets it per pass */
    handle->p.B_scale      = peak_Er_V_per_m;
    handle->p.z_cav_offset = z_off;

    handle->d_Er   = d_arrs[0];
    handle->d_Ephi = d_arrs[1];
    handle->d_Ez   = d_arrs[2];
    handle->d_Br   = d_arrs[3];
    handle->d_Bphi = d_arrs[4];
    handle->d_Bz   = d_arrs[5];

    printf("    E_scale  = %.4e V/m\n", handle->p.E_scale);
    printf("    phi0     = %.6f rad\n", handle->p.phi0);
    printf("    z_cav_off= %.4f m (default L/2 = %.4f)\n",
           handle->p.z_cav_offset, 0.5 * hd.L);
    return 0;
}

extern "C"
void cavity_field_free(CavityHandle* handle)
{
    if (!handle) return;
    if (handle->d_Er)   cudaFree((void*)handle->d_Er);
    if (handle->d_Ephi) cudaFree((void*)handle->d_Ephi);
    if (handle->d_Ez)   cudaFree((void*)handle->d_Ez);
    if (handle->d_Br)   cudaFree((void*)handle->d_Br);
    if (handle->d_Bphi) cudaFree((void*)handle->d_Bphi);
    if (handle->d_Bz)   cudaFree((void*)handle->d_Bz);
    memset(handle, 0, sizeof(*handle));
}

extern "C"
double cavity_field_phi0_for_centroid_at_origin(double omega,
                                                double t_cross_seconds)
{
    double v = -omega * t_cross_seconds;
    double tp = 2.0 * M_PI;
    v = fmod(v, tp);
    if (v < 0.0) v += tp;
    return v;
}
