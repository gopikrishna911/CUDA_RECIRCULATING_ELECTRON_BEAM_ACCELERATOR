#include "magnet.cuh"
#include <math.h>
#include <stdio.h>

/*=============================================================================
 * Helpers (all host-side; energies in eV, momenta in SI kg*m/s).
 *============================================================================*/
static const double B_OUTER  = 1.0;            // cavity outer radius [m]
static const double DT_PASS  = 1.0e6;          // nominal energy gain per pass [eV]
static const double BEND_DEG = 198.0;          // bend angle per magnet [deg]
static const double K_GEOM   = 6.314;          // closure constant d = -b + K*rho
                                               // (fixed by the 18-deg rose geometry)

static void beta_gamma(double KE_eV, double* beta, double* gamma) {
    double g = 1.0 + KE_eV / rest_mE;
    *gamma = g;
    *beta  = sqrt(1.0 - 1.0/(g*g));
}

static double momentum_SI(double KE_eV) {
    // pc[eV] = sqrt((KE+mc2)^2 - mc2^2); p = pc*e/c
    double E = KE_eV + rest_mE;
    double pc = sqrt(E*E - rest_mE*rest_mE);     // eV
    return pc * e_chg / vel_c;                    // kg m/s
}

/* In-cavity half-pass times: beam crosses the 2*b diameter with energy ramping
 * linearly T_in -> T_out. Returns (first half: entry->center, second: center->exit). */
static void halfpass_times(double Tin, double Tout, double* t_first, double* t_second) {
    const int nseg = 4000;
    double diam = 2.0 * B_OUTER;
    double dx_l = diam / nseg;
    double cum = 0.0, t_mid = -1.0;
    for (int i = 0; i < nseg; i++) {
        double f0 = (double)i/nseg, f1 = (double)(i+1)/nseg;
        double b0, g0, b1, g1;
        beta_gamma(Tin + f0*(Tout-Tin), &b0, &g0);
        beta_gamma(Tin + f1*(Tout-Tin), &b1, &g1);
        double v = 0.5*(b0+b1)*vel_c;
        cum += dx_l / v;
        if (t_mid < 0.0 && (f1 >= 0.5)) t_mid = cum;   // ~midpoint time
    }
    *t_first  = t_mid;
    *t_second = cum - t_mid;
}

/*=============================================================================
 * Build the nominal magnet parameter table from the per-pass kinematics.
 *============================================================================*/
void magnet_build_params(MagnetParams* mags, double edge_angle_deg) {
    double theta = BEND_DEG * PI / 180.0;
    double edge  = edge_angle_deg * PI / 180.0;

    printf("\n=== recirculation magnet design (%d magnets, %.0f deg bend) ===\n",
           N_MAGNETS, BEND_DEG);
    printf("    edge-angle (vertical focusing) = %.1f deg\n", edge_angle_deg);
    printf("%4s %10s %9s %8s %8s %5s %8s\n",
           "mag","KE[MeV]","rho[m]","drift[m]","B[T]","Nrf","ext[m]");

    for (int k = 1; k <= N_MAGNETS; k++) {
        double Tin_k  = T0 + (k-1)*DT_PASS;
        double Tout_k = T0 + k*DT_PASS;          // energy in the magnet (exit of pass k)
        double Tin_k1 = T0 + k*DT_PASS;
        double Tout_k1= T0 + (k+1)*DT_PASS;

        double t1a, t2a, t1b, t2b;
        halfpass_times(Tin_k,  Tout_k,  &t1a, &t2a);   // 2nd half of pass k  -> t2a
        halfpass_times(Tin_k1, Tout_k1, &t1b, &t2b);   // 1st half of pass k+1 -> t1b

        double beta, gamma; beta_gamma(Tout_k, &beta, &gamma);
        double v = beta * vel_c;

        int Nrf = 1;
        while (Nrf*RF_PERIOD - t2a - t1b <= 0.0) Nrf++;
        double ext_time = Nrf*RF_PERIOD - t2a - t1b;
        double ext_path = ext_time * v;

        double rho   = (ext_path + 2.0*B_OUTER) / (2.0*K_GEOM + theta);
        double drift = 0.5*(ext_path - rho*theta);
        double p     = momentum_SI(Tout_k);
        double B     = p / (e_chg * rho);        // B*rho = p/q

        MagnetParams* m = &mags[k-1];
        m->theta = theta; m->rho = rho; m->drift = drift; m->edge = edge;
        m->ext_path = ext_path; m->p_design = p; m->KE_design = Tout_k/1e3;
        m->B_field = B; m->Nrf = Nrf;

        printf("%4d %10.3f %9.4f %8.4f %8.4f %5d %8.4f\n",
               k, Tout_k/1e6, rho, drift, B, Nrf, ext_path);
    }
    printf("===============================================================\n");
}

/*=============================================================================
 * Apply one magnet's transfer map to the exit records of the finished pass.
 * Full map:  Drift(d) -> Edge -> Sector(theta,rho) -> Edge -> Drift(d)
 * Bend plane = (y,yp) with dispersion; vertical = (z,zp).
 *============================================================================*/
int magnet_apply(int mag_index, const MagnetParams* mags,
                 const ExitRecord* h_exit, int n_exit,
                 StagedParticle* h_staged,
                 double* mean_transit, double* sync_resid)
{
    const MagnetParams* m = &mags[mag_index];
    double th = m->theta, rho = m->rho, d = m->drift, edge = m->edge;
    double cs = cos(th), sn = sin(th);
    double te = tan(edge)/rho;                 // edge-focusing strength
    double disp_y  = rho*(1.0 - cs);           // dispersion at exit
    double disp_yp = sn;

    // first pass over particles: compute transit times and the mean (centroid)
    // momentum. The dispersion reference must be the beam's OWN centroid, not
    // the nominal design momentum -- otherwise a beam whose actual energy
    // differs from the nominal design (the cavity delivers ~890 keV/pass, not
    // the nominal 1 MeV) is treated as fully off-momentum and dispersion drives
    // the entire centroid off-axis into the aperture. Referencing the centroid
    // models a magnet whose field is tuned to the actual pass energy.
    double sum_t = 0.0, sum_p = 0.0;
    double* transit = (double*)malloc((size_t)n_exit*sizeof(double));
    for (int i = 0; i < n_exit; i++) {
        double KE = h_exit[i].KE_keV * 1e3;     // eV
        double beta, gamma; beta_gamma(KE, &beta, &gamma);
        transit[i] = m->ext_path / (beta*vel_c);
        sum_t  += transit[i];
        sum_p  += momentum_SI(KE);
    }
    double mt    = sum_t / n_exit;
    double p_ref = sum_p / n_exit;              // beam centroid momentum

    // second pass: apply the optical map and stage
    double sum_tinj=0, sum_tinj2=0;
    for (int i = 0; i < n_exit; i++) {
        double KE = h_exit[i].KE_keV * 1e3;
        double p  = momentum_SI(KE);
        double delta = (p - p_ref) / p_ref;     // deviation from the centroid

        double y = h_exit[i].y,  yp = h_exit[i].yp;
        double z = h_exit[i].z,  zp = h_exit[i].zp;

        // entrance drift
        y += d*yp;  z += d*zp;
        // entrance edge (focus z, defocus y)
        yp += te*y;  zp -= te*z;
        // sector body (dispersion in bend plane; vertical drifts over the arc)
        double y2  =  cs*y + rho*sn*yp + disp_y*delta;
        double yp2 = -(sn/rho)*y + cs*yp + disp_yp*delta;
        double z2  =  z + rho*th*zp;
        double zp2 =  zp;
        y = y2; yp = yp2; z = z2; zp = zp2;
        // exit edge
        yp += te*y;  zp -= te*z;
        // exit drift
        y += d*yp;  z += d*zp;

        // ABSOLUTE lab-time injection at the next cavity entrance. Carrying the
        // real clock (rather than re-centering each pass) is what makes the RF
        // phase at the cavity center carry over pass-to-pass: synchronicity is
        // tested, not assumed.
        double t_inj = h_exit[i].t_cross + transit[i];

        h_staged[i].y = y;  h_staged[i].z = z;
        h_staged[i].yp = yp; h_staged[i].zp = zp;
        h_staged[i].KE_keV = h_exit[i].KE_keV;   // energy unchanged by the magnet
        h_staged[i].t_inj  = t_inj;

        sum_tinj  += t_inj;
        sum_tinj2 += t_inj*t_inj;
    }
    free(transit);

    double mean_tinj = sum_tinj/n_exit;
    double rms_tinj  = sqrt(fmax(0.0, sum_tinj2/n_exit - mean_tinj*mean_tinj));

    if (mean_transit) *mean_transit = mt;
    if (sync_resid)   *sync_resid   = rms_tinj / RF_PERIOD;  // phase smear per pass

    return n_exit;
}
