/*=============================================================================
 * magnet_fieldmap.cu -- field-map drop-in replacement for magnet_apply().
 *
 * Transports the recirculated beam through the REAL CST magnet field (loaded
 * from a .mag file) by B-only Boris integration, instead of the analytic
 * hard-edge transfer matrix. Same call signature as magnet_apply().
 *
 * Per-pass the field is scaled (path-independent trim on the design arc) so the
 * co-tracked reference bends theta. Dispersion is referenced to the beam
 * centroid. Transit time is the real integrated time of flight. Particles that
 * exceed the pole gap, leave the grid, or run away are culled -- and now the
 * loss reason is broken out so gap-loss vs phase/optics-loss is visible.
 *===========================================================================*/
#include "magnet.cuh"          // MagnetParams, ExitRecord, StagedParticle
#include "constants.h"         // vel_c, RF_PERIOD
#include "magnet_field.h"
#include "magnet_transport.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef MT_DT
#define MT_DT 1.5e-13          // Boris step [s]
#endif
/* MT_EDGE_DEG / MT_RAP / MT_ZGAP are now FALLBACKS ONLY.
 *
 * They used to be the live values, which forced every magnet to share M1's pole
 * geometry -- wrong the moment M2..M9 exist with a different pole. The live values
 * are now per-magnet: MagnetParams::zgap, ::rap and ::edge.
 *
 * These defaults are also STALE: they describe the July rho=163 mm magnet, which
 * no longer exists. They are used only when a MagnetParams arrives with zgap or rap
 * <= 0, and that case is reported loudly. Do not "fix" them by editing the numbers;
 * fix the caller so it fills the struct. */
#ifndef MT_EDGE_DEG
#define MT_EDGE_DEG 0.0        // fallback only. On the map path the edge angle is
                               // baked into the field -- a thin-lens kick on top of
                               // it double-counts. Default 0 is the safe value.
#endif
#ifndef MT_RAP
#define MT_RAP 0.025           // fallback only: radial half-aperture [m] about the
                               // design orbit, enforced only INSIDE the body.
                               // (The MuMetal sleeve bore is a DRIFT aperture, not
                               //  this one -- do not confuse them.)
#endif
#ifndef MT_ZGAP
#define MT_ZGAP 0.025          // fallback only: pole half-gap [m]. 25 mm is the
                               // 50 mm ID beam pipe, which is the BINDING vertical
                               // aperture -- tighter than M1's 30 mm pole half-gap.
#endif

/* One entry per loaded map. `theta_deg`/`rho_m` record the geometry the map was
 * SOLVED FOR, so a geometry mismatch is DERIVED at apply time rather than tracked
 * by a hand-set flag that can drift out of sync with the thing it describes. */
struct MapSlot {
    MagnetField f;
    bool        ok        = false;
    double      theta_deg = 0.0;
    double      rho_m     = 0.0;
    double      rmap_m    = 0.0;   /* reference-orbit (sleeve-axis) radius the map was
                                      converted on; 0 = no placement (see sampleB) */
    char        path[256] = {0};
};
static MapSlot g_maps[N_MAP_SLOTS];

bool magnet_field_have(int slot){
    return slot>=0 && slot<N_MAP_SLOTS && g_maps[slot].ok;
}

bool magnet_field_load_slot(const char* path, int slot,
                            double theta_solved_deg, double rho_solved_m)
{
    if (slot<0 || slot>=N_MAP_SLOTS){
        printf("[magnet_fieldmap] BAD SLOT %d (have %d)\n", slot, N_MAP_SLOTS);
        return false;
    }
    MapSlot& S = g_maps[slot];
    S.ok = load_magnet_field(path, S.f);
    if (S.ok){
        S.theta_deg = theta_solved_deg;
        S.rho_m     = rho_solved_m;
        snprintf(S.path, sizeof(S.path), "%s", path);
        /* Body probe on the design orbit at 45 deg, so it works for ANY geometry.
         * (The old fixed probe at (0.08,0.03) plus its "expect ~267" text was tied
         * to the retired rho=163 magnet and printed a misleading expectation.) */
        double a=45.0*M_PI/180.0;
        double px=rho_solved_m*sin(a), py=rho_solved_m*(1.0-cos(a));
        double bx,by,bz; magnet_B_at(S.f, px, py, 0.0, bx,by,bz);
        printf("[magnet_fieldmap] slot %d <- %s : grid %dx%dx%d, d=%.4f m | "
               "solved for %.1f deg, rho %.1f mm | Bz on orbit @45 deg = %.1f G\n",
               slot, path, S.f.nx, S.f.ny, S.f.nz, S.f.dx,
               theta_solved_deg, rho_solved_m*1e3, bz*1e4);
    } else {
        printf("[magnet_fieldmap] slot %d: FAILED to load %s\n", slot, path);
    }
    return S.ok;
}

/* Frozen machine (tracker switch mload=): the field trim and the reference orbit use
 * the magnet's saved design energy m->KE_design instead of the mean energy of the beam
 * that arrives, so an error upstream is not trimmed away here. Off by default. */
static int g_trim_frozen = 0;
void magnet_field_set_frozen(int on){ g_trim_frozen = on; }

/* mtrim= (tracker switch): per magnet, the mean arriving energy of the reference run [keV].
 * When > 0 and the machine is frozen, the trim energy becomes KE_design + (arriving now -
 * reference): the field follows an upstream energy change with the tuned machine's ratio. */
void magnet_field_set_exitwall(int on){ mt::g_exit_wall = on; }   /* mexit= (magnet_transport.h) */

static double g_trim_ref[10] = {0};
void magnet_field_set_trimref(const double* Eref_keV, int n){
    for (int k=0;k<10;k++) g_trim_ref[k] = (k<n)? Eref_keV[k] : 0.0;
}

/* Field-error knobs (tracker switches berr1=, berr2=, berr39=): a fractional scale on the
 * field after the trim, B -> (1+berr) f_B B_map, the same on every magnet of a group
 * (M1; M2; M3-M9). The reference orbit, exit plane and closure keep the trimmed field;
 * only the particles see the error. 0 = off. */
static double g_berr1 = 0.0, g_berr2 = 0.0, g_berr39 = 0.0;
void magnet_field_set_berr(double b1, double b2, double b39){ g_berr1=b1; g_berr2=b2; g_berr39=b39; }

bool magnet_field_set_rmap(int slot, double rmap_m)
{
    if (!magnet_field_have(slot)) return false;
    g_maps[slot].rmap_m = rmap_m;
    printf("[magnet_fieldmap] slot %d: map reference orbit %.2f mm -- each magnet on this "
           "slot is placed so its design orbit runs down the map's sleeve axis\n",
           slot, rmap_m*1e3);
    return true;
}

extern "C" bool magnet_field_load(const char* path)
{
    printf("[magnet_fieldmap] BUILD v8  per-magnet zgap/rap/edge | %d map slots | "
           "fallbacks edge=%.1f deg rap=%.0f mm zgap=%.0f mm\n",
           N_MAP_SLOTS,(double)MT_EDGE_DEG,(double)MT_RAP*1e3,(double)MT_ZGAP*1e3);
    /* M1 as built: 190 deg, rho 99.2 mm (HANDOFF_M1_complete.md section 2). */
    return magnet_field_load_slot(path, MAP_SLOT_M1, 190.0, 0.0992);
}


/* Reference transit through a magnet WITHOUT transporting any beam: the time
 * from the exit-record plane (x = -drift) through drift + arc + drift to the
 * re-entry plane -- exactly the external segment the closure must fit into the
 * RF period.  Mirrors magnet_field_apply's reference setup, so the number it
 * returns is the one the tracker will actually realise.  Returns -1 on failure.
 * Used to close M2..M9 on their REAL transit: through a soft fringe the beam
 * begins curving before the nominal pole face, so its real path exceeds the
 * analytic 2d + rho*theta by several percent, and an analytic closure slips. */
double magnet_field_ref_transit(const MagnetParams* m, double KE_keV, double* bend_deg_out)
{
    int slot=m->map_slot;
    if (!magnet_field_have(slot)) return -1.0;
    const MagnetField& F=g_maps[slot].f;
    double zgap=(m->zgap>0.0)?m->zgap:MT_ZGAP, rap=(m->rap>0.0)?m->rap:MT_RAP;
    double KE=KE_keV*1e3;                                   /* eV */
    double dmag=std::fabs(m->drift), xe=-dmag, xmin=F.x0+2.0*F.dx;
    if (xe<xmin) xe=xmin;
    double pc=sqrt((KE+mt::MC2)*(KE+mt::MC2)-mt::MC2*mt::MC2), Brho=pc/mt::C;
    MagnetTransport T;
    if (!T.init_folded(&F,KE,MT_DT,xe,dmag,zgap,m->theta,m->rho,Brho,rap,
                       g_maps[slot].rmap_m)) return -1.0;
    if (bend_deg_out) *bend_deg_out=T.bend_rad*180.0/M_PI;
    return T.ref_t;
}

int magnet_field_apply(int mag_index, const MagnetParams* mags,
                       const ExitRecord* h_exit, int n_exit,
                       StagedParticle* h_staged,
                       double* mean_transit, double* sync_resid,
                       int* placeholder_out)
{
    const MagnetParams* m = &mags[mag_index];
    if (placeholder_out) *placeholder_out = 0;
    int slot = m->map_slot;
    if (!magnet_field_have(slot)){
        /* Never fail silently: returning 0 staged looks identical to total beam
         * loss in the output, and that ambiguity is how a broken run gets read as
         * a physics result. */
        printf("[magnet_fieldmap] *** mag %d (pass %d): map slot %d IS NOT LOADED "
               "-- 0 staged, run is INVALID from here ***\n",
               mag_index, mag_index+2, slot);
        if(mean_transit)*mean_transit=0; if(sync_resid)*sync_resid=0;
        if(placeholder_out)*placeholder_out=1;
        return 0;
    }
    if (n_exit<=0){
        if(mean_transit)*mean_transit=0; if(sync_resid)*sync_resid=0; return 0; }
    MapSlot& S = g_maps[slot];
    const MagnetField& g_magmap = S.f;

    /* ---- per-magnet apertures, with a loud fallback if the caller left them
     * unset. Silently substituting M1's pole for M2..M9 is exactly the kind of
     * inherited default that has to be visible. ---- */
    double zgap = m->zgap, rap = m->rap;
    if (zgap<=0.0 || rap<=0.0){
        printf("[magnet_fieldmap] *** mag %d: zgap/rap NOT SET -- falling back to "
               "compile-time %.0f/%.0f mm. Fix the caller. ***\n",
               mag_index,(double)MT_ZGAP*1e3,(double)MT_RAP*1e3);
        if (zgap<=0.0) zgap = MT_ZGAP;
        if (rap <=0.0) rap  = MT_RAP;
    }

    /* ---- DERIVED geometry-mismatch check. Not a flag someone sets: the map
     * carries the geometry it was solved for, and we compare. ---- */
    double theta_deg = m->theta*180.0/M_PI;
    /* rho tolerance is RELATIVE, 5 %: M2..M9 share one pole, and their design
     * orbits legitimately walk 170.2 -> 174.1 mm inside it (2.3 %) because the
     * closure moves each magnet's mounting radius.  A different MAGNET -- M1's
     * 99.2 mm map used for a 172 mm magnet -- is off by ~40 % and still flagged. */
    bool mismatch = (std::fabs(theta_deg - S.theta_deg) > 0.05) ||
                    (std::fabs(m->rho    - S.rho_m)     > 0.05*S.rho_m);
    if (mismatch){
        if (placeholder_out) *placeholder_out = 1;
        printf("\n*** PASS %d: using %s map (%.0f deg, rho %.1f mm) at %.0f deg, "
               "rho %.1f mm -- TRANSMISSION MEANINGLESS ***\n",
               mag_index+2, S.path, S.theta_deg, S.rho_m*1e3, theta_deg, m->rho*1e3);
    }

    // centroid energy (dispersion/orbit reference)
    double sumKE=0.0;
    for (int i=0;i<n_exit;i++) sumKE += h_exit[i].KE_keV*1e3;
    double KE_c = sumKE/n_exit;
    const double KE_beam = KE_c;
    if (g_trim_frozen && m->KE_design>0.0){
        KE_c = m->KE_design*1e3;                                       /* mload=: saved design energy */
        if (mag_index>=0 && mag_index<10 && g_trim_ref[mag_index]>0.0){ /* mtrim=: follow the beam */
            KE_c += KE_beam - g_trim_ref[mag_index]*1e3;
            printf("[magnet_fieldmap] mag %d: mtrim -- beam arrives at %.2f keV (reference %.2f keV): "
                   "trim %.2f keV (saved %.2f keV)\n",
                   mag_index, KE_beam*1e-3, g_trim_ref[mag_index], KE_c*1e-3, m->KE_design);
        }
    }

    // ---- DIAGNOSTIC: what does this magnet actually RECEIVE? ----
    { double my=0,mz=0,myp=0,mzp=0;
      for(int i=0;i<n_exit;i++){ my+=h_exit[i].y; mz+=h_exit[i].z; myp+=h_exit[i].yp; mzp+=h_exit[i].zp; }
      my/=n_exit; mz/=n_exit; myp/=n_exit; mzp/=n_exit;
      double sy=0,sz=0,syp=0,szp=0; int nz30=0;
      for(int i=0;i<n_exit;i++){
        double dy=h_exit[i].y-my, dz=h_exit[i].z-mz, dyp=h_exit[i].yp-myp, dzp=h_exit[i].zp-mzp;
        sy+=dy*dy; sz+=dz*dz; syp+=dyp*dyp; szp+=dzp*dzp;
        if (std::fabs(h_exit[i].z)>zgap) nz30++;
      }
      sy/=n_exit; sz/=n_exit; syp/=n_exit; szp/=n_exit;
      printf("[dbg-in]  mag %d: N=%d | <y>=%.2f <z>=%.2f mm  <yp>=%.2f <zp>=%.2f mr | "
             "y_rms=%.2f z_rms=%.2f mm  yp_rms=%.2f zp_rms=%.2f mr | already |z|>gap at entry: %d\n",
             mag_index, n_exit, my*1e3, mz*1e3, myp*1e3, mzp*1e3,
             sqrt(sy)*1e3, sqrt(sz)*1e3, sqrt(syp)*1e3, sqrt(szp)*1e3, nz30);
    }

    // launch on the approach orbit at x = -|drift| (drift is stored signed)
    double dmag = std::fabs(m->drift);
    double x_entrance = -dmag;
    double xmin = g_magmap.x0 + 2.0*g_magmap.dx;
    if (x_entrance < xmin) x_entrance = xmin;

    // Brho from mt::MC2 (immune to constants.h rest-mass unit issues)
    double pc_eV = sqrt((KE_c+mt::MC2)*(KE_c+mt::MC2) - mt::MC2*mt::MC2);
    double Brho  = pc_eV / mt::C;
    double beta_c = beta_from_gamma(gamma_from_KE(KE_c));

    // Thin-lens edge kick emulating a pole-face tilt of MT_EDGE_DEG.
    // Horizontal: yp += te*y (defocus).  Vertical: zp -= te*z (focus).
    // The on-axis reference is unaffected (kick is proportional to y,z).
    double edge_deg = m->edge*180.0/M_PI;
    double te = tan(m->edge)/m->rho;

    MagnetTransport T;
    bool ok = T.init_folded(&g_magmap, KE_c, MT_DT, x_entrance, dmag, zgap,
                            m->theta, m->rho, Brho, rap, S.rmap_m);
    if (ok && S.rmap_m>0.0)
        printf("[magnet_fieldmap] mag %d: placed on map orbit %.2f mm, design orbit %.2f mm "
               "(in-plane scale %.5f)\n", mag_index, S.rmap_m*1e3, m->rho*1e3, S.rmap_m/m->rho);
    if (ok && mt::g_exit_wall)
        printf("[mexit] mag %d: exit plane at the wall, moved back %.1f mm | straight drift added "
               "before the map edge %.1f mm\n", mag_index, T.exit_shift*1e3, T.pre_gap*1e3);
    if (!ok){
        printf("[magnet_fieldmap] mag %d: reference failed to traverse the map\n", mag_index);
        if(mean_transit)*mean_transit=0; if(sync_resid)*sync_resid=0; return 0;
    }
    {   /* berr: applied after the reference is set, so only the particles see it */
        double be = (mag_index==0)? g_berr1 : (mag_index==1)? g_berr2 : g_berr39;
        if (be!=0.0){
            T.bscale *= (1.0+be);
            printf("[magnet_fieldmap] mag %d: field error %+.4f %% after the trim (bscale -> %.6f)\n",
                   mag_index, be*100.0, T.bscale);
        }
    }

    // ---- DIAGNOSTIC 1: transit path breakdown (is the ~5% excess real?) ----
    double ext_transit = m->ext_path/(beta_c*vel_c);
    double ref_path    = T.ref_t*beta_c*vel_c;            // actual ref path length [m]
    double arc_only    = m->rho*m->theta;                 // hard-edge sector arc
    printf("[dbg-path] mag %d: ref_transit=%.4f ns  ext_transit=%.4f ns  ratio=%.4f | "
           "ref_path=%.4f m  ext_path=%.4f m  arc(rho*theta)=%.4f  2*drift=%.4f\n",
           mag_index, T.ref_t*1e9, ext_transit*1e9, T.ref_t/ext_transit,
           ref_path, m->ext_path, arc_only, 2.0*dmag);

    printf("[magnet_fieldmap] mag %d: KE_c=%.1f keV  bscale=%.4f  ref_bend=%.2f deg  "
           "ref_transit=%.4f ns (analytic %.4f ns)  edge=%.1f deg\n",
           mag_index, KE_c*1e-3, T.bscale, T.bend_rad*180.0/M_PI,
           T.ref_t*1e9, ext_transit*1e9, edge_deg);

    // transport all particles (parallel), recording per-particle loss reason
    std::vector<double> oy(n_exit),oyp(n_exit),oz(n_exit),ozp(n_exit),otr(n_exit);
    std::vector<char>   reason(n_exit,0);   // 0 ok,1 gap,2 runaway,3 no-exit,4 radial,5 off-axis
    std::vector<double> zmx(n_exit,0.0);
    std::vector<char>   crossed(n_exit,0);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic,64)
    #endif
    for (int i=0;i<n_exit;i++){
        double KE=h_exit[i].KE_keV*1e3;
        double y,yp,z,zp,tr;
        double zm=0; bool cr=false;
        double yi=h_exit[i].y,  zi=h_exit[i].z;
        double ypi=h_exit[i].yp + te*yi;      // entrance edge kick
        double zpi=h_exit[i].zp - te*zi;
        int rc=T.transport(yi,ypi,zi,zpi,KE,y,yp,z,zp,tr,&zm,&cr);
        reason[i]=(char)rc; zmx[i]=zm; crossed[i]=cr?1:0;
        if (rc==0){
            yp += te*y;  zp -= te*z;          // exit edge kick
            oy[i]=y;oyp[i]=yp;oz[i]=z;ozp[i]=zp;otr[i]=tr;
        }
    }

    int nkeep=0, n_gap=0, n_run=0, n_grid=0, n_rad=0, n_ang=0;
    double sum_t=0,sum_tinj=0,sum_tinj2=0;
    for (int i=0;i<n_exit;i++){
        if(reason[i]==1){ n_gap++;  continue; }
        if(reason[i]==2){ n_run++;  continue; }
        if(reason[i]==3){ n_grid++; continue; }
        if(reason[i]==4){ n_rad++;  continue; }
        if(reason[i]==5){ n_ang++;  continue; }
        double t_inj = h_exit[i].t_cross + otr[i];
        h_staged[nkeep].y=oy[i];  h_staged[nkeep].z=oz[i];
        h_staged[nkeep].yp=oyp[i]; h_staged[nkeep].zp=ozp[i];
        h_staged[nkeep].KE_keV=h_exit[i].KE_keV;
        h_staged[nkeep].t_inj=t_inj;
        sum_t+=otr[i]; sum_tinj+=t_inj; sum_tinj2+=t_inj*t_inj; nkeep++;
    }
    if (nkeep>0){
        double mt=sum_t/nkeep, mean=sum_tinj/nkeep;
        double rms=sqrt(fmax(0.0,sum_tinj2/nkeep-mean*mean));
        if(mean_transit)*mean_transit=mt;
        if(sync_resid)  *sync_resid=rms/RF_PERIOD;
    } else { if(mean_transit)*mean_transit=0; if(sync_resid)*sync_resid=0; }

    // ---- DIAGNOSTIC 2: loss breakdown (gap vs grid-exit vs runaway) ----
    // independent tallies (a particle can both hit the gap AND fail to exit)
    int n_nocross=0; double zmax_all=0.0, zmax_lost=0.0;
    for (int i=0;i<n_exit;i++){
        if(!crossed[i]) n_nocross++;
        if(zmx[i]>zmax_all) zmax_all=zmx[i];
        if(reason[i]!=0 && zmx[i]>zmax_lost) zmax_lost=zmx[i];
    }
    printf("[magnet_fieldmap] mag %d: staged %d / %d  "
           "(lost: gap=%d  radial=%d  off-axis=%d  no-exit=%d  runaway=%d)  [rap=%.0f mm]\n",
           mag_index, nkeep, n_exit, n_gap, n_rad, n_ang, n_grid, n_run, rap*1e3);

    // ---- DIAGNOSTIC: what does this magnet HAND OFF? ----
    if (nkeep>0){
        double my=0,mz=0,myp=0,mzp=0;
        for(int i=0;i<nkeep;i++){ my+=h_staged[i].y; mz+=h_staged[i].z;
                                  myp+=h_staged[i].yp; mzp+=h_staged[i].zp; }
        my/=nkeep; mz/=nkeep; myp/=nkeep; mzp/=nkeep;
        double sy=0,sz=0,syp=0,szp=0,syyp=0;
        for(int i=0;i<nkeep;i++){
            double dy=h_staged[i].y-my, dz=h_staged[i].z-mz;
            double dyp=h_staged[i].yp-myp, dzp=h_staged[i].zp-mzp;
            sy+=dy*dy; sz+=dz*dz; syp+=dyp*dyp; szp+=dzp*dzp; syyp+=dy*dyp;
        }
        sy/=nkeep; sz/=nkeep; syp/=nkeep; szp/=nkeep; syyp/=nkeep;
        printf("[dbg-out] mag %d: <y>=%.2f <z>=%.2f mm  <yp>=%.2f <zp>=%.2f mr | "
               "y_rms=%.2f z_rms=%.2f mm  yp_rms=%.2f zp_rms=%.2f mr | e_y=%.2f mm-mrad\n",
               mag_index, my*1e3, mz*1e3, myp*1e3, mzp*1e3,
               sqrt(sy)*1e3, sqrt(sz)*1e3, sqrt(syp)*1e3, sqrt(szp)*1e3,
               sqrt(fmax(0.0,sy*syp-syyp*syyp))*1e6);
    }
    if (mismatch)
        printf("*** PASS %d ABOVE RAN ON THE %s MAP -- NOT A RESULT ***\n",
               mag_index+2, S.path);
    return nkeep;
}
