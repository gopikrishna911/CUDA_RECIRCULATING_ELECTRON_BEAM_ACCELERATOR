/*============================================================================
 * recirc_tracker.cu -- SINGLE-SHOT driver WITH THE MU-METAL SHIELD.
 *
 * Identical to single_shot_driver.cu except that the solenoid's on-axis field is
 * multiplied by the measured mu-metal profile f_in/f_out, taken VERBATIM from
 * solenoid_field.h (the original injector fit). Nothing else changes.
 *
 * HOW THE FIT IS APPLIED (and where it is extrapolated -- read this):
 *   f_in / f_out were fitted for the L_SOL = 0.250 m coil with a 7 cm mu-metal
 *   tape, i.e. the profile is defined on |z| = 0..125 mm (inside) and
 *   125..195 mm (the shielded fringe). Two guards are therefore required:
 *     (a) CLAMP. f_out is a quartic; past ~200 mm it diverges (4x at 250 mm,
 *         418x at 500 mm). The original code applied it unbounded, which is
 *         safe only because the injector box ended at 219 mm. Here the domain
 *         is 3 m, so f_out is clamped at the shield end (125+70 = 195 mm).
 *     (b) GEOMETRY REMAP. For lsol != 0.250 the fit is referenced to the coil
 *         END rather than to absolute z: inside, the argument is scaled so the
 *         coil ends land on the fitted +-125 mm; outside, it is measured from
 *         the coil end starting at 125 mm. This is an EXTRAPOLATION for any
 *         lsol != 0.25 -- the lsol=0.40 case in particular.
 *   The correction is applied to the TABULATED ON-AXIS field, so off-axis
 *   components follow from the paraxial expansion B_r = -(r/2) dBx0/dx and stay
 *   continuous. (The original wrapper applied it only for r < 10 mm, which
 *   would leave most of our 15-20 mm rms beam uncorrected and discontinuous.)
 *
 * Extra knob: mumetal=0|1 (default 1). scan = the two selected design cases,
 * each run with the shield ON and OFF for a direct A/B.
 *
 * Original description follows.
 *----------------------------------------------------------------------------
 * SINGLE-SHOT integrated driver: gun -> solenoid ->
 * drift -> recirculating accelerator cavity pass-1, one particle array, one continuous clock,
 * one space-charge grid. No handoff files.
 *
 * Layout (global x): gun plane x=-0.45; coil centered at x=0 (length lsol);
 * cavity CENTER at x=xcav (knob). Cavity spans xcav+-1.05; bore |x-xcav|<0.3333
 * (radius R_BORE=20mm); gaps open (R_GAP). Geometric floor: xcav >~ lsol/2+1.10.
 *
 * Gun: grid-modulated -- emits ONE 60-deg bunch (T_60=1.552 ns) of ninj
 * macroparticles/step; bunch charge Q = I_PEAK*T_60 (~1.49 nC). The cavity
 * phase offset is auto-compensated for the gun->entrance flight time so the
 * bunch arrives centered on the accelerating crest (PHI_CREST from the probe).
 *
 * Fields: solenoid = closed-form thick-coil on-axis table + paraxial expansion
 * (lsol,ni knobs); cavity = real eigensolver map via cavity_EB_at (all 6
 * components, time-dependent). Space charge: validated deposit/SOR/gather on a
 * single 1 mm-axial grid spanning the whole machine, 1/gamma^2 transverse.
 *
 * Self-tests: [F] long-coil field limit; [P] single on-axis particle from the
 * GUN reproduces the probe's ~857 keV on-crest gain (validates integrated
 * timing); losses are reported by region (pipe / bore / other / reflected).
 *
 * Args: ni= lsol= xcav= ninj= solve= sc= emit= scan
 *   scan = NI sweep at fixed xcav (waist-placement tuning loop)
 * Build:
 *   nvcc -O3 -std=c++17 -arch=sm_86 --fmad=false --prec-div=true \
 *        --prec-sqrt=true single_shot_driver.cu cavity_field.cu -o single_shot_driver
 *==========================================================================*/
#define PUSH_FN __device__
#include "constants.h"
#include "boris_push.h"
#include "cavity_field.cuh"
#include "aperture_field.cuh"
/* hole-lens tables (aperture_field.cuh); on=0 unless aplens=1 */
__constant__ ApTab c_ap;
#include "beam_seam.h"
#include "magnet.cuh"
#include "magnet_fieldmap.cuh"
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cufft.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cmath>
#include <chrono>

//============================ knobs & layout ================================
static const double X_GUN     = -0.45;
static double PHI_CREST = 4.363323;                // 250.0 deg -- FINALISED operating phase (phi= overrides)
static int    g_seam     = 0;         // 1 = run M1 + pass 2 after the shot (seam=)
static double g_edge_deg = 10.0;      // M1 pole-face angle, degrees (edge=)
static double g_drift    = -1.0;      // M1 drift [m]; <0 = derive from step (drift= overrides)
static double g_step     = 18.0;      // M1 rose step, deg; bend = 180 + step (step=)
static const char* g_magmap = "magnet1.mag";  // M1 field map (map= ; "" = analytic)
static bool   g_have_map = false;     // set at startup by magnet_field_load
static double g_mrf      = 1.0;       // loop closes on this many RF periods (mrf=)
/* ---- multi-pass recirculation (M2..M9) ---- */
static const char* g_magmap2 = "";    // M2..M9 shared field map (map2=)
static bool   g_have_map2 = false;
static const char* g_magmap3 = "";    // M3..M9 field map (map3=); "" = M3..M9 stay on map2
/* Reference-orbit (sleeve-axis) radius each map was converted on, mm -- the
 * cst_to_magmap.py --origin. When set, every magnet on that map runs down the
 * map's sleeve axis at its own design radius (magnet_transport.h, sampleB).
 * 0 = unset: lookup exactly as before. */
static double g_mapr = 0.0, g_map2r = 0.0, g_map3r = 0.0;   // mapr= map2r= map3r=
static bool   g_have_map3 = false;
static int    g_npass    = 2;         // passes to track (npass=). DEFAULT 2 reproduces the
                                      // validated pass-1 + M1 + pass-2 reference exactly.
static int    g_sc_hi    = 0;         // space charge for passes >= 3 (sc_hi=). Off by default:
                                      // it falls as 1/gamma^2, already 18x weaker by pass 2.
static double g_step_hi  = 18.0;      // rose step for M2..M9, deg (step_hi=) -> 198 deg bend
static double g_edge_hi  = 0.0;       // EXTRA thin-lens pole-face rotation on M2..M9, deg (edge_hi=),
                                      // on top of the real edge already in their map -- the M2..M9
                                      // counterpart of edge= (which acts on M1 only). Positive adds
                                      // vertical focusing and horizontal defocusing.
static double g_edge_m3  = 0.0;       // EXTRA thin-lens pole-face rotation on M3..M9 only, deg (edge_m3=),
                                      // added on top of edge_hi -- tunes M3..M9 without moving M2.
static double g_edge_m3only = 0.0;    // EXTRA thin-lens pole-face rotation on M3 alone, deg
                                      // (edge_m3only=), on top of edge_hi + edge_m3.
static const double G_PIPE = 0.025;   // beam-pipe radius [m]: round aperture, body and drifts
static const char* g_cavbin = CAVITY_BIN_FILE;  // cavity field file (bin=)
static int    g_m1close  = 0;         // M1 closure (m1close=): 0 analytic with the fixed C2C_MEAS
                                      // (validated reference), 1 on its REAL transit through the map,
                                      // like M2..M9 -- removes M1's timing slip.
static int    g_wall     = 0;         // WALL MODE (wall=1): hand the beam between cavity and magnet
                                      // at the back face of the cavity wall (b_cav + twall), not at
                                      // the old 1.05 m stub end; magnet fringes tracked from there,
                                      // hole at the wall, sharp field walls, pipe-side lens as a kick.
static double g_twall    = 0.003;     // outer wall thickness at the holes [m] (twall=)
static double g_RH       = 0.0;       // handoff radius in wall mode [m]
static double g_xstage   = 0.0;       // staging plane for passes >= 2 (pass 1's phase reference,
                                      // g_xentry, is never moved)
static int    g_aplens   = 0;         // hole lenses at the 4 apertures per pass (aplens=1). Off by
                                      // default so the baseline command reproduces exactly.
static const char* g_apfile = "aperture_fields.bin";   // hole-lens tables (apfile=)
static int    g_passrot  = -1;        // per-pass crossing azimuth (passrot=): 1 on, 0 off,
                                      // -1 auto = on when the bin records its hole pattern (v5+)

static const char* g_dump  = "";       // dump=<prefix>: per pass, write the centre-plane and exit-plane
                                      // particle records to <prefix>_pNN_centre.bin / _exit.bin. "" = off.

/* Crossing of bunches from different passes at the cavity centre (xsrc=).
 * In CW operation every return closes on one RF period, so in each period the bunches
 * of all passes cross the inside of the inner conductor together, along diameters
 * 10 deg and more apart. The tracker follows one pass at a time; with xsrc= it reads
 * the centre-plane dumps (dump=) of an earlier run as the bunches of the OTHER passes,
 * and gives every particle crossing the centre the impulse they exert on it. The
 * physics is that of crossing_dump.py: straight-line motion through the RF-free inside
 * of the inner conductor over +-xwin, the exact field of each uniformly moving source
 * charge (E and B = v x E / c^2), the time integral in closed form, applied as a thin
 * kick at the centre plane. Iterate: run with dump=, rerun with xsrc= on those dumps,
 * until transmission stops changing. "" = off: nothing below runs. */
static const char* g_xsrc  = "";      // xsrc=<prefix>: read <prefix>_pNN_centre.bin
static int    g_xninj = 0;            // xninj=: ninj of the run that wrote those dumps (sets the source charge)
static int    g_xnsrc = 20000;        // xnsrc=: source macroparticles sampled per pass
static double g_xwin  = 0.3333;       // xwin=: half-length [m] of the path inside the inner conductor
static int    g_xlin = 0;             // xlin=1: apply only the linear (lens) part of the crossing kick,
                                      // fitted per pass from the same sources; 0 = full kick
static int    g_xevery = 1;           // xevery=k: the gun fires every k-th RF period (gated injection), so
                                      // only passes k, 2k, ... apart cross the centre together. 1 = CW.
static int    g_xmode = 0;            // xmode=: field of the other passes' bunches. 0 = point charges (xnsrc
                                      // sampled sources, xkick_sum); 1 = one rigid 3D Gaussian per pass;
                                      // 2 = Poisson solve per pass in its rest frame. 1 and 2 use all records.

/* Frozen machine (msave= / mload=). Normally every magnet is closed on the beam that
 * arrives: its drift from the real transit, its radius from the drift, and its field
 * trim from the arriving mean energy. That is right for design, but in a tolerance
 * study it re-tunes the magnets around the error and hides it. msave=<file> writes each
 * magnet's closure-derived settings as it is built; mload=<file> uses them instead of
 * closing on the beam, and trims each field at the saved energy. The run's own switches
 * (edge offsets, maps, apertures, phase, current) still apply on top. "" = off. */
static double g_rfamp = 0.0;          // rfamp=: fractional RF amplitude error (0.001 = +0.1 %); scales the
                                      // cavity mode, and the hole lenses follow since they read its field
static double g_berr1 = 0.0, g_berr2 = 0.0, g_berr39 = 0.0;   // berr1= berr2= berr39=: field
                                      // errors after the trim (fractional; 0.001 = +0.1 %), M1 / M2 / M3-M9
static const char* g_msave = "";
static const char* g_mload = "";
/* mtrim=<file>: with mload=, re-set each listed magnet's trim to follow the beam. File lines
 * "k E_ref_keV": the mean energy arriving at magnet k in the reference run (the tuned machine).
 * Magnet k is then trimmed at KE_design + (<KE> arriving now - E_ref), so its field keeps the
 * tuned machine's ratio to the beam when an upstream change moves the energy (what an operator
 * does by re-setting the power supplies). Magnets not listed keep the frozen trim. "" = off. */
static const char* g_mtrim = "";
static int g_mexit = 0;   /* mexit=1: magnet transit ends at the cavity wall (magnet_transport.h); 0 = original */
static MagnetParams g_mfrz[10];
static int g_nfrz = 0;

/* Azimuth of pass k's crossing line, in the cavity. Every pass is tracked along +x;
 * pass k really crosses along the diameter whose exit hole sits at this azimuth.
 * Each pass's frame is the previous one turned by 180 deg + that magnet's rose step
 * (M1: g_step, M2..M9: g_step_hi): passes run along 0, 190, 28, 226, ... deg for
 * steps 10/18, with pass 2 entering at 10 deg. */
static double pass_azimuth_rad(int pass){
    double deg=0.0;
    for(int j=1;j<pass;j++) deg+=180.0+((j==1)?g_step:g_step_hi);
    deg=fmod(deg,360.0);
    return deg*PI/180.0;
}
static bool passrot_on(const CavityHandle& h){
    return (g_passrot<0) ? (h.p.version>=5u) : (g_passrot!=0);
}
/* Measured centre-to-centre in-cavity time (t2a+t1b) for THIS cavity at 50 keV
 * injection and ~900 keV/pass. Across 14 shots spanning drift 75..1010 mm and
 * edge 0..25 deg it varied only 7.538..7.584 ns, i.e. it is a property of the
 * cavity and the pass-1 energy, not of the magnet. Used to derive the drift; the
 * SYNCHRONICITY block prints the actual value each run as the check. */
static const double C2C_MEAS = 7.5397e-9;
// static const double CAVITY_V_GAP_IDEAL = 0.366200;
static double I_PEAK          = 0.96;              // A within the bunch (ipeak=). Sources for xsrc= must come
                                                   // from a run at the same current: their charge is computed from it
static const double T_60      = (PI/3.0)/RF_OMEGA; // 60-deg bunch length [s]

static double g_ni    = 2301.0;   // FINALISED = 1.00 x 2970*sqrt(0.600)
static double g_lsol  = 0.600;    // FINALISED solenoid length [m]
static double g_xcav  = 1.425;     // cavity CENTER = b_outer + lsol/2 + gap = 1.05+0.30+0.075
static int    g_ninj  = 30;        // macroparticles/step (46530 total; converged)
static int    g_solve = 16;
static int    g_ptest = 1;       // 1 = [P] failure aborts; 0 = report only (ptest=)
static int    g_sweeps = 40;     // sweeps=: SOR sweeps per space-charge refresh (the first solve keeps 250)
static double g_somega = 1.90;   // somega=: SOR over-relaxation factor (1.90 suits the 1 mm grid)
static int    g_sc    = 1;
static double g_emit  = 1.4142135624 * 10.0e-6;   // FINALISED eps_n = 10 mm.mrad
static int    g_profile = 0;    // 1 = dump rt_rms(x) + loss histogram
static double g_xgun  = X_GUN;   // gun plane (xgun=), must be < -lsol/2
static int    g_mumetal = 1;     // 1 = apply the mu-metal profile (mumetal=)
static double g_ggap  = 0.20;    // FINALISED gun->coil-end gap; xgun derived unless xgun= given
static int    g_xgun_explicit = 0;
static double g_r0    = 6.0e-3;  // gun spot radius [m] (r0=<mm>); 6 mm = gun cap

// derived at runtime
static double g_xentry, g_xexit, g_phi0, g_qmac, g_inje;
static int    g_Nx; static double g_x0;            // machine SC grid (runtime axial size)

//============================ solenoid (closed-form thick coil) =============
static const int    NTAB=4801; static const double TAB_X0=-0.60, TAB_HX=1.20/(NTAB-1);
//---------------------- MU-METAL PROFILE (verbatim fit) ----------------------
// From solenoid_field.h. Do not "improve" these coefficients; they are measured.
__host__ __device__ inline double f_in_mm(double z_mm){
    const double alpha0 = 0.5009, beta0 = 0.0043;
    return alpha0*(1.0 + cosh(beta0*z_mm));
}
__host__ __device__ inline double f_out_mm(double z_mm){
    const double a1=-3.035e-2, a2=8.820e-4, a3=-7.363e-6, a4=1.811e-8;
    return 1.0 + a1*fabs(z_mm) + a2*z_mm*z_mm
               + a3*fabs(z_mm*z_mm*z_mm) + a4*z_mm*z_mm*z_mm*z_mm;
}
// Fit reference geometry: coil half-length 125 mm, shield extends 70 mm beyond.
#define MM_HALF_FIT 125.0
#define MM_EXTENT    70.0
__host__ __device__ inline double mumetal_factor(double x,double lsol){
    double xmm = x*1e3, ax = fabs(xmm), half = 0.5*lsol*1e3;
    if(half < 1.0) return 1.0;
    if(ax <= half) return f_in_mm(xmm*(MM_HALF_FIT/half));   // remapped to fit
    double s = MM_HALF_FIT + (ax - half);                    // from the coil end
    double smax = MM_HALF_FIT + MM_EXTENT;                   // shield end = fit end
    if(s > smax) s = smax;                                   // CLAMP (quartic diverges)
    return f_out_mm(s);
}

__host__ __device__ inline double thick_sol_Bx0(double x,double lsol,double a,double b,double NIt){
    double J=NIt/(lsol*(b-a));
    double u1=x+0.5*lsol, u2=x-0.5*lsol;
    double P1=u1*log((b+sqrt(b*b+u1*u1))/(a+sqrt(a*a+u1*u1)));
    double P2=u2*log((b+sqrt(b*b+u2*u2))/(a+sqrt(a*a+u2*u2)));
    return 0.5*(4.0e-7*PI)*J*(P1-P2);
}
__global__ void build_Bx0(double* B,double lsol,int mumetal){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=NTAB) return;
    double x=TAB_X0+i*TAB_HX;
    double v=thick_sol_Bx0(x,lsol,a_sol,b_sol,1.0);
    if(mumetal) v*=mumetal_factor(x,lsol);
    B[i]=v;
}
__global__ void build_dBx0(const double* B,double* D){ int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=NTAB) return; int im=max(i-1,0),ip=min(i+1,NTAB-1); D[i]=(B[ip]-B[im])/((ip-im)*TAB_HX); }
__device__ inline void sol_B(const double* B,const double* D,double x,double y,double z,double NIt,
                             double* bx,double* by,double* bz){
    double f=(x-TAB_X0)/TAB_HX; int i=(int)f;
    if(i<0||i>=NTAB-1){ *bx=*by=*bz=0; return; }
    double w=f-i, b0=B[i]+w*(B[i+1]-B[i]), db=D[i]+w*(D[i+1]-D[i]);
    *bx=NIt*b0; *by=-0.5*y*NIt*db; *bz=-0.5*z*NIt*db;
}

//============================ machine aperture =============================
// runtime transverse grid = drift pipe = grounded SC wall (all move with rdrift)
__constant__ int    c_Ny, c_Nz;
__constant__ double c_R;
static int    g_Ny=INJ_Ny, g_Nz=INJ_Nz;
static double g_R=R;                 // drift-pipe / SC-boundary radius (rdrift=)
__device__ inline double aper_machine(double x,double xcav){
    double axc=fabs(x-xcav);
    if(c_ap.wall){                                       /* wall mode: the real geometry */
        if(axc<CAV_a_inner)             return R_BORE;   // inner-conductor bore (20 mm)
        if(axc<c_ap.bcav)               return R_GAP;    // open gap, up to the wall
        if(axc<=c_ap.bcav+c_ap.twall)   return R_BORE;   // the 20 mm hole through the wall
        return c_R;                                      // pipe beyond (injector side)
    }
    if(axc<CAV_a_inner) return R_BORE;                 // 20 mm inner-conductor bore
    // entry/exit HOLES in the outer conductor wall: finite 20 mm apertures over a
    // thin slab straddling |x-xcav| = b_outer (the beam pierces the wall here).
    if(fabs(axc-CAV_b_outer)<0.02) return R_BORE;      // 20 mm wall holes (+-20 mm slab)
    if(axc<CAV_b_outer) return R_GAP;                  // open gap inside cavity
    return c_R;                                          // 30 mm drift pipe outside
}

//============================ SC grid (runtime axial size) ==================
__device__ inline size_t MIDX(int i,int j,int k){ return (size_t)i*c_Ny*c_Nz+(size_t)j*c_Nz+k; }
__device__ inline bool m_in(double x,double y,double z,double x0,double Lx){
    return (y*y+z*z)<c_R*c_R && x>x0 && x<x0+Lx; }
__device__ inline bool m_yz(double y,double z){ return (y*y+z*z)<=c_R*c_R; }
__device__ inline double maf(double y,double z){ if((y+INJ_dy)*(y+INJ_dy)+z*z>c_R*c_R){double b=sqrt(c_R*c_R-z*z),d=b-y;return d>0?d/INJ_dy:0;} return 1; }
__device__ inline double mab(double y,double z){ if((y-INJ_dy)*(y-INJ_dy)+z*z>c_R*c_R){double b=-sqrt(c_R*c_R-z*z),d=y-b;return d>0?d/INJ_dy:0;} return 1; }
__device__ inline double mbf(double y,double z){ if(y*y+(z+INJ_dz)*(z+INJ_dz)>c_R*c_R){double b=sqrt(c_R*c_R-y*y),d=b-z;return d>0?d/INJ_dz:0;} return 1; }
__device__ inline double mbb(double y,double z){ if(y*y+(z-INJ_dz)*(z-INJ_dz)>c_R*c_R){double b=-sqrt(c_R*c_R-y*y),d=z-b;return d>0?d/INJ_dz:0;} return 1; }

struct P { double x,y,z,ux,uy,uz; int alive; };
struct CenRec { double t,y,z,ux,uy,uz; };   /* dump=: one particle at the cavity-centre plane */

/* xsrc=: integral over the test particle's path of the Lorentz force from xn source
 * charges, divided by its charge, in units of tau = c*t (result in volts; times e/c it is
 * the momentum kick). Each source: 8 floats r0x,r0y,r0z (position at tau = 0, m),
 * bx,by,bz (velocity / c), K = q (1-b^2)/(4 pi eps0) [V m], b^2. Test particle: position
 * r0t at tau = 0, velocity bt, path from tau = tlo to thi. The field of a uniformly moving
 * charge is K R / Q^1.5 with Q = R.G.R, G = (1-b^2) I + b b; along the straight paths
 * R = R0 + w tau and Q = a (tau+s)^2 + cp, whose integral has the closed form below. It
 * is written in terms of the perpendicular part Rp = R0 - s w so that nothing cancels in
 * single precision. Softening: 0.5 mm. */
#define XK_SOFT2 2.5e-7f
__host__ __device__ inline void xkick_sum(const float* xs,int xn,float r0x,float r0y,float r0z,
        float btx,float bty,float btz,float tlo,float thi,double* Fx,double* Fy,double* Fz){
    double ax=0.0,ay=0.0,az=0.0; float px=0.0f,py=0.0f,pz=0.0f;
    for(int i=0;i<xn;i++){
        const float* S=xs+8*(size_t)i;
        float Rx=r0x-S[0], Ry=r0y-S[1], Rz=r0z-S[2];
        float bsx=S[3], bsy=S[4], bsz=S[5], K=S[6], om=1.0f-S[7];
        float wx=btx-bsx, wy=bty-bsy, wz=btz-bsz;
        float bw=bsx*wx+bsy*wy+bsz*wz, bR=bsx*Rx+bsy*Ry+bsz*Rz;
        float a=om*(wx*wx+wy*wy+wz*wz)+bw*bw;
        if(a<1e-12f) continue;                       /* same velocity: never crosses */
        float sh=(om*(wx*Rx+wy*Ry+wz*Rz)+bw*bR)/a;
        float Px=Rx-sh*wx, Py=Ry-sh*wy, Pz=Rz-sh*wz;
        float bP=bsx*Px+bsy*Py+bsz*Pz;
        float cp=om*(Px*Px+Py*Py+Pz*Pz+XK_SOFT2)+bP*bP;
        float uh=thi+sh, ul=tlo+sh;
        float qh=sqrtf(a*uh*uh+cp), ql=sqrtf(a*ul*ul+cp);
        float c1=(uh/qh-ul/ql)/cp, c2=(1.0f/qh-1.0f/ql)/a;
        float Ex=K*(Px*c1-wx*c2), Ey=K*(Py*c1-wy*c2), Ez=K*(Pz*c1-wz*c2);
        float bb=btx*bsx+bty*bsy+btz*bsz, bE=btx*Ex+bty*Ey+btz*Ez;
        px+=(1.0f-bb)*Ex+bsx*bE; py+=(1.0f-bb)*Ey+bsy*bE; pz+=(1.0f-bb)*Ez+bsz*bE;
        if((i&255)==255){ ax+=px; ay+=py; az+=pz; px=py=pz=0.0f; }
    }
    *Fx=ax+px; *Fy=ay+py; *Fz=az+pz;
}
/* xlin=: the kernel's crossing kick for one particle, on the host (same steps as the
 * centre-plane block in push_all). Input: crossing time, position at the plane and u in
 * the pass frame; output: delta u in the pass frame. Used only to fit the lens. */
static void xkick_particle_host(const float* xs,int xn,double azim,double tshift,double xwin,
        double tc,double yc,double zc,double ux,double uy,double uz,double* dux,double* duy,double* duz){
    double ca=cos(azim), sa=sin(azim), gu=sqrt(1.0+(ux*ux+uy*uy+uz*uz)/(vel_c*vel_c))*vel_c;
    double blx=ux/gu, bly=uy/gu, blz=uz/gu;
    double bgx=blx*ca-bly*sa, bgy=blx*sa+bly*ca, bgz=blz;
    double tau=vel_c*(tc-tshift), bm=sqrt(bgx*bgx+bgy*bgy+bgz*bgz);
    double r0x=-yc*sa-bgx*tau, r0y=yc*ca-bgy*tau, r0z=zc-bgz*tau;
    double Fx=0.0,Fy=0.0,Fz=0.0;
    xkick_sum(xs,xn,(float)r0x,(float)r0y,(float)r0z,(float)bgx,(float)bgy,(float)bgz,
              (float)(tau-xwin/bm),(float)(tau+xwin/bm),&Fx,&Fy,&Fz);
    double k=e_chg/(vel_c*m_e);
    *dux=k*(Fx*ca+Fy*sa); *duy=k*(-Fx*sa+Fy*ca); *duz=k*Fz;
}

__global__ void mreset(double* rho,int Nx){ size_t id=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(id<(size_t)Nx*c_Ny*c_Nz) rho[id]=0.0; }

__global__ void mdeposit(const P* p,int n,double* rho,int Nx,double x0,double inje){
    int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=n||!p[t].alive) return;
    double xp=p[t].x,yp=p[t].y,zp=p[t].z, y0=-c_R,z0=-c_R;
    int i=(int)floor((xp-x0)/INJ_dx), j=(int)floor((yp-y0)/INJ_dy), k=(int)floor((zp-z0)/INJ_dz);
    if(i<0||i>=Nx-1||j<0||j>=c_Ny-1||k<0||k>=c_Nz-1) return;
    double wx=(xp-x0)/INJ_dx-i, wy=(yp-y0)/INJ_dy-j, wz=(zp-z0)/INJ_dz-k, mx=1-wx,my=1-wy,mz=1-wz;
    const int di[8]={0,1,0,0,1,1,0,1},dj[8]={0,0,1,0,1,0,1,1},dk[8]={0,0,0,1,0,1,1,1};
    double w[8]={mx*my*mz,wx*my*mz,mx*wy*mz,mx*my*wz,wx*wy*mz,wx*my*wz,mx*wy*wz,wx*wy*wz};
    double sv=0; bool val[8];
    for(int m=0;m<8;m++){ double yg=y0+(j+dj[m])*INJ_dy, zg=z0+(k+dk[m])*INJ_dz; val[m]=m_yz(yg,zg); if(val[m]) sv+=w[m]; }
    if(sv<=0) return; double inv=inje/sv;
    for(int m=0;m<8;m++) if(val[m]) atomicAdd(&rho[MIDX(i+di[m],j+dj[m],k+dk[m])], w[m]*inv);
}
__global__ void msor(double* phi,const double* rho,int Nx,double x0,double Lx,double omg,int color){
    int i=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y*blockDim.y+threadIdx.y, k=blockIdx.z*blockDim.z+threadIdx.z;
    if(i<1||i>=Nx-1||j<1||j>=c_Ny-1||k<1||k>=c_Nz-1) return;
    if(((i+j+k)&1)!=color) return;
    double x=x0+i*INJ_dx, y=-c_R+j*INJ_dy, z=-c_R+k*INJ_dz;
    if(!m_in(x,y,z,x0,Lx)) return;
    double a=maf(y,z),pp=mab(y,z),b=mbf(y,z),q=mbb(y,z);
    double ix2=1.0/(INJ_dx*INJ_dx), iy2=1.0/(INJ_dy*INJ_dy), iz2=1.0/(INJ_dz*INJ_dz);
    double cN=2*iy2/(a*(a+pp)),cS=2*iy2/(pp*(pp+a)),cU=2*iz2/(b*(b+q)),cD=2*iz2/(q*(q+b));
    double diag=-2*ix2-2*iy2/(a*pp)-2*iz2/(b*q);
    double uE=m_in(x+INJ_dx,y,z,x0,Lx)?phi[MIDX(i+1,j,k)]:0.0, uW=m_in(x-INJ_dx,y,z,x0,Lx)?phi[MIDX(i-1,j,k)]:0.0;
    double uN=m_in(x,y+INJ_dy,z,x0,Lx)?phi[MIDX(i,j+1,k)]:0.0, uS=m_in(x,y-INJ_dy,z,x0,Lx)?phi[MIDX(i,j-1,k)]:0.0;
    double uU=m_in(x,y,z+INJ_dz,x0,Lx)?phi[MIDX(i,j,k+1)]:0.0, uD=m_in(x,y,z-INJ_dz,x0,Lx)?phi[MIDX(i,j,k-1)]:0.0;
    double off=ix2*uE+ix2*uW+cN*uN+cS*uS+cU*uU+cD*uD;
    size_t id=MIDX(i,j,k); phi[id]+=omg*((rho[id]-off)/diag-phi[id]);
}
__global__ void mefield(const double* phi,double* Ex,double* Ey,double* Ez,int Nx,double x0,double Lx){
    size_t gid=(size_t)blockIdx.x*blockDim.x+threadIdx.x; if(gid>=(size_t)Nx*c_Ny*c_Nz) return;
    int i=gid/(c_Ny*c_Nz), j=(gid/c_Nz)%c_Ny, k=gid%c_Nz;
    double x=x0+i*INJ_dx, y=-c_R+j*INJ_dy, z=-c_R+k*INJ_dz;
    if(!m_in(x,y,z,x0,Lx)){ Ex[gid]=Ey[gid]=Ez[gid]=0; return; }
    int ip=min(i+1,Nx-1),im=max(i-1,0),jp=min(j+1,c_Ny-1),jm=max(j-1,0),kp=min(k+1,c_Nz-1),km=max(k-1,0);
    Ex[gid]=-(phi[MIDX(ip,j,k)]-phi[MIDX(im,j,k)])*(0.5/INJ_dx);
    Ey[gid]=-(phi[MIDX(i,jp,k)]-phi[MIDX(i,jm,k)])*(0.5/INJ_dy);
    Ez[gid]=-(phi[MIDX(i,j,kp)]-phi[MIDX(i,j,km)])*(0.5/INJ_dz);
}
__device__ inline double mtri(const double* F,double x,double y,double z,int Nx,double x0){
    double y0=-c_R,z0=-c_R;
    int i=(int)floor((x-x0)/INJ_dx), j=(int)floor((y-y0)/INJ_dy), k=(int)floor((z-z0)/INJ_dz);
    if(i<0||i>=Nx-1||j<0||j>=c_Ny-1||k<0||k>=c_Nz-1) return 0.0;
    double wx=(x-x0)/INJ_dx-i, wy=(y-y0)/INJ_dy-j, wz=(z-z0)/INJ_dz-k;
    double c000=F[MIDX(i,j,k)],c100=F[MIDX(i+1,j,k)],c010=F[MIDX(i,j+1,k)],c110=F[MIDX(i+1,j+1,k)];
    double c001=F[MIDX(i,j,k+1)],c101=F[MIDX(i+1,j,k+1)],c011=F[MIDX(i,j+1,k+1)],c111=F[MIDX(i+1,j+1,k+1)];
    double c00=c000*(1-wx)+c100*wx,c01=c001*(1-wx)+c101*wx,c10=c010*(1-wx)+c110*wx,c11=c011*(1-wx)+c111*wx;
    double c0=c00*(1-wy)+c10*wy,c1=c01*(1-wy)+c11*wy; return c0*(1-wz)+c1*wz;
}

//============================ gun (60-deg bunch) ============================
__global__ void gun_emit(P* p,int base,int n_new,double sigv,double xgun,double r0,unsigned long long seed){
    int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=n_new) return;
    curandStatePhilox4_32_10_t st; curand_init(seed,base+t,0,&st);
    double V0=rel_beta0*vel_c;
    double u1=curand_uniform_double(&st),u2=curand_uniform_double(&st);
    double r=r0*sqrt(u1),th=2*PI*u2;
    double vx=V0, vy=curand_normal_double(&st)*sigv, vz=curand_normal_double(&st)*sigv;
    double v2=vx*vx+vy*vy+vz*vz, g=1.0/sqrt(1.0-v2/(vel_c*vel_c));
    P q; q.x=xgun; q.y=r*cos(th); q.z=r*sin(th); q.ux=g*vx; q.uy=g*vy; q.uz=g*vz; q.alive=1;
    p[base+t]=q;
}

//============================ diagnostics ==================================
// Envelope: accumulate (y^2+z^2) and count per x-bin over the whole run, so the
// bunch paints out rt_rms(x) as it flies. Loss histogram is filled in push_all.
__global__ void env_kernel(const P* p,int n,double* s2,int* cnt,int nbin,double xlo,double xhi){
    int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=n||!p[t].alive) return;
    int b=(int)((p[t].x-xlo)/(xhi-xlo)*nbin); if(b<0||b>=nbin) return;
    atomicAdd(&s2[b], p[t].y*p[t].y+p[t].z*p[t].z); atomicAdd(&cnt[b],1);
}

//============================ push (everything) =============================
// counters: 0 exit, 1 reflected, 2 lost pre-cavity pipe, 3 lost bore, 4 lost other
/* xmode=1,2 (device part) -------------------------------------------------------------------
 * The other passes' bunches as one smooth field each, built in xfield_load() from ALL their
 * centre records. Each bunch moves rigidly with its mean velocity bs. In its rest frame (axes
 * n1 along bs, e2 horizontal, e3 towards the cavity axis; lengths along n1 times gamma) the
 * field is electrostatic: xmode=1 is the exact field of a 3D Gaussian with the bunch's centroid
 * and covariance; xmode=2 is -grad phi' of a Poisson solve of the deposited records (a fine grid
 * around the bunch, a coarse grid over every test path, the field of the total charge beyond).
 * Lab field: E_par = E'_par, E_perp = gamma E'_perp, B = bs x E / c. Path, window and force are
 * those of xkick_sum -- the integral over tau of (1 - bt.bs) E + bs (bt.E) -- here by composite
 * Gauss-Legendre in tau. */
#define XF_NT   192          /* nodes on the path: 32 panels x 6-point Gauss-Legendre */
#define XF_NLAM 96           /* xmode=1: nodes of the lambda integral, trapezoid in ln(lambda) */
struct XFDev {
    double rb[3], bs[3];                  /* centroid at tau = 0 [m] (cavity frame), mean velocity / c */
    double n1[3], e2[3], e3[3], gam;      /* rest-frame axes and gamma of bs */
    double qK;                            /* q/(4 pi eps0) of the whole bunch [V m] */
    float  R[9], s2[3];                   /* xmode=1: principal axes (rows, in n1,e2,e3) and 2 sigma^2 [m^2] */
    int    nf[3], nc[3];                  /* xmode=2: nodes of the fine and the coarse grid */
    double hf[3], hc[3], af[3], ac[3];    /* node spacing and half-width [m, rest frame], grids centred on rb */
    const float* Ef; const float* Ec;     /* E' [V/m] at the nodes, 3 floats per node, last index fastest */
};
__constant__ double c_xf_u[XF_NT], c_xf_w[XF_NT];      /* Gauss-Legendre nodes and weights on [0,1] */

/* xmode=1: E' / qK of the Gaussian at rest-frame position X. Exact integral form in
 * principal-axis coordinates Y = R X:
 * E_i = 1/sqrt(pi) int_0^inf 2 Y_i/(l+2s_i^2) exp(-sum Y_j^2/(l+2s_j^2)) / sqrt(prod(l+2s_j^2)) dl. */
__device__ inline void xf_gauss(const XFDev& s,float X0,float X1,float X2,float* E){
    const float* R=s.R;
    float Y0=R[0]*X0+R[1]*X1+R[2]*X2, Y1=R[3]*X0+R[4]*X1+R[5]*X2, Y2=R[6]*X0+R[7]*X1+R[8]*X2;
    float smin=fminf(s.s2[0],fminf(s.s2[1],s.s2[2])), smax=fmaxf(s.s2[0],fmaxf(s.s2[1],s.s2[2]));
    float lo=logf(smin*1e-4f), hi=logf(4.0f*(Y0*Y0+Y1*Y1+Y2*Y2+smax)*1e4f), h=(hi-lo)/(float)(XF_NLAM-1);
    float a0=0.0f, a1=0.0f, a2=0.0f;
    for(int k=0;k<XF_NLAM;k++){
        float lam=expf(lo+k*h), d0=lam+s.s2[0], d1=lam+s.s2[1], d2=lam+s.s2[2];
        float ex=expf(-(Y0*Y0/d0+Y1*Y1/d1+Y2*Y2/d2))*lam/sqrtf(d0*d1*d2);
        if(k==0||k==XF_NLAM-1) ex*=0.5f;
        a0+=ex/d0; a1+=ex/d1; a2+=ex/d2;
    }
    float f=2.0f*h/sqrtf((float)PI);
    a0*=f*Y0; a1*=f*Y1; a2*=f*Y2;
    E[0]=R[0]*a0+R[3]*a1+R[6]*a2; E[1]=R[1]*a0+R[4]*a1+R[7]*a2; E[2]=R[2]*a0+R[5]*a1+R[8]*a2;
}
/* xmode=2: trilinear E' from a grid centred on the bunch; false if X is not inside it. */
__device__ inline bool xf_tri(const float* G,const int* n,const double* h,const double* a,
                              double X0,double X1,double X2,float* E){
    if(fabs(X0)>=a[0]-1.01*h[0] || fabs(X1)>=a[1]-1.01*h[1] || fabs(X2)>=a[2]-1.01*h[2]) return false;
    double u0=(X0+a[0])/h[0], u1=(X1+a[1])/h[1], u2=(X2+a[2])/h[2];
    int i0=min(max((int)floor(u0),0),n[0]-2), i1=min(max((int)floor(u1),0),n[1]-2), i2=min(max((int)floor(u2),0),n[2]-2);
    float f0=(float)(u0-i0), f1=(float)(u1-i1), f2=(float)(u2-i2);
    E[0]=0.0f; E[1]=0.0f; E[2]=0.0f;
    for(int c=0;c<8;c++){
        int d0=(c>>2)&1, d1=(c>>1)&1, d2=c&1;
        float w=(d0?f0:1.0f-f0)*(d1?f1:1.0f-f1)*(d2?f2:1.0f-f2);
        const float* g=G+3*(((size_t)(i0+d0)*n[1]+(i1+d1))*n[2]+(i2+d2));
        E[0]+=w*g[0]; E[1]+=w*g[1]; E[2]+=w*g[2];
    }
    return true;
}
__device__ inline void xf_field(const XFDev& s,int xmode,double X0,double X1,double X2,double* E){
    float e[3];
    if(xmode==1){ xf_gauss(s,(float)X0,(float)X1,(float)X2,e); E[0]=s.qK*e[0]; E[1]=s.qK*e[1]; E[2]=s.qK*e[2]; return; }
    if(xf_tri(s.Ef,s.nf,s.hf,s.af,X0,X1,X2,e) || xf_tri(s.Ec,s.nc,s.hc,s.ac,X0,X1,X2,e)){
        E[0]=e[0]; E[1]=e[1]; E[2]=e[2]; return; }
    double r2=X0*X0+X1*X1+X2*X2, f=s.qK/(r2*sqrt(r2));                 /* beyond the coarse grid */
    E[0]=f*X0; E[1]=f*X1; E[2]=f*X2;
}
/* Kick on one particle at its centre crossing (time tc, position yc, zc and u in the pass
 * frame), from the xfn bunches in xf: delta u in the pass frame, as in the xmode=0 block. */
__device__ __noinline__ void xfield_kick(const XFDev* xf,int xfn,int xmode,double xazim,double xtshift,double xwin,
        double tc,double yc,double zc,double ux,double uy,double uz,double* dux,double* duy,double* duz){
    double ca=cos(xazim), sa=sin(xazim), gu=boris_gamma(ux,uy,uz)*vel_c;
    double blx=ux/gu, bly=uy/gu, blz=uz/gu;
    double b0=blx*ca-bly*sa, b1=blx*sa+bly*ca, b2=blz;                 /* beta, cavity frame */
    double tau=vel_c*(tc-xtshift), bm=sqrt(b0*b0+b1*b1+b2*b2);
    double r0=-yc*sa-b0*tau, r1=yc*ca-b1*tau, r2=zc-b2*tau;            /* position at tau = 0 */
    double tlo=tau-xwin/bm, L=2.0*xwin/bm;
    double F0=0.0, F1=0.0, F2=0.0;
    for(int j=0;j<xfn;j++){
        const XFDev& s=xf[j];
        double bb=b0*s.bs[0]+b1*s.bs[1]+b2*s.bs[2];
        double p0=r0-s.rb[0], p1=r1-s.rb[1], p2=r2-s.rb[2], w0=b0-s.bs[0], w1=b1-s.bs[1], w2=b2-s.bs[2];
        for(int k=0;k<XF_NT;k++){
            double tk=tlo+L*c_xf_u[k];
            double d0=p0+w0*tk, d1=p1+w1*tk, d2=p2+w2*tk;               /* test particle minus centroid */
            double X0=s.gam*(d0*s.n1[0]+d1*s.n1[1]+d2*s.n1[2]);
            double X1=d0*s.e2[0]+d1*s.e2[1]+d2*s.e2[2], X2=d0*s.e3[0]+d1*s.e3[1]+d2*s.e3[2];
            double Er[3]; xf_field(s,xmode,X0,X1,X2,Er);
            double E0=Er[0]*s.n1[0]+s.gam*(Er[1]*s.e2[0]+Er[2]*s.e3[0]);
            double E1=Er[0]*s.n1[1]+s.gam*(Er[1]*s.e2[1]+Er[2]*s.e3[1]);
            double E2=Er[0]*s.n1[2]+s.gam*(Er[1]*s.e2[2]+Er[2]*s.e3[2]);
            double bE=b0*E0+b1*E1+b2*E2, wk=L*c_xf_w[k];
            F0+=wk*((1.0-bb)*E0+s.bs[0]*bE); F1+=wk*((1.0-bb)*E1+s.bs[1]*bE); F2+=wk*((1.0-bb)*E2+s.bs[2]*bE);
        }
    }
    double kq=e_chg/(vel_c*m_e);                                       /* volts -> delta u [m/s] */
    *dux=kq*(F0*ca+F1*sa); *duy=kq*(-F0*sa+F1*ca); *duz=kq*F2;         /* back to the pass frame */
}
/* xmode=1,2 (device part end) */

__global__ void push_all(P* p,int n,CavityHandle h,double t_glob,double xcav,
                         const double* SB,const double* SD,double NIt,
                         const double* Ex,const double* Ey,const double* Ez,
                         int sc_on,int Nx,double x0,
                         int* ctr,double* sumE,double* sumE2,
                         double* bore_r2,int* bore_n,
                         int* lossbin,int nbin,double xlo,double xhi,double xgun,
                         ExitRecord* exrec,int* exn,int excap,int* ex_slot,double xexit_pl,
                         double* sum_tmid,int* n_tmid,CenRec* cen,int* cen_n,int cencap,
                         const float* xs,int xn,double xazim,double xtshift,double xwin,
                         double* xk_s2,int* xk_n,
                         int xlin,double l0,double l1,double l2,double l3,double l4,double l5,
                         const XFDev* xf,int xfn,int xmode){
    int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=n||!p[t].alive) return;
    P q=p[t]; double x_old=q.x, y_old=q.y, z_old=q.z;
    double ex,ey,ez,bx,by,bz, sbx,sby,sbz;
    cavity_EB_at(h, q.x-xcav, q.y, q.z, t_glob, &ex,&ey,&ez,&bx,&by,&bz);
    aperture_dE(c_ap, h, q.x-xcav, q.y, q.z, t_glob, &ex,&ey,&ez);   /* hole lenses (aplens=1) */
    sol_B(SB,SD,q.x,q.y,q.z,NIt,&sbx,&sby,&sbz);
    bx+=sbx; by+=sby; bz+=sbz;
    if(sc_on){
        double sx=mtri(Ex,q.x,q.y,q.z,Nx,x0), sy=mtri(Ey,q.x,q.y,q.z,Nx,x0), sz=mtri(Ez,q.x,q.y,q.z,Nx,x0);
        double g=boris_gamma(q.ux,q.uy,q.uz), ig2=1.0/(g*g);
        /* The grid holds the field of the bunch at REST in the lab. For a bunch much
         * longer than it is wide (here ~0.2-0.5 m against ~10 mm), the field of the
         * MOVING bunch on a co-moving particle is that times 1/gamma^2 in every
         * component: transverse because the magnetic force cancels all but 1/gamma^2 of
         * the electric, longitudinal because the bunch is gamma times longer in its own
         * frame, so the line-density gradient that drives E_s is 1/gamma^2 as steep.
         * x is along the beam in the cavity. */
        ex+=sx*ig2; ey+=sy*ig2; ez+=sz*ig2;
    }
    boris_step_EB(&q.x,&q.y,&q.z,&q.ux,&q.uy,&q.uz, ex,ey,ez, bx,by,bz, dt, true);
    // bore-center crossing recorder (beam size where it matters)
    if(x_old<xcav && q.x>=xcav){ atomicAdd(bore_r2,q.y*q.y+q.z*q.z); atomicAdd(bore_n,1);
        // SEAM: time of the cavity-CENTRE crossing, back-projected onto the plane.
        // Pass 1 -> gives t2a (centre->exit); pass 2 -> gives t1b (entry->centre).
        if(sum_tmid){ double den=q.x-x_old, f=(den!=0.0)?(xcav-x_old)/den:0.0;
                      atomicAdd(sum_tmid,t_glob+f*dt); atomicAdd(n_tmid,1); }
        if(cen){ double dc=q.x-x_old, fc=(dc!=0.0)?(xcav-x_old)/dc:0.0;   /* dump=: record at the centre plane */
                 int ic=atomicAdd(cen_n,1);
                 if(ic<cencap){ CenRec c; c.t=t_glob+fc*dt; c.y=y_old+fc*(q.y-y_old); c.z=z_old+fc*(q.z-z_old);
                                c.ux=q.ux; c.uy=q.uy; c.uz=q.uz; cen[ic]=c; } }
        if(xfn>0){        /* xmode=1,2: the same kick, from one smooth field per other pass (xfield_kick) */
            double dk=q.x-x_old, fk=(dk!=0.0)?(xcav-x_old)/dk:0.0;
            double yc=y_old+fk*(q.y-y_old), zc=z_old+fk*(q.z-z_old);
            double dux,duy,duz;
            xfield_kick(xf,xfn,xmode,xazim,xtshift,xwin,t_glob+fk*dt,yc,zc,q.ux,q.uy,q.uz,&dux,&duy,&duz);
            q.ux+=dux; q.uy+=duy; q.uz+=duz;
            if(xk_s2){ double um=sqrt(q.ux*q.ux+q.uy*q.uy+q.uz*q.uz);
                       atomicAdd(xk_s2,(duz/um)*(duz/um)); atomicAdd(xk_s2+1,(duy/um)*(duy/um)); atomicAdd(xk_n,1); }
        }
        if(xs && xn>0){   /* xsrc=: kick from the other passes' bunches, at the centre plane */
            double dk=q.x-x_old, fk=(dk!=0.0)?(xcav-x_old)/dk:0.0;
            double yc=y_old+fk*(q.y-y_old), zc=z_old+fk*(q.z-z_old);
            double dux,duy,duz;
            if(xlin){        /* xlin=: lens part only, dy' = l0 + l1 (y-l2), dz' = l3 + l4 (z-l5) */
                double um0=sqrt(q.ux*q.ux+q.uy*q.uy+q.uz*q.uz);
                dux=0.0; duy=um0*(l0+l1*(yc-l2)); duz=um0*(l3+l4*(zc-l5));
            } else {
            double ca=cos(xazim), sa=sin(xazim), gu=boris_gamma(q.ux,q.uy,q.uz)*vel_c;
            double blx=q.ux/gu, bly=q.uy/gu, blz=q.uz/gu;                     /* beta, pass frame */
            double bgx=blx*ca-bly*sa, bgy=blx*sa+bly*ca, bgz=blz;              /* beta, cavity frame */
            double tau=vel_c*(t_glob+fk*dt-xtshift);                           /* c t, common crossing event */
            double bm=sqrt(bgx*bgx+bgy*bgy+bgz*bgz);
            double r0x=-yc*sa-bgx*tau, r0y=yc*ca-bgy*tau, r0z=zc-bgz*tau;    /* position at tau = 0 */
            double Fx=0.0,Fy=0.0,Fz=0.0;
            xkick_sum(xs,xn,(float)r0x,(float)r0y,(float)r0z,(float)bgx,(float)bgy,(float)bgz,
                      (float)(tau-xwin/bm),(float)(tau+xwin/bm),&Fx,&Fy,&Fz);
            double k=e_chg/(vel_c*m_e);                                        /* volts -> delta u [m/s] */
            dux=k*(Fx*ca+Fy*sa); duy=k*(-Fx*sa+Fy*ca); duz=k*Fz;              /* back to the pass frame */
            }
            q.ux+=dux; q.uy+=duy; q.uz+=duz;
            if(xk_s2){ double um=sqrt(q.ux*q.ux+q.uy*q.uy+q.uz*q.uz);
                       atomicAdd(xk_s2,(duz/um)*(duz/um)); atomicAdd(xk_s2+1,(duy/um)*(duy/um)); atomicAdd(xk_n,1); }
        } }
    // SEAM: exit-plane crossing (x = xcav + b_outer), linearly back-projected onto
    // the plane. The record is written HERE but only becomes VALID if the particle
    // later reaches the exit branch. slice_index is the validity flag: 0 provisional,
    // 1 confirmed. ex_slot[t] remembers which record belongs to this particle.
    //
    // WHY NOT a same-step alive test: the exit branch fires at b_outer+0.01, ~36
    // steps past the plane, and aper_machine applies the 20 mm hole across a +-20 mm
    // slab CENTRED on b_outer -- so the plane sits inside the kill zone. A particle
    // crosses with rt<20 mm, drifts out, and is killed dozens of steps later. Gating
    // on q.alive in this step catches essentially none of them (it caught 1 of 2406).
    /* wall mode: the pipe-side part of the exit-hole lens, as a kick at the handoff */
    if(c_ap.wall && x_old<xexit_pl && q.x>=xexit_pl)
        aperture_lump(c_ap,h,+1,t_glob,q.y,q.z,&q.ux,&q.uy,&q.uz);
    if(exrec && x_old<xexit_pl && q.x>=xexit_pl){
        double den=q.x-x_old, f=(den!=0.0)?(xexit_pl-x_old)/den:0.0;
        int idx=atomicAdd(exn,1);
        if(idx<excap){
            double g=boris_gamma(q.ux,q.uy,q.uz);
            double vx=q.ux/g, vy=q.uy/g, vz=q.uz/g;
            exrec[idx].KE_keV=(g-1.0)*m_e*vel_c*vel_c/e_chg/1e3;
            exrec[idx].y = y_old+f*(q.y-y_old);
            exrec[idx].z = z_old+f*(q.z-z_old);
            exrec[idx].yp = (vx!=0.0)? vy/vx : 0.0;
            exrec[idx].zp = (vx!=0.0)? vz/vx : 0.0;
            exrec[idx].t_cross = t_glob + f*dt;
            exrec[idx].slice_index = 0;          // provisional
            if(ex_slot) ex_slot[t]=idx;
        }
    }
    // outcomes
    /* wall mode: the hole sits entirely before the handoff, so exit AT the plane */
    if(q.x>=(c_ap.wall? xexit_pl : xcav+CAV_b_outer+0.01)){
        q.alive=0; atomicAdd(&ctr[0],1);
        double g=boris_gamma(q.ux,q.uy,q.uz), ke=(g-1.0)*m_e*vel_c*vel_c/e_chg/1e3;
        atomicAdd(sumE,ke); atomicAdd(sumE2,ke*ke);
        // SEAM: this particle really left the cavity -- confirm its crossing record.
        // Anything still provisional at the end of the run crossed the plane and was
        // then killed on the exit hole, and must NOT be staged for the next pass.
        if(exrec && ex_slot && ex_slot[t]>=0) exrec[ex_slot[t]].slice_index = 1;
    } else if(q.x<=xgun-0.05){ q.alive=0; atomicAdd(&ctr[1],1); }
    else {
        double ra=aper_machine(q.x,xcav);
        if((q.y*q.y+q.z*q.z)>ra*ra){
            q.alive=0;
            double axc=fabs(q.x-xcav);
            // NOTE: wall-hole test FIRST -- the entry hole straddles x=xcav-b_outer,
            // so a pipe-first test mislabels entry-hole losses as drift-pipe losses.
            bool in_hole = c_ap.wall ? (axc>=c_ap.bcav-1e-9 && axc<=c_ap.bcav+c_ap.twall+1e-9)
                                     : (fabs(axc-CAV_b_outer)<0.02);
            if(in_hole){
                if(q.x<xcav) atomicAdd(&ctr[4],1);          // ENTRY wall hole (20 mm)
                else         atomicAdd(&ctr[5],1);          // EXIT  wall hole (20 mm)
            }
            else if(axc<CAV_a_inner)       atomicAdd(&ctr[3],1);   // the 20 mm bore
            else if(q.x<xcav-(c_ap.wall? c_ap.bcav+c_ap.twall : CAV_b_outer)) atomicAdd(&ctr[2],1); // drift pipe
            else                           atomicAdd(&ctr[6],1);   // gaps / beyond exit
            if(lossbin){ int b=(int)((q.x-xlo)/(xhi-xlo)*nbin);
                         if(b>=0&&b<nbin) atomicAdd(&lossbin[b],1); }
        }
    }
    p[t]=q;
}

#define CK(c) do{ cudaError_t e=(c); if(e!=cudaSuccess){printf("CUDA err %s @%d\n",cudaGetErrorString(e),__LINE__);exit(1);} }while(0)
// kernel-launch check: a silent kernel failure previously produced an all-zero
// "result" that looked like physics. Now it aborts loudly.
#define CKK() do{ cudaError_t e=cudaGetLastError(); if(e!=cudaSuccess){ \
    printf("\nKERNEL err %s @%d\n",cudaGetErrorString(e),__LINE__); exit(1);} }while(0)

/* dump=: one file per pass and kind. Header: int n, int ncol, double crossing azimuth [rad],
 * double RF period [s]; then n rows of ncol doubles. */
static void dump_write(const char* kind,int pass,const double* rows,int n,int ncol,double azim){
    char fn[512]; snprintf(fn,sizeof(fn),"%s_p%02d_%s.bin",g_dump,pass,kind);
    FILE* f=fopen(fn,"wb"); if(!f) return;
    int hdr[2]={n,ncol}; double hd[2]={azim,RF_PERIOD};
    fwrite(hdr,sizeof(int),2,f); fwrite(hd,sizeof(double),2,f);
    if(n>0) fwrite(rows,sizeof(double),(size_t)n*ncol,f);
    fclose(f);
    printf("  [dump] %s  %d records\n",fn,n);
}

/* xsrc=: the other passes' bunches. g_xs[j] holds pass j's sampled sources, 8 floats
 * each (see xkick_sum), in the cavity frame, positions at the common reference time. */
static std::vector<float> g_xs[11];
static std::vector<double> g_xtest[11];   /* xlin=: sampled rows (t,y,z,ux,uy,uz) of each pass */
static double g_xaz[11];
static double g_xs_tref = 0.0;         /* subtracted from every crossing time, so tau stays small */
static void xsrc_load(){
    if(!g_xsrc[0]) return;
    if(g_xninj<=0){ printf("FATAL: xsrc= needs xninj= (the ninj of the run that wrote %s_pNN_centre.bin)\n",g_xsrc); exit(1); }
    std::vector<double> raw[11]; int nrow[11]={0}; double az[11]={0}; int nfiles=0; double tsum=0.0; long tcnt=0;
    for(int j=1;j<=10;j++){
        char fn[512]; snprintf(fn,sizeof(fn),"%s_p%02d_centre.bin",g_xsrc,j);
        FILE* f=fopen(fn,"rb"); if(!f) continue;
        int hdr[2]; double hd[2];
        if(fread(hdr,sizeof(int),2,f)!=2 || fread(hd,sizeof(double),2,f)!=2 || hdr[1]!=6 || hdr[0]<0){
            fclose(f); printf("FATAL: %s is not a centre dump\n",fn); exit(1); }
        nrow[j]=hdr[0]; az[j]=hd[0]; raw[j].resize((size_t)hdr[0]*6);
        if(hdr[0]>0 && fread(raw[j].data(),sizeof(double),(size_t)hdr[0]*6,f)!=(size_t)hdr[0]*6){
            fclose(f); printf("FATAL: %s is truncated\n",fn); exit(1); }
        fclose(f); nfiles++;
        for(int i=0;i<hdr[0];i++){ tsum+=raw[j][(size_t)i*6]-(j-1)*RF_PERIOD; tcnt++; }
    }
    if(nfiles==0){ printf("FATAL: xsrc=%s: no %s_pNN_centre.bin files found\n",g_xsrc,g_xsrc); exit(1); }
    g_xs_tref = tcnt? tsum/tcnt : 0.0;
    const int Wst=(int)(T_60/dt);
    const double qmac=I_PEAK*T_60/((double)g_xninj*Wst), K4=1.0/(4.0*PI*permt);
    printf("[xsrc] %s: %d centre dumps | source macroparticle charge %.3f fC (xninj=%d) | up to %d sources per pass | path +-%.0f mm | xmode %d\n",
           g_xsrc,nfiles,qmac*1e15,g_xninj,g_xnsrc,g_xwin*1e3,g_xmode);
    if(g_xevery>1) printf("[xsrc] gun fires every %d RF periods: only passes %d apart cross the centre together\n",g_xevery,g_xevery);
    unsigned long long st=1ULL;
    for(int j=1;j<=10;j++){
        int n=nrow[j]; if(n<=0) continue;
        int m=(n<g_xnsrc)? n : g_xnsrc;
        std::vector<int> idx(n); for(int i=0;i<n;i++) idx[i]=i;
        for(int i=0;i<m;i++){ st=st*6364136223846793005ULL+1442695040888963407ULL;     /* partial shuffle */
            int r=i+(int)((st>>33)%(unsigned long long)(n-i)); int tmp=idx[i]; idx[i]=idx[r]; idx[r]=tmp; }
        double qs=qmac*(double)n/(double)m, ca=cos(az[j]), sa=sin(az[j]);
        if(g_xlin){ int stp=n/3000+1; g_xtest[j].clear(); g_xaz[j]=az[j];
            for(int i=0;i<n;i+=stp) g_xtest[j].insert(g_xtest[j].end(),&raw[j][(size_t)i*6],&raw[j][(size_t)i*6]+6); }
        g_xs[j].resize((size_t)m*8);
        for(int i=0;i<m;i++){
            const double* r=&raw[j][(size_t)idx[i]*6];
            double y=r[1], z=r[2], ux=r[3]*ca-r[4]*sa, uy=r[3]*sa+r[4]*ca, uz=r[5];
            double g=sqrt(1.0+(ux*ux+uy*uy+uz*uz)/(vel_c*vel_c));
            double bx=ux/(g*vel_c), by=uy/(g*vel_c), bz=uz/(g*vel_c), b2=bx*bx+by*by+bz*bz;
            double tau=vel_c*(r[0]-(j-1)*RF_PERIOD-g_xs_tref);
            float* S=&g_xs[j][(size_t)i*8];
            S[0]=(float)(-y*sa-bx*tau); S[1]=(float)(y*ca-by*tau); S[2]=(float)(z-bz*tau);
            S[3]=(float)bx; S[4]=(float)by; S[5]=(float)bz; S[6]=(float)(qs*(1.0-b2)*K4); S[7]=(float)b2;
        }
        printf("  [xsrc] pass %d: %d centre records, %d used as sources\n",j,n,g_xmode? n : m);
    }
}
struct XKick { float* d=NULL; int n=0; double tshift=0.0; double* s2=NULL; int* cnt=NULL; int lin=0; double c[6]={0,0,0,0,0,0};
               XFDev* xf=NULL; int xfn=0; int xrec=0; };     /* xf, xfn, xrec: xmode=1,2 */
static void xfield_begin(XKick& x,int pass);
static XKick xkick_begin(int pass){                 /* upload every pass's sources except this one */
    XKick x; if(!g_xsrc[0]) return x;
    if(g_xmode){ xfield_begin(x,pass); return x; }  /* xmode=1,2: the other passes' smooth fields instead */
    std::vector<float> buf;
    for(int j=1;j<=10;j++) if(j!=pass && (j-pass)%g_xevery==0) buf.insert(buf.end(),g_xs[j].begin(),g_xs[j].end());
    x.n=(int)(buf.size()/8); x.tshift=(pass-1)*RF_PERIOD+g_xs_tref;
    if(x.n==0) return x;
    CK(cudaMalloc(&x.d,buf.size()*sizeof(float)));
    CK(cudaMemcpy(x.d,buf.data(),buf.size()*sizeof(float),cudaMemcpyHostToDevice));
    CK(cudaMalloc(&x.s2,2*sizeof(double))); CK(cudaMemset(x.s2,0,2*sizeof(double)));
    CK(cudaMalloc(&x.cnt,sizeof(int)));     CK(cudaMemset(x.cnt,0,sizeof(int)));
    if(g_xlin){                       /* fit the lens: dy' vs y, dz' vs z over this pass's own particles */
        const std::vector<double>& R=g_xtest[pass]; int m=(int)(R.size()/6);
        if(m<10){ printf("FATAL: xlin=1: too few particles of pass %d in the source dumps\n",pass); exit(1); }
        std::vector<double> Y(m),Z(m),DY(m),DZ(m);
        #pragma omp parallel for schedule(dynamic,16)
        for(int i=0;i<m;i++){
            const double* r=&R[(size_t)i*6]; double dux,duy,duz;
            xkick_particle_host(buf.data(),x.n,g_xaz[pass],x.tshift,g_xwin,r[0],r[1],r[2],r[3],r[4],r[5],&dux,&duy,&duz);
            double um=sqrt(r[3]*r[3]+r[4]*r[4]+r[5]*r[5]);
            Y[i]=r[1]; Z[i]=r[2]; DY[i]=duy/um; DZ[i]=duz/um;
        }
        double r2[2];
        for(int q=0;q<2;q++){
            const std::vector<double>& X=q?Z:Y; const std::vector<double>& V=q?DZ:DY;
            double sx=0,sv=0; for(int i=0;i<m;i++){ sx+=X[i]; sv+=V[i]; }
            double mx=sx/m, mv=sv/m, sxx=0,sxv=0,svv=0;
            for(int i=0;i<m;i++){ double u=X[i]-mx, v=V[i]-mv; sxx+=u*u; sxv+=u*v; svv+=v*v; }
            double b=(sxx>0)?sxv/sxx:0.0;
            x.c[3*q]=mv; x.c[3*q+1]=b; x.c[3*q+2]=mx; r2[q]=(svv>0)?b*b*sxx/svv:0.0;
        }
        x.lin=1;
        printf("  [xlin] pass %d: lens fitted on %d particles | dz' = %+.3f mrad %+.4f mrad/mm (z - %.2f mm), linear share %.0f %% |"
               " dy' = %+.3f mrad %+.4f mrad/mm (y - %.2f mm), %.0f %%\n", pass, m, x.c[3]*1e3, x.c[4], x.c[5]*1e3, 100.0*r2[1],
               x.c[0]*1e3, x.c[1], x.c[2]*1e3, 100.0*r2[0]);
    }
    return x;
}
static void xkick_end(XKick& x,int pass){
    if(!x.d && !x.xf) return;
    double s2[2]={0,0}; int c=0;
    CK(cudaMemcpy(s2,x.s2,2*sizeof(double),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&c,x.cnt,sizeof(int),cudaMemcpyDeviceToHost));
    printf("  [xsrc] pass %d: %d particles kicked by %d sources of the other passes | rms dz' %.3f mrad, dy' %.3f mrad\n",
           pass,c,x.xf? x.xrec : x.n,c? sqrt(s2[0]/c)*1e3 : 0.0, c? sqrt(s2[1]/c)*1e3 : 0.0);
    cudaFree(x.d); cudaFree(x.s2); cudaFree(x.cnt); x.d=NULL; x.s2=NULL; x.cnt=NULL;
    if(x.xf){ cudaFree(x.xf); x.xf=NULL; x.xfn=0; }
}

/* xmode=1,2 (host part) ---------------------------------------------------------------------
 * xfield_load() reads the same centre dumps as xsrc_load() (same tref, source charge qmac,
 * rotation to the cavity frame and projection to tau = 0) and builds, for every pass, its
 * whole bunch as one field model from ALL its records:
 *   xmode=1  centroid rb, mean velocity bs and the covariance of the tau = 0 positions in the
 *            rest frame of bs; principal axes and rms sizes of that covariance.
 *   xmode=2  the records deposited (cloud-in-cell) on a fine rest-frame grid, 96 x 100 x 100
 *            nodes over +-5 rms bunch lengths and +-25 mm, and on a coarse grid, 128 x 256 x 40
 *            nodes, that holds the bunch and the ends of every test path of the other passes;
 *            Poisson's equation with open boundaries (FFT on the doubled grid with the
 *            cell-integrated Green's function, cuFFT); E' = -grad phi' at the nodes (central
 *            differences, one-sided at the faces). Records outside the fine grid enter it
 *            through a coarse solve of those records alone, added at its nodes. */
#define XF_FINE0 96
#define XF_FINE1 100
#define XF_FINE2 100
#define XF_FINE_SIG 5.0
#define XF_FINE_TR 25e-3
#define XF_CRS0 128
#define XF_CRS1 256
#define XF_CRS2 40
#define CF(c) do{ cufftResult r_=(c); if(r_!=CUFFT_SUCCESS){printf("CUFFT err %d @%d\n",(int)r_,__LINE__);exit(1);} }while(0)
static XFDev g_xfh[11];               /* per source pass: its field model (device pointers inside) */
static int   g_xfrows[11];            /* records of each pass */

/* Antiderivative of 1/r: d3F/dxdydz = 1/sqrt(x^2+y^2+z^2). Never called at a zero coordinate. */
static double xf_F(double x,double y,double z){
    double r=sqrt(x*x+y*y+z*z);
    double lx= x>0? log(x+r) : log((y*y+z*z)/(r-x));
    double ly= y>0? log(y+r) : log((x*x+z*z)/(r-y));
    double lz= z>0? log(z+r) : log((x*x+y*y)/(r-z));
    return y*z*lx+x*z*ly+x*y*lz-0.5*x*x*atan(y*z/(x*r))-0.5*y*y*atan(x*z/(y*r))-0.5*z*z*atan(x*y/(z*r));
}
__global__ void xf_cmul(cufftDoubleComplex* a,const cufftDoubleComplex* b,size_t n,double s){
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    double re=a[i].x*b[i].x-a[i].y*b[i].y, im=a[i].x*b[i].y+a[i].y*b[i].x;
    a[i].x=s*re; a[i].y=s*im;
}
/* Potential [V] at the nodes of an n[0] x n[1] x n[2] grid with spacing h from node charges
 * rho [C], open boundaries. */
static void xf_solve(const std::vector<double>& rho,const int* n,const double* h,std::vector<double>& phi){
    const int N0=2*n[0], N1=2*n[1], N2=2*n[2], N2h=N2/2+1, M0=N0+1, M1=N1+1, M2=N2+1;
    const size_t NR=(size_t)N0*N1*N2, NC=(size_t)N0*N1*N2h;
    std::vector<double> Fc((size_t)M0*M1*M2);
    #pragma omp parallel for schedule(static)
    for(int i=0;i<M0;i++){ double x=(i-n[0]-0.5)*h[0];
        for(int j=0;j<M1;j++){ double y=(j-n[1]-0.5)*h[1];
            for(int k=0;k<M2;k++) Fc[((size_t)i*M1+j)*M2+k]=xf_F(x,y,(k-n[2]-0.5)*h[2]); } }
    std::vector<double> G(NR), D(NR,0.0);
    const double K4=1.0/(4.0*PI*permt), vol=h[0]*h[1]*h[2];
    #pragma omp parallel for schedule(static)
    for(int i=0;i<N0;i++) for(int j=0;j<N1;j++) for(int k=0;k<N2;k++){
        #define XF_FC(a,b,c) Fc[((size_t)(i+(a))*M1+(j+(b)))*M2+(k+(c))]
        double g=XF_FC(1,1,1)-XF_FC(0,1,1)-XF_FC(1,0,1)+XF_FC(0,0,1)-XF_FC(1,1,0)+XF_FC(0,1,0)+XF_FC(1,0,0)-XF_FC(0,0,0);
        #undef XF_FC
        /* monotonic offset (i-n0, j-n1, k-n2) -> FFT order */
        G[((size_t)((i+n[0])%N0)*N1+(j+n[1])%N1)*N2+(k+n[2])%N2]=K4*g;
    }
    for(int i=0;i<n[0];i++) for(int j=0;j<n[1];j++) for(int k=0;k<n[2];k++)
        D[((size_t)i*N1+j)*N2+k]=rho[((size_t)i*n[1]+j)*n[2]+k]/vol;
    double *dG,*dD; cufftDoubleComplex *cG,*cD;
    CK(cudaMalloc(&dG,NR*sizeof(double))); CK(cudaMalloc(&dD,NR*sizeof(double)));
    CK(cudaMalloc(&cG,NC*sizeof(cufftDoubleComplex))); CK(cudaMalloc(&cD,NC*sizeof(cufftDoubleComplex)));
    CK(cudaMemcpy(dG,G.data(),NR*sizeof(double),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dD,D.data(),NR*sizeof(double),cudaMemcpyHostToDevice));
    cufftHandle pf,pb;
    CF(cufftPlan3d(&pf,N0,N1,N2,CUFFT_D2Z)); CF(cufftPlan3d(&pb,N0,N1,N2,CUFFT_Z2D));
    CF(cufftExecD2Z(pf,dG,cG)); CF(cufftExecD2Z(pf,dD,cD));
    xf_cmul<<<(unsigned)((NC+255)/256),256>>>(cD,cG,NC,1.0/(double)NR); CKK();
    CF(cufftExecZ2D(pb,cD,dD));
    CK(cudaMemcpy(D.data(),dD,NR*sizeof(double),cudaMemcpyDeviceToHost));
    cufftDestroy(pf); cufftDestroy(pb); cudaFree(dG); cudaFree(dD); cudaFree(cG); cudaFree(cD);
    phi.assign((size_t)n[0]*n[1]*n[2],0.0);
    for(int i=0;i<n[0];i++) for(int j=0;j<n[1];j++) for(int k=0;k<n[2];k++)
        phi[((size_t)i*n[1]+j)*n[2]+k]=D[((size_t)i*N1+j)*N2+k];
}
struct XFGrid { int n[3]; double h[3], a[3]; std::vector<float> E; };
static inline bool xf_in(const XFGrid& g,double x0,double x1,double x2){
    return fabs(x0)<g.a[0]-1.01*g.h[0] && fabs(x1)<g.a[1]-1.01*g.h[1] && fabs(x2)<g.a[2]-1.01*g.h[2];
}
/* Grid of half-widths a, nodes n: deposit the rows of X (rest frame, 3 floats each) that lie
 * inside it (only those with use[i] if use is given), solve, E' = -grad phi'. held[i] = 1 if
 * row i was deposited. */
static void xf_grid(const std::vector<float>& X,const std::vector<char>* use,double qmac,
                    const double* a,const int* n,XFGrid& g,std::vector<char>* held){
    for(int d=0;d<3;d++){ g.n[d]=n[d]; g.a[d]=a[d]; g.h[d]=2.0*a[d]/(n[d]-1); }
    const size_t nn=(size_t)n[0]*n[1]*n[2], m=X.size()/3;
    std::vector<double> rho(nn,0.0);
    if(held) held->assign(m,0);
    for(size_t i=0;i<m;i++){
        if(use && !(*use)[i]) continue;
        double x0=X[3*i], x1=X[3*i+1], x2=X[3*i+2];
        if(!xf_in(g,x0,x1,x2)) continue;
        if(held) (*held)[i]=1;
        double u0=(x0+g.a[0])/g.h[0], u1=(x1+g.a[1])/g.h[1], u2=(x2+g.a[2])/g.h[2];
        int i0=(int)floor(u0), i1=(int)floor(u1), i2=(int)floor(u2);
        double f0=u0-i0, f1=u1-i1, f2=u2-i2;
        for(int c=0;c<8;c++){ int d0=(c>>2)&1, d1=(c>>1)&1, d2=c&1;
            rho[((size_t)(i0+d0)*n[1]+(i1+d1))*n[2]+(i2+d2)]+=qmac*(d0?f0:1.0-f0)*(d1?f1:1.0-f1)*(d2?f2:1.0-f2); }
    }
    std::vector<double> phi; xf_solve(rho,n,g.h,phi);
    g.E.assign(3*nn,0.0f);
    for(int i=0;i<n[0];i++) for(int j=0;j<n[1];j++) for(int k=0;k<n[2];k++){
        int ix[3]={i,j,k}; size_t id=((size_t)i*n[1]+j)*n[2]+k;
        for(int d=0;d<3;d++){
            int lo=ix[d]>0? ix[d]-1 : 0, hi=ix[d]<n[d]-1? ix[d]+1 : n[d]-1;
            int jl[3]={i,j,k}, jh[3]={i,j,k}; jl[d]=lo; jh[d]=hi;
            double pl=phi[((size_t)jl[0]*n[1]+jl[1])*n[2]+jl[2]], ph=phi[((size_t)jh[0]*n[1]+jh[1])*n[2]+jh[2]];
            g.E[3*id+d]=(float)(-(ph-pl)/((hi-lo)*g.h[d]));
        }
    }
}
static void xf_interp_host(const XFGrid& g,double x0,double x1,double x2,double* E){   /* trilinear, clipped */
    double u[3]={(x0+g.a[0])/g.h[0],(x1+g.a[1])/g.h[1],(x2+g.a[2])/g.h[2]}; int i[3]; double f[3];
    for(int d=0;d<3;d++){ i[d]=(int)floor(u[d]); if(i[d]<0) i[d]=0; if(i[d]>g.n[d]-2) i[d]=g.n[d]-2; f[d]=u[d]-i[d]; }
    E[0]=E[1]=E[2]=0.0;
    for(int c=0;c<8;c++){ int d0=(c>>2)&1, d1=(c>>1)&1, d2=c&1;
        double w=(d0?f[0]:1.0-f[0])*(d1?f[1]:1.0-f[1])*(d2?f[2]:1.0-f[2]);
        const float* e=&g.E[3*(((size_t)(i[0]+d0)*g.n[1]+(i[1]+d1))*g.n[2]+(i[2]+d2))];
        E[0]+=w*e[0]; E[1]+=w*e[1]; E[2]+=w*e[2]; }
}
/* Eigen-decomposition of a symmetric 3x3 matrix (cyclic Jacobi): A = V diag(w) V^T, columns of V. */
static void xf_eig3(const double Ain[3][3],double w[3],double V[3][3]){
    double A[3][3]; for(int i=0;i<3;i++) for(int j=0;j<3;j++){ A[i][j]=Ain[i][j]; V[i][j]=(i==j); }
    for(int sweep=0;sweep<60;sweep++){
        double off=A[0][1]*A[0][1]+A[0][2]*A[0][2]+A[1][2]*A[1][2], dg=A[0][0]*A[0][0]+A[1][1]*A[1][1]+A[2][2]*A[2][2];
        if(off<=1e-30*dg) break;
        for(int p=0;p<2;p++) for(int q=p+1;q<3;q++){
            if(A[p][q]==0.0) continue;
            double th=(A[q][q]-A[p][p])/(2.0*A[p][q]);
            double t=(th>=0? 1.0:-1.0)/(fabs(th)+sqrt(th*th+1.0)), c=1.0/sqrt(t*t+1.0), s=t*c;
            double J[3][3]={{1,0,0},{0,1,0},{0,0,1}}; J[p][p]=c; J[q][q]=c; J[p][q]=s; J[q][p]=-s;
            double T[3][3], B[3][3], W[3][3];
            for(int i=0;i<3;i++) for(int j=0;j<3;j++){ T[i][j]=0; for(int k=0;k<3;k++) T[i][j]+=A[i][k]*J[k][j]; }
            for(int i=0;i<3;i++) for(int j=0;j<3;j++){ B[i][j]=0; for(int k=0;k<3;k++) B[i][j]+=J[k][i]*T[k][j]; }
            for(int i=0;i<3;i++) for(int j=0;j<3;j++){ W[i][j]=0; for(int k=0;k<3;k++) W[i][j]+=V[i][k]*J[k][j]; }
            for(int i=0;i<3;i++) for(int j=0;j<3;j++){ A[i][j]=B[i][j]; V[i][j]=W[i][j]; }
        }
    }
    for(int i=0;i<3;i++) w[i]=A[i][i];
}
static void xfield_load(){
    if(!g_xmode) return;
    /* Gauss-Legendre nodes on [0,1]: 6-point rule on XF_NT/6 equal panels */
    const double xg[6]={-0.9324695142031520278,-0.6612093864662645137,-0.2386191860831969086,
                         0.2386191860831969086, 0.6612093864662645137, 0.9324695142031520278};
    const double wg[6]={ 0.1713244923791703450, 0.3607615730481386076, 0.4679139345726910473,
                         0.4679139345726910473, 0.3607615730481386076, 0.1713244923791703450};
    double hu[XF_NT], hw[XF_NT]; const int npan=XF_NT/6;
    for(int p=0;p<npan;p++) for(int k=0;k<6;k++){ hu[6*p+k]=(p+0.5*(xg[k]+1.0))/npan; hw[6*p+k]=0.5*wg[k]/npan; }
    CK(cudaMemcpyToSymbol(c_xf_u,hu,sizeof(hu))); CK(cudaMemcpyToSymbol(c_xf_w,hw,sizeof(hw)));
    /* every pass at tau = 0: position S, velocity / c, tau of its crossing (same steps as xsrc_load) */
    std::vector<float> S[11], B[11], T[11];
    for(int j=1;j<=10;j++){
        g_xfrows[j]=0;
        char fn[512]; snprintf(fn,sizeof(fn),"%s_p%02d_centre.bin",g_xsrc,j);
        FILE* f=fopen(fn,"rb"); if(!f) continue;
        int hdr[2]; double hd[2];
        if(fread(hdr,sizeof(int),2,f)!=2 || fread(hd,sizeof(double),2,f)!=2 || hdr[1]!=6 || hdr[0]<0){
            fclose(f); printf("FATAL: %s is not a centre dump\n",fn); exit(1); }
        int n=hdr[0]; std::vector<double> raw((size_t)n*6);
        if(n>0 && fread(raw.data(),sizeof(double),(size_t)n*6,f)!=(size_t)n*6){ fclose(f); printf("FATAL: %s is truncated\n",fn); exit(1); }
        fclose(f);
        double ca=cos(hd[0]), sa=sin(hd[0]);
        S[j].resize((size_t)3*n); B[j].resize((size_t)3*n); T[j].resize(n);
        for(int i=0;i<n;i++){
            const double* r=&raw[(size_t)i*6];
            double y=r[1], z=r[2], ux=r[3]*ca-r[4]*sa, uy=r[3]*sa+r[4]*ca, uz=r[5];
            double g=sqrt(1.0+(ux*ux+uy*uy+uz*uz)/(vel_c*vel_c));
            double bx=ux/(g*vel_c), by=uy/(g*vel_c), bz=uz/(g*vel_c);
            double tau=vel_c*(r[0]-(j-1)*RF_PERIOD-g_xs_tref);
            S[j][3*i]=(float)(-y*sa-bx*tau); S[j][3*i+1]=(float)(y*ca-by*tau); S[j][3*i+2]=(float)(z-bz*tau);
            B[j][3*i]=(float)bx; B[j][3*i+1]=(float)by; B[j][3*i+2]=(float)bz; T[j][i]=(float)tau;
        }
        g_xfrows[j]=n;
    }
    const int Wst=(int)(T_60/dt);
    const double qmac=I_PEAK*T_60/((double)g_xninj*Wst), K4=1.0/(4.0*PI*permt);
    std::vector<float> X[11];
    for(int j=1;j<=10;j++){
        int n=g_xfrows[j]; if(n<=0) continue;
        XFDev& s=g_xfh[j]; memset(&s,0,sizeof(XFDev));
        double rb[3]={0,0,0}, bs[3]={0,0,0};
        for(int i=0;i<n;i++) for(int d=0;d<3;d++){ rb[d]+=S[j][3*i+d]; bs[d]+=B[j][3*i+d]; }
        for(int d=0;d<3;d++){ rb[d]/=n; bs[d]/=n; s.rb[d]=rb[d]; s.bs[d]=bs[d]; }
        double bn=sqrt(bs[0]*bs[0]+bs[1]*bs[1]+bs[2]*bs[2]);
        for(int d=0;d<3;d++) s.n1[d]=bs[d]/bn;
        double e3[3]={-s.n1[0]*s.n1[2],-s.n1[1]*s.n1[2],1.0-s.n1[2]*s.n1[2]}, e3n=sqrt(e3[0]*e3[0]+e3[1]*e3[1]+e3[2]*e3[2]);
        for(int d=0;d<3;d++) s.e3[d]=e3[d]/e3n;
        s.e2[0]=s.e3[1]*s.n1[2]-s.e3[2]*s.n1[1]; s.e2[1]=s.e3[2]*s.n1[0]-s.e3[0]*s.n1[2]; s.e2[2]=s.e3[0]*s.n1[1]-s.e3[1]*s.n1[0];
        s.gam=1.0/sqrt(1.0-bn*bn); s.qK=qmac*(double)n*K4;
        X[j].resize((size_t)3*n); double cov[3][3]={{0,0,0},{0,0,0},{0,0,0}};
        for(int i=0;i<n;i++){
            double d0=S[j][3*i]-rb[0], d1=S[j][3*i+1]-rb[1], d2=S[j][3*i+2]-rb[2];
            double x[3]={s.gam*(d0*s.n1[0]+d1*s.n1[1]+d2*s.n1[2]), d0*s.e2[0]+d1*s.e2[1]+d2*s.e2[2], d0*s.e3[0]+d1*s.e3[1]+d2*s.e3[2]};
            for(int a=0;a<3;a++){ X[j][3*i+a]=(float)x[a]; for(int b=0;b<3;b++) cov[a][b]+=x[a]*x[b]; }
        }
        for(int a=0;a<3;a++) for(int b=0;b<3;b++) cov[a][b]/=n;
        if(g_xmode==1){
            double w[3], V[3][3]; xf_eig3(cov,w,V);
            for(int a=0;a<3;a++){ s.s2[a]=(float)(2.0*w[a]); for(int b=0;b<3;b++) s.R[3*a+b]=(float)V[b][a]; }
            printf("  [xsrc] pass %d: xmode=1 Gaussian of all %d records | rest-frame rms sizes %.2f, %.2f, %.2f mm (principal axes) | gamma %.2f\n",
                   j,n,1e3*sqrt(w[0]),1e3*sqrt(w[1]),1e3*sqrt(w[2]),s.gam);
        }
        if(g_xmode==2) s.af[0]=XF_FINE_SIG*sqrt(cov[0][0]);       /* fine grid half-length, finished below */
    }
    if(g_xmode==2){
        for(int j=1;j<=10;j++){
            int n=g_xfrows[j]; if(n<=0) continue;
            XFDev& s=g_xfh[j];
            double af[3]={s.af[0],XF_FINE_TR,XF_FINE_TR}, ac[3]={0,0,0};
            for(int i=0;i<n;i++) for(int d=0;d<3;d++) ac[d]=fmax(ac[d],fabs((double)X[j][3*i+d]));
            for(int k=1;k<=10;k++){                     /* ends of every test path that this pass kicks */
                if(k==j || (k-j)%g_xevery!=0 || g_xfrows[k]<=0) continue;
                for(int i=0;i<g_xfrows[k];i++){
                    double b[3]={B[k][3*i],B[k][3*i+1],B[k][3*i+2]}, bm=sqrt(b[0]*b[0]+b[1]*b[1]+b[2]*b[2]);
                    for(int sg=-1;sg<=1;sg+=2){
                        double tau=T[k][i]+sg*g_xwin/bm;
                        double d0=S[k][3*i]+b[0]*tau-(s.rb[0]+s.bs[0]*tau), d1=S[k][3*i+1]+b[1]*tau-(s.rb[1]+s.bs[1]*tau),
                               d2=S[k][3*i+2]+b[2]*tau-(s.rb[2]+s.bs[2]*tau);
                        ac[0]=fmax(ac[0],fabs(s.gam*(d0*s.n1[0]+d1*s.n1[1]+d2*s.n1[2])));
                        ac[1]=fmax(ac[1],fabs(d0*s.e2[0]+d1*s.e2[1]+d2*s.e2[2]));
                        ac[2]=fmax(ac[2],fabs(d0*s.e3[0]+d1*s.e3[1]+d2*s.e3[2]));
                    }
                }
            }
            for(int d=0;d<3;d++) ac[d]=fmax(1.05*ac[d],1.05*af[d]);
            const int nf[3]={XF_FINE0,XF_FINE1,XF_FINE2}, nc[3]={XF_CRS0,XF_CRS1,XF_CRS2};
            XFGrid fine, crs; std::vector<char> held;
            xf_grid(X[j],NULL,qmac,af,nf,fine,&held);
            xf_grid(X[j],NULL,qmac,ac,nc,crs,NULL);
            size_t nheld=0; for(size_t i=0;i<held.size();i++) nheld+=held[i];
            if(nheld<(size_t)n){                        /* records outside the fine grid: their field at its nodes */
                std::vector<char> outside(n); for(int i=0;i<n;i++) outside[i]=!held[i];
                XFGrid outer; xf_grid(X[j],&outside,qmac,ac,nc,outer,NULL);
                for(int i=0;i<nf[0];i++) for(int jj=0;jj<nf[1];jj++) for(int k=0;k<nf[2];k++){
                    double E[3]; xf_interp_host(outer,-fine.a[0]+i*fine.h[0],-fine.a[1]+jj*fine.h[1],-fine.a[2]+k*fine.h[2],E);
                    size_t id=((size_t)i*nf[1]+jj)*nf[2]+k;
                    for(int d=0;d<3;d++) fine.E[3*id+d]=(float)((double)fine.E[3*id+d]+E[d]);
                }
            }
            float *dEf,*dEc;
            CK(cudaMalloc(&dEf,fine.E.size()*sizeof(float))); CK(cudaMemcpy(dEf,fine.E.data(),fine.E.size()*sizeof(float),cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dEc,crs.E.size()*sizeof(float)));  CK(cudaMemcpy(dEc,crs.E.data(),crs.E.size()*sizeof(float),cudaMemcpyHostToDevice));
            for(int d=0;d<3;d++){ s.nf[d]=nf[d]; s.nc[d]=nc[d]; s.hf[d]=fine.h[d]; s.hc[d]=crs.h[d]; s.af[d]=fine.a[d]; s.ac[d]=crs.a[d]; }
            s.Ef=dEf; s.Ec=dEc;
            printf("  [xsrc] pass %d: xmode=2 Poisson grid of all %d records | fine %dx%dx%d, cells %.3f x %.3f x %.3f mm (rest frame),"
                   " %.4f of the records | coarse %dx%dx%d, half-widths %.1f x %.1f x %.1f mm\n",
                   j,n,nf[0],nf[1],nf[2],1e3*fine.h[0],1e3*fine.h[1],1e3*fine.h[2],(double)nheld/n,
                   nc[0],nc[1],nc[2],1e3*crs.a[0],1e3*crs.a[1],1e3*crs.a[2]);
        }
    }
    printf("[xsrc] xmode %d: %s, %d nodes on each path\n",g_xmode,
           g_xmode==1? "one rigid 3D Gaussian per pass (all records)" : "rest-frame Poisson grid per pass (all records)",XF_NT);
}
/* Upload the field models of every pass except this one (and passes not crossing with it). */
static void xfield_begin(XKick& x,int pass){
    std::vector<XFDev> v; int nrec=0;
    for(int j=1;j<=10;j++) if(j!=pass && (j-pass)%g_xevery==0 && g_xfrows[j]>0){ v.push_back(g_xfh[j]); nrec+=g_xfrows[j]; }
    x.tshift=(pass-1)*RF_PERIOD+g_xs_tref;
    if(v.empty()) return;
    CK(cudaMalloc(&x.xf,v.size()*sizeof(XFDev)));
    CK(cudaMemcpy(x.xf,v.data(),v.size()*sizeof(XFDev),cudaMemcpyHostToDevice));
    x.xfn=(int)v.size(); x.xrec=nrec;
    CK(cudaMalloc(&x.s2,2*sizeof(double))); CK(cudaMemset(x.s2,0,2*sizeof(double)));
    CK(cudaMalloc(&x.cnt,sizeof(int)));     CK(cudaMemset(x.cnt,0,sizeof(int)));
}
/* xmode=1,2 (host part end) */

/* msave= / mload=: one text line per magnet, M1 first. */
static void mfreeze_write(){
    FILE* f=fopen(g_msave,"w");
    if(!f){ printf("FATAL: msave=%s: cannot write\n",g_msave); exit(1); }
    fprintf(f,"# mag theta_rad rho_m drift_m ext_path_m KE_design_keV p_design_kgm/s B_field_T Nrf\n");
    fprintf(f,"# exit plane: mexit=%d\n",g_mexit);   /* mload= refuses a file closed with the other exit plane */
    for(int k=0;k<g_nfrz;k++){ const MagnetParams& m=g_mfrz[k];
        fprintf(f,"%d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %d\n",
                k+1,m.theta,m.rho,m.drift,m.ext_path,m.KE_design,m.p_design,m.B_field,m.Nrf); }
    fclose(f);
}
static void mfreeze_store(int k,const MagnetParams& m){      /* k = 0 for M1; rewrites the file */
    if(!g_msave[0]||k<0||k>=10) return;
    g_mfrz[k]=m; if(g_nfrz<k+1) g_nfrz=k+1;
    mfreeze_write();
}
static void mfreeze_load(){
    if(!g_mload[0]) return;
    FILE* f=fopen(g_mload,"r");
    if(!f){ printf("FATAL: mload=%s: cannot open\n",g_mload); exit(1); }
    char line[512]; int n=0, fexit=0;     /* files written before mexit= have no flag: old exit plane */
    while(fgets(line,sizeof(line),f)){
        if(line[0]=='#'){ const char* q=strstr(line,"mexit="); if(q) fexit=atoi(q+6); continue; }
        int k,nrf; double th,rho,d,ep,ke,p,bf;
        if(sscanf(line,"%d %lf %lf %lf %lf %lf %lf %lf %d",&k,&th,&rho,&d,&ep,&ke,&p,&bf,&nrf)!=9 || k<1 || k>10) continue;
        MagnetParams& m=g_mfrz[k-1]; memset(&m,0,sizeof(m));
        m.theta=th; m.rho=rho; m.drift=d; m.ext_path=ep; m.KE_design=ke; m.p_design=p; m.B_field=bf; m.Nrf=nrf;
        if(n<k) n=k;
    }
    fclose(f);
    if(n==0){ printf("FATAL: mload=%s: no magnet lines\n",g_mload); exit(1); }
    if(fexit!=g_mexit){
        printf("FATAL: mload=%s was closed with mexit=%d but this run has mexit=%d -- its drifts belong to the "
               "other exit plane (every return ~4.6 deg off). Use a file saved (msave=) with mexit=%d.\n",
               g_mload,fexit,g_mexit,g_mexit);
        exit(1);
    }
    g_nfrz=n;
    magnet_field_set_frozen(1);
    printf("[mfreeze] %s: %d magnets loaded -- drifts, radii and field trims fixed at the saved values (exit plane mexit=%d)\n",g_mload,n,fexit);
}
static void mtrim_load(){
    if(!g_mtrim[0]) return;
    if(!g_mload[0]){ printf("FATAL: mtrim= needs mload= (it moves the frozen trims)\n"); exit(1); }
    FILE* f=fopen(g_mtrim,"r");
    if(!f){ printf("FATAL: mtrim=%s: cannot open\n",g_mtrim); exit(1); }
    double eref[10]={0}; char line[256]; int n=0;
    while(fgets(line,sizeof(line),f)){
        if(line[0]=='#') continue;
        int k; double e;
        if(sscanf(line,"%d %lf",&k,&e)!=2 || k<1 || k>10 || e<=0.0) continue;
        eref[k-1]=e; n++;
    }
    fclose(f);
    if(n==0){ printf("FATAL: mtrim=%s: no 'k E_ref_keV' lines\n",g_mtrim); exit(1); }
    magnet_field_set_trimref(eref,10);
    printf("[mtrim] %s: trims follow the beam on",g_mtrim);
    for(int k=0;k<10;k++) if(eref[k]>0.0) printf(" M%d(%.1f)",k+1,eref[k]);
    printf(" keV -- trim = saved design energy + (arriving now - reference)\n");
}
static void mfreeze_take(int k,MagnetParams* m){             /* overwrite the closure-derived fields */
    if(k>=g_nfrz){ printf("FATAL: mload=%s has no line for M%d\n",g_mload,k+1); exit(1); }
    const MagnetParams& s=g_mfrz[k];
    m->theta=s.theta; m->rho=s.rho; m->drift=s.drift; m->ext_path=s.ext_path;
    m->KE_design=s.KE_design; m->p_design=s.p_design; m->B_field=s.B_field; m->Nrf=s.Nrf;
}

//============================ one full shot ================================
struct Shot { double trans,meanE,rmsE,bore_rms_mm;
              int n_inj,n_exit,n_refl,n_pipe,n_bore,n_entry,n_exithole,n_oth; };

static Shot run_shot(CavityHandle h,double* SB,double* SD,double NIt,int n_per_step,int sc_on,
                     int solve_every,double sigv,int verbose,
                     ExitRecord* h_exit_out=NULL,int* n_exit_out=NULL,
                     double* t_mid_out=NULL,int dump_pass=0){
    // RF phase compensation depends on the gun->entrance flight time, so it MUST be
    // recomputed per shot (xgun/xcav can change between shots in a scan).
    { double v0=rel_beta0*vel_c, Ttr=(g_xentry-g_xgun)/v0;
      double ph=fmod(PHI_CREST - RF_OMEGA*(Ttr + 0.5*T_60), 2.0*PI); if(ph<0) ph+=2.0*PI;
      h.p.phi0 = ph; }
    int Wsteps=(int)(T_60/dt);                       // 60-deg emission window
    int Ntot=n_per_step*Wsteps;
    CK(cudaMemcpyToSymbol(c_Ny,&g_Ny,sizeof(int)));
    CK(cudaMemcpyToSymbol(c_Nz,&g_Nz,sizeof(int)));
    CK(cudaMemcpyToSymbol(c_R,&g_R,sizeof(double)));
    double Lx=(g_xcav+CAV_b_outer+0.10)-g_xgun;
    long NC=(long)g_Nx*g_Ny*g_Nz;
    P* d_p; CK(cudaMalloc(&d_p,(size_t)Ntot*sizeof(P)));
    double *d_rho,*d_phi,*d_Ex,*d_Ey,*d_Ez;
    CK(cudaMalloc(&d_rho,NC*sizeof(double))); CK(cudaMalloc(&d_phi,NC*sizeof(double)));
    CK(cudaMalloc(&d_Ex,NC*sizeof(double))); CK(cudaMalloc(&d_Ey,NC*sizeof(double))); CK(cudaMalloc(&d_Ez,NC*sizeof(double)));
    CK(cudaMemset(d_phi,0,NC*sizeof(double)));
    CK(cudaMemset(d_Ex,0,NC*sizeof(double))); CK(cudaMemset(d_Ey,0,NC*sizeof(double))); CK(cudaMemset(d_Ez,0,NC*sizeof(double)));
    int* d_ctr; CK(cudaMalloc(&d_ctr,7*sizeof(int))); CK(cudaMemset(d_ctr,0,7*sizeof(int)));
    double *d_sE,*d_sE2,*d_br2; int* d_bn;
    CK(cudaMalloc(&d_sE,sizeof(double)));  CK(cudaMemset(d_sE,0,sizeof(double)));
    CK(cudaMalloc(&d_sE2,sizeof(double))); CK(cudaMemset(d_sE2,0,sizeof(double)));
    CK(cudaMalloc(&d_br2,sizeof(double))); CK(cudaMemset(d_br2,0,sizeof(double)));
    CK(cudaMalloc(&d_bn,sizeof(int)));     CK(cudaMemset(d_bn,0,sizeof(int)));
    // diagnostics: envelope + loss histogram over the whole machine
    const int NBIN=200; double xlo=g_xgun, xhi=g_xcav+CAV_b_outer+0.10;
    double* d_es2; int *d_ecnt,*d_lb;
    CK(cudaMalloc(&d_es2,NBIN*sizeof(double))); CK(cudaMemset(d_es2,0,NBIN*sizeof(double)));
    CK(cudaMalloc(&d_ecnt,NBIN*sizeof(int)));   CK(cudaMemset(d_ecnt,0,NBIN*sizeof(int)));
    CK(cudaMalloc(&d_lb,NBIN*sizeof(int)));     CK(cudaMemset(d_lb,0,NBIN*sizeof(int)));
    // SEAM: exit-record buffer (only when the caller asks for it)
    double* d_tmid=NULL; int* d_ntmid=NULL;
    CK(cudaMalloc(&d_tmid,sizeof(double))); CK(cudaMemset(d_tmid,0,sizeof(double)));
    CK(cudaMalloc(&d_ntmid,sizeof(int)));   CK(cudaMemset(d_ntmid,0,sizeof(int)));
    ExitRecord* d_ex=NULL; int* d_exn=NULL; int* d_exslot=NULL; int excap=0;
    if(h_exit_out){ excap=Ntot;
        CK(cudaMalloc(&d_ex,(size_t)excap*sizeof(ExitRecord)));
        CK(cudaMalloc(&d_exn,sizeof(int))); CK(cudaMemset(d_exn,0,sizeof(int)));
        /* per-particle record slot, -1 = has not crossed the exit plane */
        CK(cudaMalloc(&d_exslot,(size_t)excap*sizeof(int)));
        CK(cudaMemset(d_exslot,0xFF,(size_t)excap*sizeof(int))); }
    CenRec* d_cen=NULL; int* d_cen_n=NULL; int cencap=0;
    XKick xk=xkick_begin(1);
    if(dump_pass>0 && g_dump[0]){ cencap=Ntot;
        CK(cudaMalloc(&d_cen,(size_t)cencap*sizeof(CenRec)));
        CK(cudaMalloc(&d_cen_n,sizeof(int))); CK(cudaMemset(d_cen_n,0,sizeof(int))); }

    double v0=rel_beta0*vel_c;
    int max_steps = Wsteps + (int)(((g_xentry-g_xgun)/v0 + 2.4/v0)/dt) + 3000;
    int nparts=0,ninj=0, tpb=256, prog=max_steps/25; if(prog<1)prog=1;
    auto tstart=std::chrono::steady_clock::now();
    for(int step=0; step<max_steps; step++){
        if(step<Wsteps){ gun_emit<<<(n_per_step+tpb-1)/tpb,tpb>>>(d_p,nparts,n_per_step,sigv,g_xgun,g_r0,
                             0x9E3779B97F4A7C15ULL^(0xD1B54A32D192ED03ULL*(unsigned long long)(step+1)));
            nparts+=n_per_step; ninj+=n_per_step; }
        if(sc_on && (step==0 || step%solve_every==0)){
            mreset<<<(NC+tpb-1)/tpb,tpb>>>(d_rho,g_Nx);
            mdeposit<<<(nparts+tpb-1)/tpb,tpb>>>(d_p,nparts,d_rho,g_Nx,g_x0,g_inje);
            { dim3 t3(8,8,8), nb((g_Nx+7)/8,(g_Ny+7)/8,(g_Nz+7)/8);
              int sw= step==0?250:g_sweeps;
              for(int s=0;s<sw;s++){ msor<<<nb,t3>>>(d_phi,d_rho,g_Nx,g_x0,Lx,g_somega,0);
                                     msor<<<nb,t3>>>(d_phi,d_rho,g_Nx,g_x0,Lx,g_somega,1);} }
            mefield<<<(NC+tpb-1)/tpb,tpb>>>(d_phi,d_Ex,d_Ey,d_Ez,g_Nx,g_x0,Lx);
        }
        push_all<<<(nparts+tpb-1)/tpb,tpb>>>(d_p,nparts,h,step*dt,g_xcav,SB,SD,NIt,
                                             d_Ex,d_Ey,d_Ez,sc_on,g_Nx,g_x0,
                                             d_ctr,d_sE,d_sE2,d_br2,d_bn,
                                             d_lb,NBIN,xlo,xhi,g_xgun,
                                             d_ex,d_exn,excap,d_exslot,g_xexit,
                                             d_tmid,d_ntmid,d_cen,d_cen_n,cencap,
                                             xk.d,xk.n,h.p.phi_rot,xk.tshift,g_xwin,xk.s2,xk.cnt,
                                             xk.lin,xk.c[0],xk.c[1],xk.c[2],xk.c[3],xk.c[4],xk.c[5],
                                             xk.xf,xk.xfn,g_xmode);
        if(step%8==0) env_kernel<<<(nparts+tpb-1)/tpb,tpb>>>(d_p,nparts,d_es2,d_ecnt,NBIN,xlo,xhi);
        if(step%2000==1999){
            CKK(); CK(cudaDeviceSynchronize());
            int c[7]; CK(cudaMemcpy(c,d_ctr,7*sizeof(int),cudaMemcpyDeviceToHost));
            if(c[0]+c[1]+c[2]+c[3]+c[4]+c[5]+c[6]>=ninj && step>=Wsteps) break;
        }
        if(verbose && step%prog==0){
            CK(cudaDeviceSynchronize());
            int c[7]; CK(cudaMemcpy(c,d_ctr,7*sizeof(int),cudaMemcpyDeviceToHost));
            double el=std::chrono::duration<double>(std::chrono::steady_clock::now()-tstart).count();
            double fr=(step+1.0)/max_steps;
            printf("\r  [shot] %3.0f%%  exit %d  lost pipe/entry/bore/exit %d/%d/%d/%d  elapsed %.0fs  ETA<~%.0fs   ",
                   100*fr,c[0],c[2],c[4],c[3],c[5],el,el*(1/fr-1)); fflush(stdout);
        }
    }
    if(verbose) printf("\n");
    CK(cudaDeviceSynchronize());
    int c[7]; CK(cudaMemcpy(c,d_ctr,7*sizeof(int),cudaMemcpyDeviceToHost));
    double sE=0,sE2=0,br2=0; int bn=0;
    CK(cudaMemcpy(&sE,d_sE,sizeof(double),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&sE2,d_sE2,sizeof(double),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&br2,d_br2,sizeof(double),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&bn,d_bn,sizeof(int),cudaMemcpyDeviceToHost));
    Shot s; s.n_inj=ninj; s.n_exit=c[0]; s.n_refl=c[1]; s.n_pipe=c[2]; s.n_bore=c[3];
    s.n_entry=c[4]; s.n_exithole=c[5]; s.n_oth=c[6];
    s.trans=(double)c[0]/ninj;
    s.meanE=c[0]? sE/c[0]:0.0; s.rmsE=c[0]? sqrt(fmax(0.0,sE2/c[0]-s.meanE*s.meanE)):0.0;
    s.bore_rms_mm = bn? sqrt(br2/bn)*1e3 : -1.0;
    if(verbose) printf("  NI=%.0f lsol=%.2f xgun=%.2f r0=%.1fmm xcav=%.2f rdrift=%.0fmm sc=%d :\n"
                       "     trans=%.1f%%  E=%.0f+-%.0f keV  bore_rms=%.1fmm(n=%d)\n"
                       "     LOSSES: drift-pipe %.1f%% | ENTRY-hole %.1f%% | bore %.1f%% | EXIT-hole %.1f%% | other %.1f%% | refl %.1f%%\n",
        NIt,g_lsol,g_xgun,g_r0*1e3,g_xcav,g_R*1e3,sc_on,
        100*s.trans,s.meanE,s.rmsE,s.bore_rms_mm,bn,
        100.0*c[2]/ninj,100.0*c[4]/ninj,100.0*c[3]/ninj,100.0*c[5]/ninj,100.0*c[6]/ninj,100.0*c[1]/ninj);
    // sanity: every injected particle must be accounted for (exit+refl+losses).
    int acct=c[0]+c[1]+c[2]+c[3]+c[4]+c[5]+c[6];
    if(verbose && acct<ninj)
        printf("  [!] WARNING: %d of %d particles unaccounted (still in flight or kernel failure)\n",
               ninj-acct,ninj);
    if(g_profile && verbose){
        std::vector<double> es2(NBIN); std::vector<int> ec(NBIN), lb(NBIN);
        CK(cudaMemcpy(es2.data(),d_es2,NBIN*sizeof(double),cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ec.data(),d_ecnt,NBIN*sizeof(int),cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(lb.data(),d_lb,NBIN*sizeof(int),cudaMemcpyDeviceToHost));
        printf("  PROFILE  x[m]  rt_rms[mm]  n_samples  lost_here   (aperture at x)\n");
        for(int b=0;b<NBIN;b++){
            double xc=xlo+(b+0.5)/NBIN*(xhi-xlo);
            double rt= ec[b]>0? sqrt(es2[b]/ec[b])*1e3 : 0.0;
            double axc=fabs(xc-g_xcav);
            double ap = (axc<CAV_a_inner)? R_BORE*1e3
                      : (fabs(axc-CAV_b_outer)<0.02)? R_BORE*1e3
                      : (axc<CAV_b_outer)? R_GAP*1e3 : g_R*1e3;
            printf("  P %.4f %.3f %d %d %.0f\n", xc, rt, ec[b], lb[b], ap);
        }
    }
    { double st=0; int nt=0;
      CK(cudaMemcpy(&st,d_tmid,sizeof(double),cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(&nt,d_ntmid,sizeof(int),cudaMemcpyDeviceToHost));
      if(t_mid_out) *t_mid_out = nt? st/nt : -1.0;
      cudaFree(d_tmid); cudaFree(d_ntmid); }
    if(h_exit_out){
        int nex=0; CK(cudaMemcpy(&nex,d_exn,sizeof(int),cudaMemcpyDeviceToHost));
        if(nex>excap) nex=excap;
        CK(cudaMemcpy(h_exit_out,d_ex,(size_t)nex*sizeof(ExitRecord),cudaMemcpyDeviceToHost));
        /* COMPACT: keep only records confirmed at the exit branch. The dropped ones
         * crossed the exit plane and were then killed on the 20 mm exit hole -- they
         * are exit-hole losses, not beam handed to the next magnet. */
        int kept=0;
        for(int i=0;i<nex;i++) if(h_exit_out[i].slice_index==1) h_exit_out[kept++]=h_exit_out[i];
        if(nex>kept) printf("    [seam] exit records %d -> %d confirmed (%d crossed the plane"
                            " then hit the exit hole, %.3f%%)\n",nex,kept,nex-kept,
                            100.0*(nex-kept)/(nex>0?nex:1));
        if(n_exit_out) *n_exit_out=kept;
        if(dump_pass>0 && g_dump[0]){
            std::vector<double> rows((size_t)(kept>0?kept:1)*6);
            for(int i=0;i<kept;i++){ double* r=&rows[(size_t)i*6]; r[0]=h_exit_out[i].KE_keV; r[1]=h_exit_out[i].y;
                r[2]=h_exit_out[i].yp; r[3]=h_exit_out[i].z; r[4]=h_exit_out[i].zp; r[5]=h_exit_out[i].t_cross; }
            dump_write("exit",dump_pass,rows.data(),kept,6,h.p.phi_rot); }
        cudaFree(d_ex); cudaFree(d_exn); cudaFree(d_exslot);
    }
    if(d_cen){ int nc=0; CK(cudaMemcpy(&nc,d_cen_n,sizeof(int),cudaMemcpyDeviceToHost)); if(nc>cencap) nc=cencap;
        std::vector<CenRec> hc(nc>0?nc:1);
        if(nc>0) CK(cudaMemcpy(hc.data(),d_cen,(size_t)nc*sizeof(CenRec),cudaMemcpyDeviceToHost));
        dump_write("centre",dump_pass,(const double*)hc.data(),nc,6,h.p.phi_rot);
        cudaFree(d_cen); cudaFree(d_cen_n); }
    xkick_end(xk,1);
    cudaFree(d_p);cudaFree(d_rho);cudaFree(d_phi);cudaFree(d_Ex);cudaFree(d_Ey);cudaFree(d_Ez);
    cudaFree(d_ctr);cudaFree(d_sE);cudaFree(d_sE2);cudaFree(d_br2);cudaFree(d_bn);
    cudaFree(d_es2);cudaFree(d_ecnt);cudaFree(d_lb);
    return s;
}

//======================= SEAM: staged re-injection =========================
// Place magnet output at the cavity ENTRANCE plane on the absolute lab clock.
// One particle per staged slot; a slot fires exactly once, in the step whose
// window contains its t_inj.
__global__ void stage_inject(P* p,char* inj,const StagedParticle* st,int n,
                             double xent,double t_lo,double t_hi,int* nctr,CavityHandle h){
    int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=n||inj[t]) return;
    double ti=st[t].t_inj; if(ti<t_lo||ti>=t_hi) return;
    double KE=st[t].KE_keV*1e3;                      // eV
    double g=1.0+KE/rest_mE, bet=sqrt(1.0-1.0/(g*g)), v=bet*vel_c;
    double yp=st[t].yp, zp=st[t].zp;
    double vx=v/sqrt(1.0+yp*yp+zp*zp), vy=vx*yp, vz=vx*zp;
    P q; q.x=xent; q.y=st[t].y; q.z=st[t].z;
    q.ux=g*vx; q.uy=g*vy; q.uz=g*vz; q.alive=1;
    if(c_ap.wall) aperture_lump(c_ap,h,-1,ti,q.y,q.z,&q.ux,&q.uy,&q.uz);   /* entry hole, pipe side */
    p[t]=q; inj[t]=1; atomicAdd(nctr,1);
}

//======================= SEAM: pass 2 ======================================
// Same push, same cavity map, same aperture, same space charge as pass 1.
// Solenoid excitation is 0: the recirculated beam does not traverse the
// injector coil. The clock is the SAME absolute clock as pass 1, so the RF
// phase carries across the magnet and synchronicity is tested, not assumed.
static Shot run_pass2(CavityHandle h,double* SB,double* SD,
                      const StagedParticle* h_staged,int n_staged,
                      int sc_on,int solve_every,int verbose,
                      double* t_mid_out=NULL,
                      ExitRecord* h_exit_out=NULL,int* n_exit_out=NULL,
                      int pass_no=2,int dump=0){
    Shot s; memset(&s,0,sizeof(Shot));
    const int dump_pass = dump ? pass_no : 0;
    if(n_staged<=0){ s.bore_rms_mm=-1.0; return s; }
    double t_lo_all=h_staged[0].t_inj, t_hi_all=h_staged[0].t_inj;
    for(int i=1;i<n_staged;i++){ double t=h_staged[i].t_inj;
        if(t<t_lo_all)t_lo_all=t; if(t>t_hi_all)t_hi_all=t; }

    CK(cudaMemcpyToSymbol(c_Ny,&g_Ny,sizeof(int)));
    CK(cudaMemcpyToSymbol(c_Nz,&g_Nz,sizeof(int)));
    CK(cudaMemcpyToSymbol(c_R,&g_R,sizeof(double)));
    double Lx=(g_xcav+CAV_b_outer+0.10)-g_xgun;
    long NC=(long)g_Nx*g_Ny*g_Nz;

    P* d_p; CK(cudaMalloc(&d_p,(size_t)n_staged*sizeof(P)));
    CK(cudaMemset(d_p,0,(size_t)n_staged*sizeof(P)));      // alive=0 until injected
    StagedParticle* d_st; CK(cudaMalloc(&d_st,(size_t)n_staged*sizeof(StagedParticle)));
    CK(cudaMemcpy(d_st,h_staged,(size_t)n_staged*sizeof(StagedParticle),cudaMemcpyHostToDevice));
    char* d_inj; CK(cudaMalloc(&d_inj,(size_t)n_staged)); CK(cudaMemset(d_inj,0,(size_t)n_staged));
    int* d_ninj; CK(cudaMalloc(&d_ninj,sizeof(int))); CK(cudaMemset(d_ninj,0,sizeof(int)));

    double *d_rho,*d_phi,*d_Ex,*d_Ey,*d_Ez;
    CK(cudaMalloc(&d_rho,NC*sizeof(double))); CK(cudaMalloc(&d_phi,NC*sizeof(double)));
    CK(cudaMalloc(&d_Ex,NC*sizeof(double))); CK(cudaMalloc(&d_Ey,NC*sizeof(double))); CK(cudaMalloc(&d_Ez,NC*sizeof(double)));
    CK(cudaMemset(d_phi,0,NC*sizeof(double)));
    CK(cudaMemset(d_Ex,0,NC*sizeof(double))); CK(cudaMemset(d_Ey,0,NC*sizeof(double))); CK(cudaMemset(d_Ez,0,NC*sizeof(double)));
    int* d_ctr; CK(cudaMalloc(&d_ctr,7*sizeof(int))); CK(cudaMemset(d_ctr,0,7*sizeof(int)));
    double *d_sE,*d_sE2,*d_br2; int* d_bn;
    CK(cudaMalloc(&d_sE,sizeof(double)));  CK(cudaMemset(d_sE,0,sizeof(double)));
    CK(cudaMalloc(&d_sE2,sizeof(double))); CK(cudaMemset(d_sE2,0,sizeof(double)));
    CK(cudaMalloc(&d_br2,sizeof(double))); CK(cudaMemset(d_br2,0,sizeof(double)));
    CK(cudaMalloc(&d_bn,sizeof(int)));     CK(cudaMemset(d_bn,0,sizeof(int)));
    double* d_tmid; int* d_ntmid;
    CK(cudaMalloc(&d_tmid,sizeof(double))); CK(cudaMemset(d_tmid,0,sizeof(double)));
    CK(cudaMalloc(&d_ntmid,sizeof(int)));   CK(cudaMemset(d_ntmid,0,sizeof(int)));
    /* SEAM: pass-2 exit records -- the beam handed to M2. Same instrument the
     * pass-1 shot already has; run_pass2 previously passed NULL and threw it away. */
    ExitRecord* d_ex=NULL; int* d_exn=NULL; int* d_exslot=NULL; int excap=0;
    if(h_exit_out){ excap=n_staged;
        CK(cudaMalloc(&d_ex,(size_t)excap*sizeof(ExitRecord)));
        CK(cudaMalloc(&d_exn,sizeof(int))); CK(cudaMemset(d_exn,0,sizeof(int)));
        /* per-particle record slot, -1 = has not crossed the exit plane */
        CK(cudaMalloc(&d_exslot,(size_t)excap*sizeof(int)));
        CK(cudaMemset(d_exslot,0xFF,(size_t)excap*sizeof(int))); }
    CenRec* d_cen=NULL; int* d_cen_n=NULL; int cencap=0;
    XKick xk=xkick_begin(pass_no);
    if(dump_pass>0 && g_dump[0]){ cencap=n_staged;
        CK(cudaMalloc(&d_cen,(size_t)cencap*sizeof(CenRec)));
        CK(cudaMalloc(&d_cen_n,sizeof(int))); CK(cudaMemset(d_cen_n,0,sizeof(int))); }
    /* PASS-2 PROFILE: the same instrument run_shot already has for pass 1 --
     * rt_rms(x) from env_kernel plus the per-x loss histogram from push_all.
     * push_all already supports both; run_staged simply passed NULL. */
    const int NBIN2=200;
    double xlo2=g_xentry-0.10, xhi2=g_xexit+0.10;
    double* d_es2b; int *d_ecntb,*d_lbb;
    CK(cudaMalloc(&d_es2b,NBIN2*sizeof(double))); CK(cudaMemset(d_es2b,0,NBIN2*sizeof(double)));
    CK(cudaMalloc(&d_ecntb,NBIN2*sizeof(int)));   CK(cudaMemset(d_ecntb,0,NBIN2*sizeof(int)));
    CK(cudaMalloc(&d_lbb,NBIN2*sizeof(int)));     CK(cudaMemset(d_lbb,0,NBIN2*sizeof(int)));

    int inj_steps=(int)((t_hi_all-t_lo_all)/dt)+2;
    int max_steps=inj_steps+(int)((2.0*(CAV_b_outer+0.10))/(0.90*vel_c)/dt)+3000;
    int tpb=256, prog=max_steps/25; if(prog<1)prog=1; int ninj_h=0;
    auto tstart=std::chrono::steady_clock::now();
    for(int step=0; step<max_steps; step++){
        double t_lo=t_lo_all+step*dt, t_hi=t_lo+dt;
        if(step<inj_steps)
            stage_inject<<<(n_staged+tpb-1)/tpb,tpb>>>(d_p,d_inj,d_st,n_staged,g_xstage,t_lo,t_hi,d_ninj,h);
        if(sc_on && (step==0 || step%solve_every==0)){
            mreset<<<(NC+tpb-1)/tpb,tpb>>>(d_rho,g_Nx);
            mdeposit<<<(n_staged+tpb-1)/tpb,tpb>>>(d_p,n_staged,d_rho,g_Nx,g_x0,g_inje);
            { dim3 t3(8,8,8), nb((g_Nx+7)/8,(g_Ny+7)/8,(g_Nz+7)/8);
              int sw= step==0?250:g_sweeps;
              for(int q=0;q<sw;q++){ msor<<<nb,t3>>>(d_phi,d_rho,g_Nx,g_x0,Lx,g_somega,0);
                                     msor<<<nb,t3>>>(d_phi,d_rho,g_Nx,g_x0,Lx,g_somega,1);} }
            mefield<<<(NC+tpb-1)/tpb,tpb>>>(d_phi,d_Ex,d_Ey,d_Ez,g_Nx,g_x0,Lx);
        }
        push_all<<<(n_staged+tpb-1)/tpb,tpb>>>(d_p,n_staged,h,t_lo,g_xcav,SB,SD,0.0,
                                               d_Ex,d_Ey,d_Ez,sc_on,g_Nx,g_x0,
                                               d_ctr,d_sE,d_sE2,d_br2,d_bn,
                                               d_lbb,NBIN2,xlo2,xhi2,g_xgun,
                                               d_ex,d_exn,excap,d_exslot,g_xexit,
                                               d_tmid,d_ntmid,d_cen,d_cen_n,cencap,
                                               xk.d,xk.n,h.p.phi_rot,xk.tshift,g_xwin,xk.s2,xk.cnt,
                                             xk.lin,xk.c[0],xk.c[1],xk.c[2],xk.c[3],xk.c[4],xk.c[5],
                                             xk.xf,xk.xfn,g_xmode);
        if(step%8==0) env_kernel<<<(n_staged+tpb-1)/tpb,tpb>>>(d_p,n_staged,d_es2b,d_ecntb,NBIN2,xlo2,xhi2);
        if(step%2000==1999){
            CKK(); CK(cudaDeviceSynchronize());
            int c[7]; CK(cudaMemcpy(c,d_ctr,7*sizeof(int),cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&ninj_h,d_ninj,sizeof(int),cudaMemcpyDeviceToHost));
            if(step>=inj_steps && c[0]+c[1]+c[2]+c[3]+c[4]+c[5]+c[6]>=ninj_h) break;
        }
        if(verbose && step%prog==0){
            CK(cudaDeviceSynchronize());
            int c[7]; CK(cudaMemcpy(c,d_ctr,7*sizeof(int),cudaMemcpyDeviceToHost));
            double el=std::chrono::duration<double>(std::chrono::steady_clock::now()-tstart).count();
            double fr=(step+1.0)/max_steps;
            printf("\r  [pass%d] %3.0f%%  exit %d  lost pipe/entry/bore/exit %d/%d/%d/%d  elapsed %.0fs  ETA<~%.0fs   ",pass_no,
                   100*fr,c[0],c[2],c[4],c[3],c[5],el,el*(1/fr-1)); fflush(stdout);
        }
    }
    if(verbose) printf("\n");
    CK(cudaDeviceSynchronize());
    int c[7]; CK(cudaMemcpy(c,d_ctr,7*sizeof(int),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&ninj_h,d_ninj,sizeof(int),cudaMemcpyDeviceToHost));
    double sE=0,sE2=0,br2=0; int bn=0;
    CK(cudaMemcpy(&sE,d_sE,sizeof(double),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&sE2,d_sE2,sizeof(double),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&br2,d_br2,sizeof(double),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&bn,d_bn,sizeof(int),cudaMemcpyDeviceToHost));
    if(g_profile && verbose){
        std::vector<double> es2(NBIN2); std::vector<int> ec(NBIN2), lb(NBIN2);
        CK(cudaMemcpy(es2.data(),d_es2b,NBIN2*sizeof(double),cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ec.data(),d_ecntb,NBIN2*sizeof(int),cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(lb.data(),d_lbb,NBIN2*sizeof(int),cudaMemcpyDeviceToHost));
        printf("  PROFILE2  x[m]  rt_rms[mm]  n_samples  lost_here   (aperture at x)\n");
        for(int b=0;b<NBIN2;b++){
            double xc=xlo2+(b+0.5)/NBIN2*(xhi2-xlo2);
            double rt= ec[b]>0? sqrt(es2[b]/ec[b])*1e3 : 0.0;
            double axc=fabs(xc-g_xcav);
            double ap = (axc<CAV_a_inner)? R_BORE*1e3
                      : (fabs(axc-CAV_b_outer)<0.02)? R_BORE*1e3
                      : (axc<CAV_b_outer)? R_GAP*1e3 : g_R*1e3;
            printf("  Q %.4f %.3f %d %d %.0f\n", xc, rt, ec[b], lb[b], ap);
        }
    }
    s.n_inj=ninj_h; s.n_exit=c[0]; s.n_refl=c[1]; s.n_pipe=c[2]; s.n_bore=c[3];
    s.n_entry=c[4]; s.n_exithole=c[5]; s.n_oth=c[6];
    s.trans = ninj_h? (double)c[0]/ninj_h : 0.0;
    s.meanE = c[0]? sE/c[0]:0.0; s.rmsE = c[0]? sqrt(fmax(0.0,sE2/c[0]-s.meanE*s.meanE)):0.0;
    s.bore_rms_mm = bn? sqrt(br2/bn)*1e3 : -1.0;
    if(verbose){
        printf("  PASS %d: staged %d, injected %d\n",pass_no,n_staged,ninj_h);
        printf("     trans=%.1f%%  E=%.0f+-%.0f keV  bore_rms=%.1fmm(n=%d)\n",
               100*s.trans,s.meanE,s.rmsE,s.bore_rms_mm,bn);
        printf("     LOSSES: drift-pipe %.1f%% | ENTRY-hole %.1f%% | bore %.1f%% | EXIT-hole %.1f%% | other %.1f%% | refl %.1f%%\n",
               100.0*c[2]/(ninj_h?ninj_h:1),100.0*c[4]/(ninj_h?ninj_h:1),100.0*c[3]/(ninj_h?ninj_h:1),
               100.0*c[5]/(ninj_h?ninj_h:1),100.0*c[6]/(ninj_h?ninj_h:1),100.0*c[1]/(ninj_h?ninj_h:1));
        int acct=c[0]+c[1]+c[2]+c[3]+c[4]+c[5]+c[6];
        printf("     ACCOUNTING: exit+losses = %d  vs injected %d  %s\n",
               acct,ninj_h, acct==ninj_h?"[EXACT]":"[MISMATCH]");
        if(ninj_h!=n_staged)
            printf("     [!] %d staged particles never injected\n",n_staged-ninj_h);
    }
    { double st=0; int nt=0;
      CK(cudaMemcpy(&st,d_tmid,sizeof(double),cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(&nt,d_ntmid,sizeof(int),cudaMemcpyDeviceToHost));
      if(t_mid_out) *t_mid_out = nt? st/nt : -1.0;
      cudaFree(d_tmid); cudaFree(d_ntmid); }
    if(h_exit_out){
        int nex=0; CK(cudaMemcpy(&nex,d_exn,sizeof(int),cudaMemcpyDeviceToHost));
        if(nex>excap) nex=excap;
        CK(cudaMemcpy(h_exit_out,d_ex,(size_t)nex*sizeof(ExitRecord),cudaMemcpyDeviceToHost));
        /* COMPACT: keep only records confirmed at the exit branch. The dropped ones
         * crossed the exit plane and were then killed on the 20 mm exit hole -- they
         * are exit-hole losses, not beam handed to the next magnet. */
        int kept=0;
        for(int i=0;i<nex;i++) if(h_exit_out[i].slice_index==1) h_exit_out[kept++]=h_exit_out[i];
        if(nex>kept) printf("    [seam] exit records %d -> %d confirmed (%d crossed the plane"
                            " then hit the exit hole, %.3f%%)\n",nex,kept,nex-kept,
                            100.0*(nex-kept)/(nex>0?nex:1));
        if(n_exit_out) *n_exit_out=kept;
        if(dump_pass>0 && g_dump[0]){
            std::vector<double> rows((size_t)(kept>0?kept:1)*6);
            for(int i=0;i<kept;i++){ double* r=&rows[(size_t)i*6]; r[0]=h_exit_out[i].KE_keV; r[1]=h_exit_out[i].y;
                r[2]=h_exit_out[i].yp; r[3]=h_exit_out[i].z; r[4]=h_exit_out[i].zp; r[5]=h_exit_out[i].t_cross; }
            dump_write("exit",dump_pass,rows.data(),kept,6,h.p.phi_rot); }
        cudaFree(d_ex); cudaFree(d_exn); cudaFree(d_exslot);
    }
    if(d_cen){ int nc=0; CK(cudaMemcpy(&nc,d_cen_n,sizeof(int),cudaMemcpyDeviceToHost)); if(nc>cencap) nc=cencap;
        std::vector<CenRec> hc(nc>0?nc:1);
        if(nc>0) CK(cudaMemcpy(hc.data(),d_cen,(size_t)nc*sizeof(CenRec),cudaMemcpyDeviceToHost));
        dump_write("centre",dump_pass,(const double*)hc.data(),nc,6,h.p.phi_rot);
        cudaFree(d_cen); cudaFree(d_cen_n); }
    xkick_end(xk,pass_no);
    cudaFree(d_es2b);cudaFree(d_ecntb);cudaFree(d_lbb);
    cudaFree(d_p);cudaFree(d_st);cudaFree(d_inj);cudaFree(d_ninj);
    cudaFree(d_rho);cudaFree(d_phi);cudaFree(d_Ex);cudaFree(d_Ey);cudaFree(d_Ez);
    cudaFree(d_ctr);cudaFree(d_sE);cudaFree(d_sE2);cudaFree(d_br2);cudaFree(d_bn);
    return s;
}

//---- [M] mu-metal profile report for a given coil (called per scan case) ----
static int mumetal_report(double lsol,double NI){
    printf("  [M] mu-metal profile, lsol=%.2f NI=%.0f (coil ends %.3f m, shield to %.3f m)\n",
           lsol,NI,0.5*lsol,0.5*lsol+0.001*MM_EXTENT);
    printf("      x[m]  bare[G] shielded[G] factor\n");
    double worst=0;
    for(double x=0.0; x<=1.0001; x+=0.05){
        double bare=thick_sol_Bx0(x,lsol,a_sol,b_sol,NI), fac=mumetal_factor(x,lsol);
        if(fac>worst) worst=fac;
        if(x<=0.45001 || fabs(x-0.50)<1e-9 || fabs(x-1.00)<1e-9)
            printf("     %5.2f %8.3f %10.3f %6.3f\n",x,bare*1e4,bare*fac*1e4,fac);
    }
    int ok = worst<1.5;
    printf("      max factor 0..1 m = %.3f  [%s]\n",worst,ok?"PASS":"FAIL - clamp broken");
    return ok?0:1;
}

//============================ main =========================================
//============================ geometry setup ===============================
// Recomputed whenever xcav / lsol / xgun change (the 2-D scan moves xcav).
static int setup_geometry(int verbose){
    if(!g_xgun_explicit) g_xgun = -0.5*g_lsol - g_ggap;   // keep gun->coil gap fixed
    double x_wall_in = g_xcav - CAV_b_outer;
    if(x_wall_in < 0.5*g_lsol + 0.02){
        if(verbose) printf("FATAL: cavity wall (%.3f) overlaps the coil (ends %.3f). Increase xcav.\n",
                           x_wall_in, 0.5*g_lsol);
        return 1; }
    if(g_xgun > -0.5*g_lsol-0.01){
        if(verbose) printf("FATAL: gun (%.3f) is inside the coil (spans %.3f..%.3f).\n",
                           g_xgun,-0.5*g_lsol,0.5*g_lsol);
        return 1; }
    g_xentry = x_wall_in; g_xexit = g_xcav + CAV_b_outer;
    /* Wall mode: the scan loop calls this AFTER the cavity file is loaded, so it must
     * not undo the wall-mode planes. g_RH is set once the wall radius is known. */
    if(g_wall && g_RH>0.0){ g_xexit=g_xcav+g_RH; g_xstage=g_xcav-g_RH; }
    else                   { g_xstage=g_xentry; }
    g_x0 = g_xgun; g_Nx = (int)((g_xexit+0.10 - g_xgun)/INJ_dx)+2;
    return 0;
}


/* ---------------------------------------------------------------------------
 * print_beam_sigma -- full second-moment matrix of a set of exit records, for
 * ABSOLUTE beam-size propagation. Horizontal carries momentum deviation delta
 * alongside (y, y') because the magnets are dispersive; vertical is (z, z').
 * Also reports dispersion D = <y delta>/<delta^2>, the dispersion-free
 * (betatron) emittance and Twiss, and the y-z cross terms (linear coupling
 * should be ~0 by median-plane symmetry).
 * The line beginning "SIGMA" is machine-readable, SI units (m, rad), and is
 * what the full-cell optics tool reads.  NO LAMBDAS (nvcc --fmad=false trap).
 * ------------------------------------------------------------------------- */
struct BeamStats { double E, yrms, zrms, eyn, ezn; int n; };   /* eyn = betatron, normalised */
static void print_beam_sigma(const char* label,const ExitRecord* r,int n,BeamStats* out=NULL){
    if(n<2){ printf("  [sigma %s] too few records (%d)\n",label,n); return; }
    const double mc2=rest_mE/1e3;                    /* keV */
    double my=0,myp=0,mz=0,mzp=0,mE=0,mp=0;
    for(int i=0;i<n;i++){ my+=r[i].y; myp+=r[i].yp; mz+=r[i].z; mzp+=r[i].zp;
        double E=r[i].KE_keV; mE+=E; mp+=sqrt(E*E+2.0*E*mc2); }
    my/=n; myp/=n; mz/=n; mzp/=n; mE/=n; mp/=n;
    double yy=0,yyp=0,ypyp=0,yd=0,ypd=0,dd=0,zz=0,zzp=0,zpzp=0;
    double yz=0,yzp=0,ypz=0,ypzp=0,zd=0;
    for(int i=0;i<n;i++){
        double E=r[i].KE_keV, d=sqrt(E*E+2.0*E*mc2)/mp-1.0;
        double y=r[i].y-my, yp=r[i].yp-myp, z=r[i].z-mz, zp=r[i].zp-mzp;
        yy+=y*y; yyp+=y*yp; ypyp+=yp*yp; yd+=y*d; ypd+=yp*d; dd+=d*d;
        zz+=z*z; zzp+=z*zp; zpzp+=zp*zp;
        yz+=y*z; yzp+=y*zp; ypz+=yp*z; ypzp+=yp*zp; zd+=z*d;
    }
    yy/=n; yyp/=n; ypyp/=n; yd/=n; ypd/=n; dd/=n; zz/=n; zzp/=n; zpzp/=n;
    yz/=n; yzp/=n; ypz/=n; ypzp/=n; zd/=n;
    double D=(dd>0)?yd/dd:0.0, Dp=(dd>0)?ypd/dd:0.0;
    double byy=yy-D*D*dd, byyp=yyp-D*Dp*dd, bypyp=ypyp-Dp*Dp*dd;   /* betatron part */
    double ey_raw=sqrt(fmax(0.0,yy*ypyp-yyp*yyp));
    double ey=sqrt(fmax(0.0,byy*bypyp-byyp*byyp)), ez=sqrt(fmax(0.0,zz*zpzp-zzp*zzp));
    double gg=1.0+mE/mc2, bg=gg*sqrt(1.0-1.0/(gg*gg));
    printf("\n  === BEAM SIGMA at %s (N=%d, <KE>=%.1f keV, beta*gamma=%.4f) ===\n",label,n,mE,bg);
    printf("    horizontal: y_rms %.3f mm  y'_rms %.3f mrad  <yy'> %+.4f mm.mrad   delta_rms %.4f %%\n",
           sqrt(yy)*1e3,sqrt(ypyp)*1e3,yyp*1e6,sqrt(dd)*100);
    printf("                dispersion D %+.1f mm   D' %+.2f mrad   (<y delta> %+.3e m)\n",D*1e3,Dp*1e3,yd);
    printf("                emittance: raw %.3f, betatron %.3f mm.mrad (geometric)   "
           "Twiss beta %.3f m  alpha %+.3f\n",
           ey_raw*1e6,ey*1e6,(ey>0?byy/ey:0.0),(ey>0?-byyp/ey:0.0));
    printf("    vertical:   z_rms %.3f mm  z'_rms %.3f mrad  <zz'> %+.4f mm.mrad\n",
           sqrt(zz)*1e3,sqrt(zpzp)*1e3,zzp*1e6);
    printf("                emittance %.3f mm.mrad (geometric), %.2f normalised   "
           "Twiss beta %.3f m  alpha %+.3f\n",
           ez*1e6,ez*bg*1e6,(ez>0?zz/ez:0.0),(ez>0?-zzp/ez:0.0));
    printf("    y-z coupling (should be ~0): <yz>/(y z)=%+.3f  <yz'>=%+.2e  <y'z>=%+.2e  <z delta>=%+.2e\n",
           (yy>0&&zz>0)?yz/sqrt(yy*zz):0.0,yzp,ypz,zd);
    printf("SIGMA %s %.4f %.6e %.6e %.6e %.6e %.6e %.6e %.6e %.6e %.6e\n",
           label,mE,yy,yyp,ypyp,yd,ypd,dd,zz,zzp,zpzp);
    if(out){ out->E=mE; out->yrms=sqrt(yy); out->zrms=sqrt(zz);
             out->eyn=ey*bg; out->ezn=ez*bg; out->n=n; }
}

/* Staged particles (a magnet's output, at the re-entry plane) have the same
 * transverse phase space as exit records; reuse the one implementation. */
static void print_staged_sigma(const char* label,const StagedParticle* st,int n,BeamStats* out=NULL){
    std::vector<ExitRecord> r(n>0?n:1);
    for(int i=0;i<n;i++){ r[i].KE_keV=st[i].KE_keV; r[i].y=st[i].y; r[i].z=st[i].z;
        r[i].yp=st[i].yp; r[i].zp=st[i].zp; r[i].t_cross=st[i].t_inj; r[i].slice_index=0; }
    print_beam_sigma(label,r.data(),n,out);
}

static double beta_of(double KE_keV){ double g=1.0+KE_keV*1e3/rest_mE; return sqrt(1.0-1.0/(g*g)); }

/* Entry-to-centre time of the NEXT pass, for a beam entering at E_keV that will gain
 * about dW_keV over the whole pass. Three segments, not one speed:
 *   stub  (b_outer -> wall)        field-free, at E
 *   gap   (wall -> inner conductor) accelerating to ~E + dW/2, taken at E + dW/4
 *   interior (inner cond. -> centre) field-free, at E + dW/2
 * On pass 2 this is ~20 ps (~1 deg RF) closer than a single-speed estimate. */
static double t1b_estimate(double E_keV,double dW_keV,double bcav,double b){
    const double a=CAV_a_inner;
    return (b-bcav)/(vel_c*beta_of(E_keV))
         + (bcav-a)/(vel_c*beta_of(E_keV+0.25*dW_keV))
         +  a      /(vel_c*beta_of(E_keV+0.50*dW_keV));
}

/* ===========================================================================
 * RECIRCULATION LOOP -- magnets M2..M9 and passes 3..npass.
 *
 * Each step: close magnet M_p on the pass-p beam, transport, run pass p+1.
 *
 * CLOSURE ON THE REAL TRANSIT.  The analytic closure (2d + rho*theta) under-
 * estimates the external path: through a soft fringe the beam starts curving
 * before the nominal pole face, so its real path is ~5-6 % longer and an
 * analytic closure slips ~5 deg of RF per magnet (M1's known residual has the
 * same cause).  M2..M9 share one map and may walk within it, so each is closed
 * by iterating the drift until the REFERENCE's measured transit fills the time
 * budget exactly.  M1 is not touched: re-closing it moves rho and needs a new
 * solve.
 *
 * Time budget for magnet p:  T_rf - (t2a(p) + t1b(p+1))
 *   t2a(p)   -- MEASURED: pass-p exit time minus its cavity-centre time
 *   t1b(p+1) -- ESTIMATED: b / v at the energy a quarter-gain into pass p+1
 *               (the beam accelerates entering, so this overestimates slightly)
 * After pass p+1 runs, the real centre-to-centre time is printed as the check.
 * ======================================================================== */
struct RecircRow { int mag; double E_in, d_an, d, rho, surv, E_out, trans, cum, c2c, slip; int ph, analytic; BeamStats in; };

static void run_recirculation(CavityHandle h,double* SB,double* SD,MagnetParams* mags,
        std::vector<ExitRecord>& hex,int n_ex,double t_mid,double E_prev,int n_total,
        int n_ex1,double E1,const RecircRow& row1,const BeamStats& bs2)
{
    const double b=g_wall?g_RH:CAV_b_outer, sr=g_step_hi*PI/180.0, th=PI+sr, kap=tan(0.5*sr)*th;
    std::vector<RecircRow> rows; rows.push_back(row1);
    printf("\n================ RECIRCULATION: M2..M%d, passes 3..%d ================\n",
           g_npass-1,g_npass);
    printf("  rose step %.1f deg -> bend %.1f deg | space charge %s for passes >= 3 | "
           "extra thin-lens edge on M2..M9: %+.2f deg, plus %+.2f deg on M3..M9, "
           "plus %+.2f deg on M3 only\n",
           g_step_hi,180.0+g_step_hi,g_sc_hi?"ON":"off",g_edge_hi,g_edge_m3,g_edge_m3only);
    BeamStats bs_in=bs2;
    for(int p=2;p<g_npass;p++){
        const int mag=p;                                   /* M_p follows pass p */
        if(n_ex<=0){ printf("  [recirc] no beam left after pass %d -- stopping\n",p); break; }
        double E=0,tx=0; for(int i=0;i<n_ex;i++){ E+=hex[i].KE_keV; tx+=hex[i].t_cross; }
        E/=n_ex; tx/=n_ex;
        double dW=E-E_prev, t2a=tx-t_mid;
        double v=vel_c*beta_of(E);
        double t1b_est=t1b_estimate(E,dW,(h.p.b_cavity>0.0)?h.p.b_cavity:1.00,b);
        double ext=g_mrf*RF_PERIOD-(t2a+t1b_est);
        double d_an=(v*ext-kap*b)/(2.0+kap), d=d_an;
        if(d_an<=0.0 && !g_mload[0]){ printf("  *** M%d: no closure (analytic drift %.1f mm) -- stopping ***\n",mag,d_an*1e3); break; }

        MagnetParams& m=mags[p-1];
        double tr=-1.0, bend=0.0; int it=0;
        if(g_mload[0]){                  /* mload=: saved geometry and trim, not closed on this beam */
            memset(&m,0,sizeof(m));
            m.edge=(g_edge_hi+(mag>=3?g_edge_m3:0.0)+(mag==3?g_edge_m3only:0.0))*PI/180.0;
            m.zgap=G_PIPE; m.rap=G_PIPE;
            m.map_slot=(mag>=3 && g_magmap3[0])?MAP_SLOT_M3TO9:MAP_SLOT_M2TO9;
            mfreeze_take(p-1,&m); d=m.drift;
            tr=magnet_field_ref_transit(&m,m.KE_design,&bend);
        } else
        for(it=0;it<8;it++){
            memset(&m,0,sizeof(m));
            m.theta=th; m.rho=(b+d)*tan(0.5*sr); m.drift=d; m.edge=(g_edge_hi+(mag>=3?g_edge_m3:0.0)+(mag==3?g_edge_m3only:0.0))*PI/180.0;
            m.ext_path=2.0*d+m.rho*th; m.KE_design=E; m.Nrf=(int)g_mrf;
            m.zgap=G_PIPE; m.rap=G_PIPE;
            m.map_slot=(mag>=3 && g_magmap3[0])?MAP_SLOT_M3TO9:MAP_SLOT_M2TO9;
            { double Ee=E*1e3+rest_mE, pc=sqrt(Ee*Ee-rest_mE*rest_mE);
              m.p_design=pc*e_chg/vel_c; m.B_field=m.p_design/(e_chg*m.rho); }
            tr=magnet_field_ref_transit(&m,E,&bend);
            if(tr<0.0) break;
            if(fabs(tr-ext)<0.5e-12) break;      /* 0.5 ps = 0.02 deg; the Boris step is 0.15 ps */
            d-=(tr-ext)*v/(2.0+kap);
            if(d<=0.0) break;
        }
        if(tr<0.0||d<=0.0){ printf("  *** M%d: real-transit closure failed (d=%.1f mm) -- stopping ***\n",mag,d*1e3); break; }
        if(g_mload[0])
            printf("  [mfreeze] M%d loaded: drift %.2f mm, rho %.2f mm, trim at %.1f keV (beam arriving at %.1f keV)\n",
                   mag,m.drift*1e3,m.rho*1e3,m.KE_design,E);
        mfreeze_store(p-1,m);

        printf("\n=== M%d (FIELD MAP, slot %d) -- after pass %d ===\n",mag,m.map_slot,p);
        printf("  [M%d closure] E %.1f keV (gain %.1f) | t2a %.4f ns measured, t1b %.4f ns est. | budget %.4f ns\n",
               mag,E,dW,t2a*1e9,t1b_est*1e9,ext*1e9);
        printf("  [M%d closure] analytic drift %.2f mm -> REAL-TRANSIT drift %.2f mm (%d iter) | rho %.2f mm | "
               "transit %.4f ns | bend %.2f deg | B %.0f G\n",
               mag,d_an*1e3,d*1e3,it,m.rho*1e3,tr*1e9,bend,m.B_field*1e4);
        if(p>2){ char lb[32]; snprintf(lb,32,"M%d_ENTRANCE",mag); print_beam_sigma(lb,hex.data(),n_ex,&bs_in); }

        std::vector<StagedParticle> hst(n_ex);
        double mt=0,smear=0; int ph=0;
        int nst=magnet_field_apply(p-1,mags,hex.data(),n_ex,hst.data(),&mt,&smear,&ph);
        double surv=(n_ex>0)?(double)nst/n_ex:0.0;
        { char lb[32]; snprintf(lb,32,"M%d_EXIT",mag); print_staged_sigma(lb,hst.data(),nst); }
        if(nst<0.25*n_ex)
            printf("  *** WARNING: M%d staged only %d of %d (%.1f %%) -- beam collapsing; "
                   "carrying on, but treat downstream numbers with suspicion ***\n",mag,nst,n_ex,100.0*surv);
        if(nst<=0){ printf("  [recirc] M%d staged nothing -- stopping\n",mag); break; }
        double tre=0; for(int i=0;i<nst;i++) tre+=hst[i].t_inj; tre/=nst;

        std::vector<ExitRecord> hexN(nst); int n_exN=0; double t_midN=-1.0;
        CavityHandle hp=h;                       /* this pass's own crossing line */
        if(passrot_on(h)) hp.p.phi_rot=pass_azimuth_rad(p+1);
        printf("  [pass%d] crossing azimuth %.0f deg\n",p+1,hp.p.phi_rot*180.0/PI);
        Shot sp=run_pass2(hp,SB,SD,hst.data(),nst,g_sc_hi,g_solve,1,&t_midN,hexN.data(),&n_exN,p+1,g_dump[0]?1:0);
        double c2c=(t_midN-t_mid)/RF_PERIOD, slip=(c2c-g_mrf)*360.0;
        printf("  [M%d sync] centre-to-centre %.4f ns = %.4f Trf  (slip %+.2f deg) | t1b actual %.4f vs est. %.4f ns\n",
               mag,(t_midN-t_mid)*1e9,c2c,slip,(t_midN-tre)*1e9,t1b_est*1e9);

        RecircRow r; r.mag=mag; r.E_in=E; r.d_an=d_an; r.d=d; r.rho=m.rho; r.surv=surv;
        r.E_out=sp.meanE; r.trans=(nst>0)?(double)n_exN/nst:0.0; r.cum=(double)n_exN/n_total;
        r.c2c=c2c; r.slip=slip; r.ph=ph; r.analytic=0; r.in=bs_in; rows.push_back(r);

        hex.swap(hexN); n_ex=n_exN; t_mid=t_midN; E_prev=E;
    }

    /* ---------------------------- summary ---------------------------- */
    printf("\n================ RECIRCULATION SUMMARY ================\n");
    printf("  cumulative = fraction of all %d particles injected at the gun\n",n_total);
    printf("  step            E_in[keV]  drift an->used[mm]  rho[mm]  mag x pass   E_out[keV]  cumulative  slip[deg]\n");
    printf("  pass 1            %7.1f                                      %6.2f%%    %8.1f    %6.2f%%\n",
           50.0,100.0*n_ex1/n_total,E1,100.0*n_ex1/n_total);
    for(size_t i=0;i<rows.size();i++){
        const RecircRow& r=rows[i];
        printf("  M%d + pass %2d    %7.1f   %6.2f -> %6.2f   %6.2f    %6.2f%%    %8.1f    %6.2f%%   %+6.2f%s%s\n",
               r.mag,r.mag+1,r.E_in,r.d_an*1e3,r.d*1e3,r.rho*1e3,100.0*r.surv*r.trans,
               r.E_out,100.0*r.cum,r.slip,
               r.analytic?"  (analytic closure)":"",
               r.ph?"  *** PLACEHOLDER MAP ***":"");
    }
    printf("\n  beam at each magnet ENTRANCE (normalised emittances; y is betatron, dispersion removed)\n");
    printf("  magnet    E[keV]   y_rms[mm]  z_rms[mm]   eps_y,n   eps_z,n  [mm.mrad]\n");
    for(size_t i=0;i<rows.size();i++){
        const BeamStats& q=rows[i].in;
        printf("  M%d      %8.1f    %7.2f    %7.2f   %7.2f   %7.2f\n",
               rows[i].mag,q.E,q.yrms*1e3,q.zrms*1e3,q.eyn*1e6,q.ezn*1e6);
    }
}

int main(int argc,char**argv){
    bool scan=false;
    for(int a=1;a<argc;a++){
        if(!strncmp(argv[a],"ni=",3)) g_ni=atof(argv[a]+3);
        else if(!strncmp(argv[a],"lsol=",5)) g_lsol=atof(argv[a]+5);
        else if(!strncmp(argv[a],"xcav=",5)) g_xcav=atof(argv[a]+5);
        else if(!strncmp(argv[a],"ninj=",5)) g_ninj=atoi(argv[a]+5);
        else if(!strncmp(argv[a],"solve=",6)) g_solve=atoi(argv[a]+6);
        else if(!strncmp(argv[a],"sc=",3)) g_sc=atoi(argv[a]+3);
        else if(!strncmp(argv[a],"emit=",5)) g_emit=1.4142135624*atof(argv[a]+5)*1e-6;
        else if(!strncmp(argv[a],"phi=",4)) PHI_CREST=atof(argv[a]+4)*PI/180.0;  // deg -> rad
        else if(!strncmp(argv[a],"seam=",5)) g_seam=atoi(argv[a]+5);
        else if(!strncmp(argv[a],"edge=",5)) g_edge_deg=atof(argv[a]+5);
        else if(!strncmp(argv[a],"drift=",6)) g_drift=atof(argv[a]+6);
        else if(!strncmp(argv[a],"step=",5))  g_step=atof(argv[a]+5);
        else if(!strncmp(argv[a],"map=",4))   g_magmap=argv[a]+4;
        else if(!strncmp(argv[a],"map2=",5))  g_magmap2=argv[a]+5;
        else if(!strncmp(argv[a],"map3=",5))  g_magmap3=argv[a]+5;
        else if(!strncmp(argv[a],"mapr=",5))  g_mapr=atof(argv[a]+5);
        else if(!strncmp(argv[a],"map2r=",6)) g_map2r=atof(argv[a]+6);
        else if(!strncmp(argv[a],"map3r=",6)) g_map3r=atof(argv[a]+6);
        else if(!strncmp(argv[a],"bin=",4))   g_cavbin=argv[a]+4;
        else if(!strncmp(argv[a],"aplens=",7)) g_aplens=atoi(argv[a]+7);
        else if(!strncmp(argv[a],"wall=",5))   g_wall=atoi(argv[a]+5);
        else if(!strncmp(argv[a],"twall=",6))  g_twall=atof(argv[a]+6);
        else if(!strncmp(argv[a],"apfile=",7)) g_apfile=argv[a]+7;
        else if(!strncmp(argv[a],"passrot=",8)) g_passrot=atoi(argv[a]+8);
        else if(!strncmp(argv[a],"npass=",6)) g_npass=atoi(argv[a]+6);
        else if(!strncmp(argv[a],"sc_hi=",6)) g_sc_hi=atoi(argv[a]+6);
        else if(!strncmp(argv[a],"step_hi=",8)) g_step_hi=atof(argv[a]+8);
        else if(!strncmp(argv[a],"mrf=",4))   g_mrf=atof(argv[a]+4);
        else if(!strncmp(argv[a],"ptest=",6)) g_ptest=atoi(argv[a]+6);
        else if(!strncmp(argv[a],"sweeps=",7)) g_sweeps=atoi(argv[a]+7);
        else if(!strncmp(argv[a],"somega=",7)) g_somega=atof(argv[a]+7);
        else if(!strncmp(argv[a],"rdrift=",7)){ g_R=atof(argv[a]+7)*1e-3;   // mm -> m
            g_Ny=2*(int)(g_R/INJ_dy+0.5)+1; g_Nz=g_Ny; }
        else if(!strncmp(argv[a],"xgun=",5)){ g_xgun=atof(argv[a]+5); g_xgun_explicit=1; }
        else if(!strncmp(argv[a],"ggap=",5)) g_ggap=atof(argv[a]+5);
        else if(!strncmp(argv[a],"mumetal=",8)) g_mumetal=atoi(argv[a]+8);
        else if(!strncmp(argv[a],"r0=",3)) g_r0=atof(argv[a]+3)*1e-3;
        else if(!strcmp(argv[a],"profile")) g_profile=1;
        else if(!strncmp(argv[a],"m1close=",8)) g_m1close=atoi(argv[a]+8);
        else if(!strncmp(argv[a],"edge_hi=",8)) g_edge_hi=atof(argv[a]+8);
        else if(!strncmp(argv[a],"edge_m3=",8)) g_edge_m3=atof(argv[a]+8);
        else if(!strncmp(argv[a],"edge_m3only=",12)) g_edge_m3only=atof(argv[a]+12);
        else if(!strncmp(argv[a],"dump=",5)) g_dump=argv[a]+5;
        else if(!strncmp(argv[a],"xsrc=",5))  g_xsrc=argv[a]+5;
        else if(!strncmp(argv[a],"xninj=",6)) g_xninj=atoi(argv[a]+6);
        else if(!strncmp(argv[a],"xnsrc=",6)) g_xnsrc=atoi(argv[a]+6);
        else if(!strncmp(argv[a],"xwin=",5))  g_xwin=atof(argv[a]+5);
        else if(!strncmp(argv[a],"xlin=",5))  g_xlin=atoi(argv[a]+5);
        else if(!strncmp(argv[a],"xevery=",7)){ g_xevery=atoi(argv[a]+7); if(g_xevery<1) g_xevery=1; }
        else if(!strncmp(argv[a],"xmode=",6)) g_xmode=atoi(argv[a]+6);
        else if(!strncmp(argv[a],"ipeak=",6)) I_PEAK=atof(argv[a]+6);
        else if(!strncmp(argv[a],"msave=",6)) g_msave=argv[a]+6;
        else if(!strncmp(argv[a],"mload=",6)) g_mload=argv[a]+6;
        else if(!strncmp(argv[a],"mtrim=",6)) g_mtrim=argv[a]+6;
        else if(!strncmp(argv[a],"mexit=",6)) g_mexit=atoi(argv[a]+6);
        else if(!strncmp(argv[a],"berr1=",6))  g_berr1=atof(argv[a]+6);
        else if(!strncmp(argv[a],"berr2=",6))  g_berr2=atof(argv[a]+6);
        else if(!strncmp(argv[a],"berr39=",7)) g_berr39=atof(argv[a]+7);
        else if(!strncmp(argv[a],"rfamp=",6))  g_rfamp=atof(argv[a]+6);
        else if(!strcmp(argv[a],"scan")) scan=true;
        else {
            /* An unrecognised switch used to be ignored silently -- a scan could run
             * for an hour with a setting that never took effect. Stop instead. */
            printf("FATAL: unknown argument '%s' -- not running with a switch that would be ignored\n",argv[a]);
            return 1;
        }
    }
    if(g_xmode<0 || g_xmode>2){ printf("FATAL: xmode=%d: use 0 (point charges), 1 (Gaussian) or 2 (Poisson grid)\n",g_xmode); return 1; }
    if(g_xmode && !g_xsrc[0]){ printf("FATAL: xmode=%d sets the field of the xsrc= bunches; it needs xsrc=\n",g_xmode); return 1; }
    if(g_xmode && g_xlin){ printf("FATAL: xlin=1 fits its lens with the point-charge kick; it is not implemented for xmode=%d\n",g_xmode); return 1; }
    if(setup_geometry(1)) return 1;
    xsrc_load();
    xfield_load();
    mfreeze_load();
    mtrim_load();
    magnet_field_set_exitwall(g_mexit);
    if(g_mexit) printf("[mexit] magnet transits end at the cavity wall (drift past the hard-edge exit face), not drift past the fringe\n");
    magnet_field_set_berr(g_berr1,g_berr2,g_berr39);
    // bunch charge
    int Wsteps=(int)(T_60/dt); int Ntot=g_ninj*Wsteps;
    g_qmac=(I_PEAK*T_60)/Ntot; g_inje=g_qmac/(permt*INJ_dx*INJ_dy*INJ_dz);
    // phase compensation: bunch mid-emission arrives at the entrance on crest
    double v0=rel_beta0*vel_c, Ttr=(g_xentry-g_xgun)/v0;
    g_phi0 = fmod(PHI_CREST - RF_OMEGA*(Ttr + 0.5*T_60), 2.0*PI); if(g_phi0<0) g_phi0+=2.0*PI;

    printf("SINGLE-SHOT recirculating accelerator | gun %.2f -> coil(l=%.2f,NI=%.0f) -> cavity center %.2f (entry %.2f, exit %.2f)\n",
           g_xgun,g_lsol,g_ni,g_xcav,g_xentry,g_xexit);
    printf("  bunch: 60 deg, %.2f nC, %d particles | SC grid %dx%dx%d (1 mm) sc=%d solve=%d | eps_n=%.0f | sweeps=%d somega=%.2f\n",
           I_PEAK*T_60*1e9, Ntot, g_Nx,g_Ny,g_Nz, g_sc,g_solve, g_emit/1.4142135624/1e-6, g_sweeps,g_somega);
    // [F] field check
    { double NIl=g_ni*(5.0/g_lsol), Bl=thick_sol_Bx0(0,5.0,a_sol,b_sol,NIl), Bi=(4.0e-7*PI)*NIl/5.0;
      double B0=thick_sol_Bx0(0,g_lsol,a_sol,b_sol,g_ni);
      printf("  [F] B(0)=%.4f T (ideal %.4f, ratio %.3f); long-coil %.4f [%s]\n",
             B0,(4.0e-7*PI)*g_ni/g_lsol,B0/((4.0e-7*PI)*g_ni/g_lsol),Bl/Bi,fabs(Bl/Bi-1)<0.02?"PASS":"FAIL");
      if(fabs(Bl/Bi-1)>=0.02) return 1; }

    CavityHandle h;
    if(g_rfamp!=0.0) printf("[rfamp] RF amplitude error %+.4f %% (cavity mode and hole lenses)\n",g_rfamp*100.0);
    if(cavity_field_load(g_cavbin,CAVITY_PEAK_ER*(1.0+g_rfamp),g_phi0,-1.0,&h)){
        printf("FATAL: cannot load %s\n",g_cavbin); return 1; }
    {   /* hole lenses: tables to the GPU, descriptor to constant memory */
        ApTab T; memset(&T,0,sizeof(T));
        if(g_aplens) T=aperture_tables_load(g_apfile,h);
        else printf("[aperture] hole fields off (aplens=1 to enable)\n");
        if(g_aplens && !T.on){ printf("FATAL: aplens=1 but %s did not load\n",g_apfile); return 1; }
        g_xstage=g_xentry;
        if(g_wall){
            const double bcav=(h.p.b_cavity>0.0)?h.p.b_cavity:1.00;
            if(T.on && fabs(T.twall-g_twall)>1e-6){
                printf("[wall] using the aperture tables' wall thickness %.2f mm (twall=%.2f mm ignored)\n",
                       T.twall*1e3,g_twall*1e3); g_twall=T.twall; }
            T.wall=1; T.bcav=bcav; T.twall=g_twall; T.a=h.p.a;
            h.p.sharp_walls=1;
            g_RH=bcav+g_twall;
            g_xexit=g_xcav+g_RH; g_xstage=g_xcav-g_RH;
            printf("[wall] WALL MODE: handoff at r = %.4f m (wall %.4f + %.1f mm) | exit plane x=%.4f, "
                   "staging x=%.4f | sharp field walls | %s\n",g_RH,bcav,g_twall*1e3,g_xexit,g_xstage,
                   T.on?"pipe-side lens applied as a kick at the handoff":"no hole lenses (aplens=0)");
            if(!g_m1close)
                printf("[wall] *** m1close=0: M1's analytic closure uses C2C_MEAS, measured to the old 1.05 m "
                       "planes -- use m1close=1 in wall mode ***\n");
        }
        cudaMemcpyToSymbol(c_ap,&T,sizeof(ApTab));
    }
    printf("    per-pass crossing azimuth: %s%s\n", passrot_on(h)?"ON":"off",
           (g_passrot<0)?"  (auto: on for v5+ bins, which record their hole pattern)":"");
    if(passrot_on(h) && h.p.version>=5u &&
       (fabs(g_step-h.p.pattern_first_deg)>0.01 || fabs(g_step_hi-h.p.pattern_step_deg)>0.01))
        printf("    *** WARNING: the file's hole pattern is %.1f/%.1f deg but step=%.1f step_hi=%.1f --\n"
               "    *** every pass would read the wrong crossing line. Fix the steps or use passrot=0. ***\n",
               h.p.pattern_first_deg,h.p.pattern_step_deg,g_step,g_step_hi);
    /* M1 field map. Non-fatal by request: falls back to the analytic hard-edge
     * magnet. The [M1] banner states which path is live, so a fallback cannot be
     * mistaken for a field-map result. */
    if(g_magmap && g_magmap[0]){
        g_have_map = magnet_field_load(g_magmap);
        printf("[magnet] %s : %s\n", g_magmap,
               g_have_map ? "loaded -- M1 uses the REAL FIELD MAP"
                          : "NOT LOADED -- falling back to the ANALYTIC hard-edge magnet");
        if(g_magmap2 && g_magmap2[0]){
            /* M2..M9 share one magnet; declared geometry is what the map was SOLVED
             * for, so a mismatched use is detected, not assumed. */
            g_have_map2 = magnet_field_load_slot(g_magmap2, MAP_SLOT_M2TO9, 198.0, 0.1722);
            printf("[magnet] %s : %s\n", g_magmap2, g_have_map2
                   ? "loaded -- M2..M9 use the REAL FIELD MAP (slot 1)"
                   : "NOT LOADED -- tracking will stop after pass 2");
        }
        if(g_magmap3 && g_magmap3[0]){
            g_have_map3 = magnet_field_load_slot(g_magmap3, MAP_SLOT_M3TO9, 198.0, 0.1722);
            printf("[magnet] %s : %s\n", g_magmap3, g_have_map3
                   ? "loaded -- M3..M9 use this map (slot 2); M2 stays on map2"
                   : "NOT LOADED -- M3..M9 are assigned slot 2 and will report INVALID");
        }
        if(g_mapr >0.0) magnet_field_set_rmap(MAP_SLOT_M1,    g_mapr *1e-3);
        if(g_map2r>0.0) magnet_field_set_rmap(MAP_SLOT_M2TO9, g_map2r*1e-3);
        if(g_map3r>0.0) magnet_field_set_rmap(MAP_SLOT_M3TO9, g_map3r*1e-3);
        if(g_npass>10) g_npass=10;
        if(g_npass>2 && !g_have_map2)
            printf("[magnet] *** npass=%d requested but no map2= loaded: stopping after pass 2 ***\n",g_npass);
    } else {
        printf("[magnet] map disabled (map=\"\") -- analytic hard-edge magnet\n");
    }
    double *SB,*SD; CK(cudaMalloc(&SB,NTAB*sizeof(double))); CK(cudaMalloc(&SD,NTAB*sizeof(double)));
    build_Bx0<<<(NTAB+255)/256,256>>>(SB,g_lsol,g_mumetal); build_dBx0<<<(NTAB+255)/256,256>>>(SB,SD);
    CK(cudaDeviceSynchronize());

    // [P] integrated-timing self-test: 1 on-axis particle, no SC, no solenoid ->
    // must reproduce the probe's on-crest gain (~857 keV)
    {
        printf("=== SELF-TEST [P]: single on-axis particle from the gun (sc=0, NI=0) ===\n");
        Shot s=run_shot(h,SB,SD,0.0, 1, 0, 8, 0.0, 0);
        double gain=s.meanE-50.0;
        double V_tot = 2.0*CAVITY_PEAK_ER*(1.0+g_rfamp)*CAVITY_V_GAP_IDEAL*1e-3;   // keV, 2 crossings
        double ttf   = gain/V_tot;
        bool ok = s.n_exit==s.n_inj && ttf>0.815 && ttf<0.845;
        printf("  [P] exit %d/%d  E=%.1f keV (gain %.1f, V_tot %.1f keV, TTF %.4f) [%s]\n",
               s.n_exit,s.n_inj,s.meanE,gain,V_tot,ttf, ok?"PASS":"FAIL");
        /* TTF is a cavity/transit property, so this gate is a BIN check -- but it is
         * phase- and energy-dependent. ptest=0 still RUNS and PRINTS it, without aborting. */
        if(!ok && g_ptest){ printf("*** integrated timing failed -- fix before physics ***\n"); return 1; }
    }

    printf("\n=== PHYSICS SHOT ===\n");
    double sigv=g_emit*v0*1.4142135624/(rel_beta0*rel_gamma0*g_r0);   // FIX: must use the runtime spot
    if(scan){
        // ---- 3-D coarse sweep: lsol x (coil->cavity gap) x NI ----
        // Parametrised by GAP (coil-end to cavity entry) rather than absolute xcav,
        // so the layouts stay physically comparable as lsol changes.
        // LONG-COIL branch, gap >= 5 cm (fringe field at the cavity wall < ~9%).
        // NI is SCALED per length: equal focal length needs NI ~ sqrt(lsol), so a
        // fixed NI list would waste shots on badly-detuned lenses. Reference point
        // is the measured optimum NI=2100 at lsol=0.50.
        // ---- FINALISED operating point: one shot ----
        // lsol=0.60, gap=0.075, NI=2301 = 1.00 x the law 2970*sqrt(lsol).
        // (The old 3 x 5 stage-1 grid at gap=0.12 is retired; it was the 10 mm
        //  aperture study and overrides the finalised defaults if left in.)
        /* The operating point now comes from the COMMAND LINE (lsol=, xcav=, ni=).
         * It used to be hardcoded here ({0.60}, 0.075, {{2301}}), which silently
         * ignored ni=/lsol=/xcav= -- a solenoid scan ran the same point every time.
         * With no switches the defaults give exactly the finalised point:
         * lsol 0.60, gap = xcav - b_outer - lsol/2 = 0.075, NI 2301. */
        const double CL []={g_lsol};                                  // lsol
        const double CG  = g_xcav - CAV_b_outer - 0.5*g_lsol;         // coil->cavity gap
        const int nC=1, nF=1;
        const double CNI[nC][nF]={{g_ni}};
        printf("  [scan] operating point from the command line: lsol=%.3f m  gap=%.4f m  NI=%.0f\n",
               g_lsol,CG,g_ni);
        FILE* fp=fopen("scan_results.txt","w");
        if(fp){
            fprintf(fp,"# MU-METAL ON: point lsol=%.3f NI=%.0f (%.2fx law) gap=%.3f ggap=%.2f\n",
                    g_lsol,g_ni,g_ni/(2970.0*sqrt(g_lsol)),CG,g_ggap);
            fprintf(fp,"# eps_n=%.0f mm.mrad  r0=%.1f mm  rdrift=%.0f mm | apertures 20mm radius\n",
                    g_emit/1.4142135624/1e-6,g_r0*1e3,g_R*1e3);
            fprintf(fp,"# NOTE: the f_in/f_out fit is for lsol=0.25; lsol=0.60 is an EXTRAPOLATION\n");
            fprintf(fp,"#\n# lsol[m] mumetal xcav[m] xgun[m] NI  trans[%%] E_mean[keV] E_rms[keV] bore_rms[mm]"
                       " loss_pipe[%%] loss_entry[%%] loss_bore[%%] loss_exit[%%] loss_other[%%] loss_refl[%%]\n");
            fflush(fp);
        }
        for(int ic=0; ic<nC; ic++){
            g_lsol=CL[ic];
            g_xcav=CAV_b_outer+0.5*g_lsol+CG;
            if(setup_geometry(0)){ printf("  (skip lsol=%.2f)\n",g_lsol); continue; }
            g_mumetal=1;
            build_Bx0<<<(NTAB+255)/256,256>>>(SB,g_lsol,g_mumetal);
            build_dBx0<<<(NTAB+255)/256,256>>>(SB,SD);
            CK(cudaDeviceSynchronize());
            if(mumetal_report(g_lsol,CNI[ic][0])) return 1;
            for(int jf=0; jf<nF; jf++){
                double NIv=CNI[ic][jf];
                printf("  --- lsol=%.2f gap=%.2f  NI=%.0f (%.2fx law)  MU-METAL ON ---\n",
                       g_lsol,CG,NIv,NIv/(2970.0*sqrt(g_lsol)));
                std::vector<ExitRecord> hex(g_ninj*(int)(T_60/dt)); int n_ex=0;
                double t_mid1=-1.0;
                Shot s2=run_shot(h,SB,SD,NIv,g_ninj,g_sc,g_solve,sigv,1,
                                 g_seam?hex.data():NULL,&n_ex,&t_mid1,g_dump[0]?1:0);
                //-------- SEAM: pass 1 -> M1 (analytic hard edge) -> pass 2 --------
                if(g_seam){
                    // M1 geometry: the settled identical-magnet design point.
                    /* M1_BOUT must equal the radius at which the exit records were
                     * taken (g_xexit = g_xcav + CAV_b_outer), or closure and transit
                     * refer to different planes. Measured t2a+t1b = 7.5733 ns confirms
                     * the beam leaves the RF field at CAV_b_outer = 1.05. */
                    const double M1_BOUT=g_wall?g_RH:CAV_b_outer, M1_STEP=g_step;
                    /* Closure  rho = (b+d)tan(s/2)  and timing  2d + rho*theta = ext*v
                     * fix d uniquely once the bend angle is chosen. Derive it. */
                    double M1_GAP, M1_GAP_AN=-1.0;
                    { const double sr  = M1_STEP*PI/180.0;
                      const double th  = PI + sr;
                      const double kap = tan(0.5*sr)*th;
                      const double Ee  = s2.meanE*1e3 + rest_mE;          // eV
                      const double v1  = vel_c*sqrt(1.0-(rest_mE/Ee)*(rest_mE/Ee));
                      const double ext = g_mrf*RF_PERIOD - C2C_MEAS;
                      const double Lreq= ext*v1;
                      M1_GAP = (Lreq - kap*M1_BOUT)/(2.0+kap);
                      printf("  [M1 closure] step %.2f deg -> bend %.2f deg | mrf=%.0f"
                             " | ext %.3f ns -> L %.1f mm -> DERIVED drift %.1f mm\n",
                             M1_STEP,180.0+M1_STEP,g_mrf,ext*1e9,Lreq*1e3,M1_GAP*1e3);
                      if(g_drift>=0.0){
                          printf("  [M1 closure] OVERRIDDEN by drift=%.1f mm --"
                                 " loop will NOT close on %.0f RF periods\n",g_drift*1e3,g_mrf);
                          M1_GAP=g_drift;
                      } else if(M1_GAP<=0.0){
                          printf("  *** derived drift is negative: no closure at mrf=%.0f,"
                                 " step=%.2f deg. Lower the step or raise mrf. ***\n",g_mrf,M1_STEP);
                          return 1;
                      }
                      /* ---- m1close=1: close M1 on its REAL transit, like M2..M9 ----
                       * Budget from THIS run's pass-1 timing (measured t2a) plus the
                       * estimated pass-2 entry-to-centre time; then iterate the drift until
                       * the reference's transit through the M1 map fills it. The orbit walks
                       * ~1.5 mm inside the same pole (well within the map's tolerance). */
                      if(g_m1close && g_drift<0.0 && g_have_map && n_ex>0){
                          double tx=0; for(int i=0;i<n_ex;i++) tx+=hex[i].t_cross; tx/=n_ex;
                          const double t2a=tx-t_mid1, dW=s2.meanE-T0*1e-3;
                          const double bcav=(h.p.b_cavity>0.0)?h.p.b_cavity:1.00;
                          const double t1b=t1b_estimate(s2.meanE,dW,bcav,M1_BOUT);
                          const double ext_r=g_mrf*RF_PERIOD-(t2a+t1b);
                          double d=M1_GAP, tr=-1.0, bend=0.0; int it;
                          for(it=0;it<8;it++){
                              MagnetParams mt_; memset(&mt_,0,sizeof(mt_));
                              mt_.theta=th; mt_.rho=(M1_BOUT+d)*tan(0.5*sr); mt_.drift=d;
                              mt_.Nrf=1; mt_.zgap=G_PIPE; mt_.rap=G_PIPE; mt_.map_slot=MAP_SLOT_M1;
                              tr=magnet_field_ref_transit(&mt_,s2.meanE,&bend);
                              if(tr<0.0 || fabs(tr-ext_r)<0.5e-12) break;
                              d-=(tr-ext_r)*v1/(2.0+kap);
                              if(d<=0.0) break;
                          }
                          if(tr<0.0||d<=0.0){
                              printf("  *** M1 real-transit closure failed (d=%.1f mm) -- keeping analytic ***\n",d*1e3);
                          } else {
                              printf("  [M1 closure] t2a %.4f ns measured, t1b %.4f ns est. | budget %.4f ns\n",
                                     t2a*1e9,t1b*1e9,ext_r*1e9);
                              printf("  [M1 closure] analytic drift %.2f mm -> REAL-TRANSIT drift %.2f mm (%d iter) | "
                                     "rho %.2f mm | transit %.4f ns | bend %.2f deg\n",
                                     M1_GAP*1e3,d*1e3,it,(M1_BOUT+d)*tan(0.5*sr)*1e3,tr*1e9,bend);
                              M1_GAP_AN=M1_GAP; M1_GAP=d;
                          }
                      }
                    }
                    MagnetParams m1; memset(&m1,0,sizeof(m1));
                    m1.theta = (180.0+M1_STEP)*PI/180.0;
                    m1.rho   = (M1_BOUT+M1_GAP)*tan(0.5*M1_STEP*PI/180.0);
                    m1.drift = M1_GAP;
                    m1.edge  = g_edge_deg*PI/180.0;
                    m1.ext_path = 2.0*m1.drift + m1.rho*m1.theta;
                    m1.KE_design = s2.meanE;                       // measured pass-1 exit
                    { double E=s2.meanE*1e3+rest_mE;
                      double pc=sqrt(E*E-rest_mE*rest_mE);          // eV
                      m1.p_design = pc*e_chg/vel_c;
                      m1.B_field  = m1.p_design/(e_chg*m1.rho); }
                    m1.Nrf = 1;
                    m1.zgap = G_PIPE; m1.rap = G_PIPE; m1.map_slot = MAP_SLOT_M1;
                    if(g_mload[0]){
                        mfreeze_take(0,&m1); M1_GAP=m1.drift;
                        printf("  [mfreeze] M1 loaded: drift %.2f mm, rho %.2f mm, trim at %.1f keV "
                               "(beam arriving at %.1f keV)\n",m1.drift*1e3,m1.rho*1e3,m1.KE_design,s2.meanE);
                    }
                    if(g_msave[0]){                    /* save the energy the field is trimmed at */
                        MagnetParams ms=m1;
                        if(!g_mload[0] && n_ex>0){ double ek=0; for(int i=0;i<n_ex;i++) ek+=hex[i].KE_keV; ms.KE_design=ek/n_ex; }
                        mfreeze_store(0,ms);
                    }
                    MagnetParams mags[10]; memset(mags,0,sizeof(mags)); mags[0]=m1;
                    printf("\n=== M1 (%s) ===\n", g_have_map
                           ? "FIELD MAP, real fringe" : "analytic hard-edge sector dipole");
                    printf("  gap %.1f mm | rho %.1f mm | bend %.2f deg | edge %.1f deg | ext path %.1f mm | B %.0f G\n",
                           m1.drift*1e3,m1.rho*1e3,m1.theta*180.0/PI,g_edge_deg,m1.ext_path*1e3,m1.B_field*1e4);
                    if(g_have_map && g_edge_deg!=0.0)
                        printf("  *** edge=%.1f IGNORED: the pole-face angle is baked into the"
                               " field map. Regenerate the map to change it. ***\n", g_edge_deg);
                    printf("  captured %d exit records (pass-1 exit count %d)\n",n_ex,s2.n_exit);
                    BeamStats bs1; memset(&bs1,0,sizeof(bs1));
                    BeamStats bs2; memset(&bs2,0,sizeof(bs2));
                    print_beam_sigma("M1_ENTRANCE",hex.data(),n_ex,&bs1);
                    if(n_ex>0){
                        std::vector<StagedParticle> hst(n_ex);
                        double mt=0, sr=0;
                        int nst = g_have_map
                                ? magnet_field_apply(0,&m1,hex.data(),n_ex,hst.data(),&mt,&sr)
                                : magnet_apply      (0,&m1,hex.data(),n_ex,hst.data(),&mt,&sr);
                        print_staged_sigma("M1_EXIT",hst.data(),nst);
                        double tmin=hst[0].t_inj,tmax=hst[0].t_inj,tsum=0;
                        for(int i=0;i<nst;i++){ double t=hst[i].t_inj;
                            if(t<tmin)tmin=t; if(t>tmax)tmax=t; tsum+=t; }
                        printf("  mean transit %.3f ns | arrival spread %.3f ns = %.1f deg RF | phase smear %.4f Trf\n",
                               mt*1e9,(tmax-tmin)*1e9,(tmax-tmin)/RF_PERIOD*360.0,sr);
                        printf("  centroid re-entry at t = %.3f ns  (RF phase %.1f deg)\n",
                               tsum/nst*1e9, fmod(RF_OMEGA*(tsum/nst),2.0*PI)*180.0/PI);
                        // mean pass-1 exit-plane crossing time, from the records
                        double t_ex1=0; for(int i=0;i<n_ex;i++) t_ex1+=hex[i].t_cross;
                        t_ex1/=n_ex;
                        double t_mid2=-1.0;
                        std::vector<ExitRecord> hex2(nst); int n_ex2=0;
                        {   /* pass 2 along its own crossing line */
                            CavityHandle h2=h;
                            if(passrot_on(h)) h2.p.phi_rot=pass_azimuth_rad(2);
                            printf("  [pass2] crossing azimuth %.0f deg\n",h2.p.phi_rot*180.0/PI);
                            run_pass2(h2,SB,SD,hst.data(),nst,g_sc,g_solve,1,&t_mid2,
                                      hex2.data(),&n_ex2,2,g_dump[0]?1:0);
                        }
                        /* ---- M2 ENTRANCE BEAM ----------------------------------
                         * What the SECOND recirculation magnet actually receives.
                         * This has never been measured: the pole gap of 60 mm was
                         * sized for M1's beam (z_rms 9.85 mm). M2 sees a 1.9 MeV
                         * beam, so adiabatic damping alone predicts
                         * sqrt(bg2/bg1) = sqrt(4.61/2.68) = 1.31x smaller.
                         * QUANTILES, not just rms: the aperture is set by the tail.
                         * The binding vertical aperture is the 50 mm ID PIPE
                         * (+-25 mm, = MT_ZGAP), not the 60 mm pole gap (+-30). */
                        if(n_ex2>0){
                            double my=0,mz=0,myp=0,mzp=0,mE=0;
                            for(int i=0;i<n_ex2;i++){ my+=hex2[i].y; mz+=hex2[i].z;
                                myp+=hex2[i].yp; mzp+=hex2[i].zp; mE+=hex2[i].KE_keV; }
                            my/=n_ex2; mz/=n_ex2; myp/=n_ex2; mzp/=n_ex2; mE/=n_ex2;
                            double sy=0,sz=0,syp=0,szp=0,syyp=0,szzp=0,sE=0;
                            for(int i=0;i<n_ex2;i++){
                                double dy=hex2[i].y-my,    dz=hex2[i].z-mz;
                                double dyp=hex2[i].yp-myp, dzp=hex2[i].zp-mzp;
                                double dE=hex2[i].KE_keV-mE;
                                sy+=dy*dy; sz+=dz*dz; syp+=dyp*dyp; szp+=dzp*dzp;
                                syyp+=dy*dyp; szzp+=dz*dzp; sE+=dE*dE; }
                            sy/=n_ex2; sz/=n_ex2; syp/=n_ex2; szp/=n_ex2;
                            syyp/=n_ex2; szzp/=n_ex2; sE/=n_ex2;
                            std::vector<double> az(n_ex2), ay(n_ex2);
                            for(int i=0;i<n_ex2;i++){ az[i]=fabs(hex2[i].z); ay[i]=fabs(hex2[i].y); }
                            std::sort(az.begin(),az.end()); std::sort(ay.begin(),ay.end());
                            /* NO LAMBDAS: magnet_field.h documents an nvcc
                             * miscompile of nested lambdas under --fmad=false.
                             * Plain index arithmetic instead. */
                            int i90=(int)(0.90*(n_ex2-1)), i95=(int)(0.95*(n_ex2-1));
                            int i99=(int)(0.99*(n_ex2-1)), imx=n_ex2-1;
                            double gg=1.0+mE*1e3/rest_mE, bg=gg*sqrt(1.0-1.0/(gg*gg));
                            printf("\n  === M2 ENTRANCE BEAM (pass-2 exit plane x=%.3f, N=%d) ===\n",
                                   g_xexit,n_ex2);
                            printf("    E = %.0f +- %.0f keV   beta*gamma = %.3f\n",mE,sqrt(sE),bg);
                            printf("    <y>=%.2f <z>=%.2f mm   <yp>=%.2f <zp>=%.2f mrad\n",
                                   my*1e3,mz*1e3,myp*1e3,mzp*1e3);
                            printf("    y_rms=%.2f z_rms=%.2f mm   yp_rms=%.2f zp_rms=%.2f mrad\n",
                                   sqrt(sy)*1e3,sqrt(sz)*1e3,sqrt(syp)*1e3,sqrt(szp)*1e3);
                            printf("    e_y=%.2f e_z=%.2f mm.mrad (geometric)  e_z,n=%.2f mm.mrad\n",
                                   sqrt(fmax(0.0,sy*syp-syyp*syyp))*1e6,
                                   sqrt(fmax(0.0,sz*szp-szzp*szzp))*1e6,
                                   bg*sqrt(fmax(0.0,sz*szp-szzp*szzp))*1e6);
                            printf("    |z| quantiles [mm]: 90%%=%.1f  95%%=%.1f  99%%=%.1f  max=%.1f\n",
                                   az[i90]*1e3,az[i95]*1e3,az[i99]*1e3,az[imx]*1e3);
                            printf("    |y| quantiles [mm]: 90%%=%.1f  95%%=%.1f  99%%=%.1f  max=%.1f\n",
                                   ay[i90]*1e3,ay[i95]*1e3,ay[i99]*1e3,ay[imx]*1e3);
                            printf("    -> M1 for comparison: z_rms 9.85, y_rms 3.78 mm,"
                                   " pipe half-gap 25 mm\n");
                            print_beam_sigma("M2_ENTRANCE",hex2.data(),n_ex2,&bs2);
                        } else printf("\n  [!] no pass-2 exit records captured\n");
                        printf("\n  === SYNCHRONICITY (measured, bunch centroid) ===\n");
                        printf("    t_mid(pass1)  = %.4f ns   (cavity-centre plane x=%.3f)\n",t_mid1*1e9,g_xcav);
                        printf("    t_exit(pass1) = %.4f ns   (exit plane x=%.3f)\n",t_ex1*1e9,g_xexit);
                        printf("    t_mid(pass2)  = %.4f ns\n",t_mid2*1e9);
                        printf("    t2a  = t_exit(1) - t_mid(1)      = %.4f ns\n",(t_ex1-t_mid1)*1e9);
                        printf("    t1b  = t_mid(2)  - t_reentry     = %.4f ns\n",(t_mid2-tsum/nst)*1e9);
                        printf("    t2a + t1b = %.4f ns   vs T_rf = %.4f ns  -> %.4f Trf\n",
                               (t_ex1-t_mid1+t_mid2-tsum/nst)*1e9, RF_PERIOD*1e9,
                               (t_ex1-t_mid1+t_mid2-tsum/nst)/RF_PERIOD);
                        printf("    centre-to-centre (1->2) = %.4f ns = %.4f Trf\n",
                               (t_mid2-t_mid1)*1e9,(t_mid2-t_mid1)/RF_PERIOD);
                        /* ---- passes 3..npass: only when asked for (npass>2) ---- */
                        if(g_npass>2 && g_have_map2 && n_ex2>0){
                            RecircRow r1; memset(&r1,0,sizeof(r1));
                            r1.mag=1; r1.E_in=s2.meanE; r1.d_an=(M1_GAP_AN>0.0)?M1_GAP_AN:M1_GAP; r1.d=M1_GAP; r1.rho=m1.rho;
                            r1.surv=(n_ex>0)?(double)nst/n_ex:0.0; r1.E_out=bs2.E;
                            r1.trans=(nst>0)?(double)n_ex2/nst:0.0; r1.cum=(double)n_ex2/s2.n_inj;
                            r1.c2c=(t_mid2-t_mid1)/RF_PERIOD; r1.slip=(r1.c2c-g_mrf)*360.0;
                            r1.ph=0; r1.analytic=(M1_GAP_AN>0.0)?0:1; r1.in=bs1;
                            run_recirculation(h,SB,SD,mags,hex2,n_ex2,t_mid2,s2.meanE,s2.n_inj,
                                              n_ex,s2.meanE,r1,bs2);
                        }
                    } else printf("  [!] no exit records captured -- nothing to stage\n");
                }
                if(fp){
                    fprintf(fp,"%.2f 1 %.3f %.3f %.0f  %.2f %.1f %.1f %.2f  %.2f %.2f %.2f %.2f %.2f %.2f\n",
                        g_lsol,g_xcav,g_xgun,NIv,
                        100.0*s2.trans,s2.meanE,s2.rmsE,s2.bore_rms_mm,
                        100.0*s2.n_pipe/s2.n_inj,100.0*s2.n_entry/s2.n_inj,100.0*s2.n_bore/s2.n_inj,
                        100.0*s2.n_exithole/s2.n_inj,100.0*s2.n_oth/s2.n_inj,100.0*s2.n_refl/s2.n_inj);
                    fflush(fp);
                }
            }
        }
        if(fp){ fclose(fp); printf("results written to scan_results.txt\n"); }
    }
    else run_shot(h,SB,SD,g_ni,g_ninj,g_sc,g_solve,sigv,1);

    cavity_field_free(&h); cudaFree(SB); cudaFree(SD);
    printf("done.\n");
    return 0;
}
