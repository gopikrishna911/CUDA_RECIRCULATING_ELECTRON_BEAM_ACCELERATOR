#ifndef BORIS_PUSH_H
#define BORIS_PUSH_H
/*=============================================================================
 * boris_push.h -- relativistic Boris pusher, pure magnetic form (E = 0).
 * State: position (m) and u = gamma*v (m/s, "proper velocity"); gamma recovered
 * as gamma = sqrt(1 + |u|^2/c^2). Electron charge (q/m = -e_over_m).
 *
 * This is the reference algorithm for the merged integrator: host-testable here,
 * and portable to the GPU by `#define PUSH_FN __device__` before including.
 * `relativistic=false` drops the 1/gamma in the rotation -> classical Boris,
 * used only to quantify the relativistic focal shift.
 *
 * The Boris rotation is an exact rotation, so |u| (hence gamma, hence |v| and
 * kinetic energy) is conserved to machine precision in a pure B field. That
 * invariant is the primary correctness test (test_boris_focus.cpp, Test A).
 *===========================================================================*/
#include <math.h>
#include "constants.h"
#ifndef PUSH_FN
#define PUSH_FN
#endif

PUSH_FN inline double boris_gamma(double ux, double uy, double uz) {
    return sqrt(1.0 + (ux*ux + uy*uy + uz*uz) / (vel_c * vel_c));
}

/* One Boris step in a pure B field. B in Tesla, dt_ in s. Advances (x,y,z) and
 * (ux,uy,uz) in place. Field is evaluated by the caller at the current position
 * and passed in (keeps this function field-agnostic and trivially testable). */
PUSH_FN inline void boris_step_B(double* x,  double* y,  double* z,
                                 double* ux, double* uy, double* uz,
                                 double Bx, double By, double Bz,
                                 double dt_, bool relativistic) {
    double g = relativistic ? boris_gamma(*ux, *uy, *uz) : 1.0;

    // half-rotation vector t = (q/m)(dt/2)/gamma * B ; electron q/m = -e_over_m
    double f  = (-e_over_m) * (0.5 * dt_) / g;
    double tx = f * Bx, ty = f * By, tz = f * Bz;

    // u' = u + u x t
    double upx = *ux + ((*uy)*tz - (*uz)*ty);
    double upy = *uy + ((*uz)*tx - (*ux)*tz);
    double upz = *uz + ((*ux)*ty - (*uy)*tx);

    // s = 2 t / (1 + |t|^2)
    double t2 = tx*tx + ty*ty + tz*tz;
    double sx = 2.0*tx/(1.0+t2), sy = 2.0*ty/(1.0+t2), sz = 2.0*tz/(1.0+t2);

    // u+ = u + u' x s   (exact rotation: |u| preserved)
    *ux += (upy*sz - upz*sy);
    *uy += (upz*sx - upx*sz);
    *uz += (upx*sy - upy*sx);

    // drift: advance position with the updated velocity v = u/gamma
    double g2 = relativistic ? boris_gamma(*ux, *uy, *uz) : 1.0;
    *x += (*ux / g2) * dt_;
    *y += (*uy / g2) * dt_;
    *z += (*uz / g2) * dt_;
}

/* Full E+B Boris step (standard split: half electric impulse, magnetic rotation
 * using gamma from the half-updated momentum, half electric impulse, then drift).
 * E in V/m, B in Tesla. With E = 0 this reduces EXACTLY to boris_step_B. This is
 * the form Stage-A/B use: E = space-charge (+ cavity) field, B = solenoid (+ cavity).
 * Electron q/m = -e_over_m. */
PUSH_FN inline void boris_step_EB(double* x,  double* y,  double* z,
                                  double* ux, double* uy, double* uz,
                                  double Ex, double Ey, double Ez,
                                  double Bx, double By, double Bz,
                                  double dt_, bool relativistic) {
    const double qm = -e_over_m;      // electron
    const double h  = qm * 0.5 * dt_; // half-impulse coefficient

    // 1) half electric impulse:  u- = u + h E
    double umx = *ux + h*Ex, umy = *uy + h*Ey, umz = *uz + h*Ez;

    // 2) magnetic rotation about B, gamma from u- (standard Boris choice)
    double g = relativistic ? boris_gamma(umx, umy, umz) : 1.0;
    double f = h / g;
    double tx = f*Bx, ty = f*By, tz = f*Bz;
    double upx = umx + (umy*tz - umz*ty);
    double upy = umy + (umz*tx - umx*tz);
    double upz = umz + (umx*ty - umy*tx);
    double t2 = tx*tx + ty*ty + tz*tz;
    double sx = 2.0*tx/(1.0+t2), sy = 2.0*ty/(1.0+t2), sz = 2.0*tz/(1.0+t2);
    double ummx = umx + (upy*sz - upz*sy);
    double ummy = umy + (upz*sx - upx*sz);
    double ummz = umz + (upx*sy - upy*sx);

    // 3) second half electric impulse:  u+ = u-- + h E
    *ux = ummx + h*Ex; *uy = ummy + h*Ey; *uz = ummz + h*Ez;

    // 4) drift with the updated velocity v = u/gamma
    double g2 = relativistic ? boris_gamma(*ux, *uy, *uz) : 1.0;
    *x += (*ux / g2) * dt_;
    *y += (*uy / g2) * dt_;
    *z += (*uz / g2) * dt_;
}

#endif /* BORIS_PUSH_H */
