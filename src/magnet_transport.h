// magnet_transport.h -- transport a beam through a real magnet field map by
// B-only (energy-conserving) relativistic Boris integration, extracting each
// particle's transverse deviation relative to a co-tracked reference particle.
//
// Features for the tracker drop-in:
//   * field scaling (bscale): the same map serves every pass; bscale sets the
//     per-pass excitation (= per-pass energy scaling + orbit-closure trim).
//   * launch point (x_entrance): launch on the approach orbit at x=-drift.
//   * two-threshold exit gate (Bbody/Bfree): robust for a real soft fringe.
//   * optional auto-trim: init_folded(...,theta_target>0) scales the field so
//     the reference bends exactly theta_target (one-shot, linear in field).
//   * map placement (rmap): a map solved with its reference orbit (sleeve axis)
//     on radius rmap serves a magnet whose design orbit has radius rho -- see
//     sampleB. rmap<=0 leaves the lookup exactly as before.
#ifndef MAGNET_TRANSPORT_H
#define MAGNET_TRANSPORT_H
#include <cmath>
#include <cstdio>
#include "magnet_field.h"

namespace mt {
    constexpr double C   = 2.99792458e8;
    constexpr double QE  = 1.602176634e-19;
    constexpr double ME  = 9.1093837015e-31;
    constexpr double MC2 = 510998.95;        // eV
    constexpr double Q   = -QE;              // electron
    constexpr double BBODY_DEF = 5.0e-3;     // 50 G  -> "in the body"
    constexpr double BFREE_DEF = 5.0e-4;     // 5 G   -> "field-free"
    // EXIT PLANE AT THE WALL (tracker switch mexit=1; default 0 = the original convention).
    // Original: the exit plane is drift_after past the point where the reference's field
    // falls below Bfree, i.e. ~36 mm (the fringe) farther than the cavity wall, while the
    // entrance starts at the wall (x = -drift). With 1: the plane moves back along the
    // reference's exit line to where that line meets the wall plane, drift_after past the
    // hard-edge exit face along the design exit direction -- the mirror of the entrance --
    // and an entrance clamped to the map edge gets its missing straight drift back.
    inline int g_exit_wall = 0;
}

struct Vec3 { double x,y,z; };
static inline Vec3 v3(double a,double b,double c){ return Vec3{a,b,c}; }
static inline Vec3 add(Vec3 a,Vec3 b){ return Vec3{a.x+b.x,a.y+b.y,a.z+b.z}; }
static inline Vec3 sub(Vec3 a,Vec3 b){ return Vec3{a.x-b.x,a.y-b.y,a.z-b.z}; }
static inline Vec3 scal(Vec3 a,double s){ return Vec3{a.x*s,a.y*s,a.z*s}; }
static inline double dot(Vec3 a,Vec3 b){ return a.x*b.x+a.y*b.y+a.z*b.z; }
static inline Vec3 cross(Vec3 a,Vec3 b){ return Vec3{a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
static inline double norm(Vec3 a){ return std::sqrt(dot(a,a)); }
static inline Vec3 unit(Vec3 a){ double n=norm(a); return Vec3{a.x/n,a.y/n,a.z/n}; }

static inline double gamma_from_KE(double KE_eV){ return 1.0 + KE_eV/mt::MC2; }
static inline double beta_from_gamma(double g){ return std::sqrt(1.0-1.0/(g*g)); }

// MAP PLACEMENT. The local frame has its origin at the entrance on the design
// orbit, and the design arc is the circle of radius rho about (0,rho). A map
// converted with --origin rmap has ITS reference arc -- the sleeve axis -- on
// the circle of radius rmap about (0,rmap). Looking the beam-frame point up at
//     (s*x, rmap + s*(y-rho), z),   s = rmap/rho,
// maps the design arc onto the sleeve arc at EVERY angle (entrance, body, exit)
// and the entrance drift onto the map's entrance drift: each beam runs down its
// own sleeve axis, as in the machine, instead of starting on it and walking off
// by (rmap-rho)*(1-cos theta) at the exit. It is an in-plane similarity, so
// pole-face angles are preserved; z is not scaled, so the gap and the vertical
// field shape are untouched. Here |s-1| < 1 %, so the in-plane stretch -- and the
// div B ~ (s-1)*dB/ds it implies in the fringe -- is negligible.
// rmap<=0 (or rho<=0): identity, i.e. the lookup used before this existed.
static inline bool sampleB(const MagnetField& mf, Vec3 p, double bscale, Vec3& B,
                           double rho=0.0, double rmap=0.0){
    if (rmap>0.0 && rho>0.0){ const double s=rmap/rho; p=v3(s*p.x, rmap+s*(p.y-rho), p.z); }
    double bx,by,bz; bool in=magnet_B_at(mf,p.x,p.y,p.z,bx,by,bz);
    B=v3(bx*bscale,by*bscale,bz*bscale); return in;
}

struct PushResult { Vec3 pos; Vec3 vel; double t; double lost; bool ok; double zmax; };

static inline PushResult push_through(const MagnetField& mf, Vec3 pos, Vec3 vel,
                                      double KE_eV, Vec3 ept, Vec3 en, double dt,
                                      double bscale, double zgap, double bend_cap,
                                      double bend_min=0.0,
                                      double rho=0.0, double rap=0.0,
                                      double Bbody=mt::BBODY_DEF, double Bfree=mt::BFREE_DEF,
                                      int nmax=200000, double rmap=0.0) {
    // Exit-plane detection is PURE GEOMETRY -- it must not depend on a field
    // threshold. (An earlier version only tested while |B|<Bfree; with a real
    // MuMetal-shielded drift sitting at ~10 G the gate switched off exactly
    // where the crossing happens and the particle sailed metres past the plane.)
    //
    // For a >180 deg bend the launch point is already on the FAR side of the
    // infinite exit plane (f>0). So: once the particle has been in the body and
    // f has gone negative ("behind" the plane), the next f<0 -> f>=0 sign change
    // is the true, unique exit crossing. fr is then always in [0,1]: no
    // extrapolation, no field threshold, no arming flag.
    // THRESHOLDS SCALE WITH THE FIELD. Bbody/Bfree are defined in MAP units: the
    // field is scaled by bscale, so compare against Bbody*bscale. M2..M9 share one
    // map scaled 1.1x -> 4.1x; with absolute thresholds, "inside the magnet" grew
    // with excitation -- by M7 (x3.4) the exit tail crossed 50 G ~90 mm into the
    // drift, the arc aperture check fired there and killed the reference itself.
    // The fringe SHAPE relative to Brho is excitation-independent, so the region
    // classed as magnet must be too.  M1 (bscale ~1.000) is unaffected.
    { const double s_=(bscale>0.0)?bscale:1.0; Bbody*=s_; Bfree*=s_; }
    double gam=gamma_from_KE(KE_eV);
    Vec3 prev=pos, pvel=vel; bool been_body=false, behind=false; double lost=0.0;
    double t=0.0, tprev=0.0, bend=0.0, zmax=0.0;
    for (int s=0;s<nmax;++s){
        Vec3 B; sampleB(mf,pos,bscale,B,rho,rmap);
        double Bm=norm(B);
        if (Bm>Bbody) been_body=true;
        Vec3 ov=vel;
        Vec3 tv=scal(B, mt::Q*dt/(2.0*mt::ME*gam));
        Vec3 sv=scal(tv, 2.0/(1.0+dot(tv,tv)));
        Vec3 vp=add(vel,cross(vel,tv)); pvel=vel; vel=add(vel,cross(vp,sv));
        bend+=std::atan2(ov.x*vel.y-ov.y*vel.x, ov.x*vel.x+ov.y*vel.y);
        prev=pos; tprev=t; pos=add(pos,scal(vel,dt)); t+=dt;
        if (std::fabs(pos.z)>zmax) zmax=std::fabs(pos.z);
        if (std::fabs(pos.z)>zgap) { lost=1.0; break; }   // hit the pole face
        // Radial (horizontal) aperture: inside the magnet the design orbit is the
        // arc of radius rho about (0,rho); a particle straying > rap from it is
        // scraping the pole. Gate on the INSTANTANEOUS field (Bm>Bbody), NOT on
        // the latched been_body: in the drifts the beam travels straight and so
        // legitimately leaves the arc radius -- a latched check scrapes even the
        // reference particle.
        if (rap>0.0 && Bm>Bbody){
            double rr=std::sqrt(pos.x*pos.x+(pos.y-rho)*(pos.y-rho));
            // ROUND pipe: the aperture is a circle of radius rap about the orbit,
            // not the square |u|<rap, |z|<rap it used to be. The field maps are
            // masked round (r > 25 mm zeroed), so a square wall left corners --
            // e.g. u = z = 18 mm, r = 25.5 -- where the tracker kept a particle
            // alive inside zeroed field.
            if (std::hypot(rr-rho,pos.z)>rap) { lost=3.0; break; }
        }
        // DRIFT APERTURE. The arc check above only runs where the field exceeds
        // Bbody, because in the straight drifts distance-from-the-ARC is the wrong
        // measure (it would scrape the reference itself). Until this was added,
        // nothing was checked horizontally in the drifts at all: a particle leaving
        // the pipe sideways there was never lost, and flew on through the sleeve
        // region picking up whatever the map held past 25 mm. In the drifts the
        // right measure is distance from the straight DESIGN LINE:
        //   entrance drift -- the line y = 0 (the reference launches along +x);
        //   exit drift     -- the line through ept along en (the reference's exit).
        // Counted as a radial loss (lost=3), same channel as the body check.
        if (rap>0.0 && Bm<=Bbody){
            double d;
            if (!been_body) d=std::fabs(pos.y);
            else { Vec3 np=v3(-en.y,en.x,0.0); d=std::fabs(dot(sub(pos,ept),np)); }
            if (std::hypot(d,pos.z)>rap) { lost=3.0; break; }   // round pipe, as above
        }
        if (std::fabs(bend)>bend_cap) { lost=2.0; break; }
        // Only look for the exit once MOST of the bend is done. Without this the
        // infinite exit plane can be grazed mid-arc (the trajectory runs nearly
        // parallel to it), the crossing fires at ~90 deg from en, and vl->0 makes
        // y_out/yp_out diverge -- a coordinate singularity, not physics. It shows
        // up as a band in delta where y and yp blow up together and then snap back.
        if (been_body && std::fabs(bend)>=bend_min){
            double f0=dot(sub(prev,ept),en);
            double f1=dot(sub(pos ,ept),en);
            if (!behind){ if (f1<0.0) behind=true; }
            else if (f0<0.0 && f1>=0.0){
                double fr=(f1!=f0)? (-f0/(f1-f0)) : 0.0;
                if(fr<0.0)fr=0.0; if(fr>1.0)fr=1.0;
                Vec3 xc=add(prev,scal(sub(pos,prev),fr));
                Vec3 vc=add(pvel,scal(sub(vel,pvel),fr));
                double tc=tprev+fr*(t-tprev);
                return PushResult{xc,vc,tc,lost,true,zmax};
            }
        }
    }
    return PushResult{pos,vel,t,lost,false,zmax};   // never exited
}

struct RefResult { Vec3 pos, vel; double t; double bend_rad; bool ok; };

// Integrate Bz along the FIXED design path (approach drift + rho*theta arc +
// exit drift) at a given bscale. Path-independent -> sets the field scale so the
// design orbit bends exactly theta, with no trajectory feedback (which is what
// made the naive re-bend trim diverge on a real fringed field).
static inline double design_Bdl(const MagnetField& mf, double rho, double theta,
                                double x_entrance, double drift_after,
                                double bscale, double dl, double rmap=0.0){
    double integ=0.0; Vec3 B;
    double Lap=(x_entrance<0.0)?(-x_entrance):0.0;
    int nap=(int)(Lap/dl)+1;
    for(int i=0;i<nap;i++){ double x=x_entrance+(i+0.5)*Lap/nap;
        sampleB(mf,v3(x,0,0),bscale,B,rho,rmap); integ+=B.z*(Lap/nap); }
    int na=(int)(rho*theta/dl)+1;
    for(int i=0;i<na;i++){ double a=(i+0.5)*theta/na;
        sampleB(mf,v3(rho*std::sin(a),rho*(1-std::cos(a)),0),bscale,B,rho,rmap); integ+=B.z*(rho*theta/na); }
    Vec3 ex=v3(rho*std::sin(theta),rho*(1-std::cos(theta)),0), ed=v3(std::cos(theta),std::sin(theta),0);
    int ne=(int)(drift_after/dl)+1;
    for(int i=0;i<ne;i++){ sampleB(mf,add(ex,scal(ed,(i+0.5)*drift_after/ne)),bscale,B,rho,rmap);
        integ+=B.z*(drift_after/ne); }
    return integ;   // signed  T*m
}

// Reference push capped at accumulated bend = theta_cap (interpolated), then a
// straight field-free drift of drift_after to place the exit plane clear of the
// field. No dependence on the field vanishing.
static inline RefResult push_reference(const MagnetField& mf, double KE_eV,
                                       double x_entrance, double drift_after, double dt,
                                       double bscale, double zgap, double theta_cap,
                                       double Bbody=mt::BBODY_DEF, double Bfree=mt::BFREE_DEF,
                                       int nmax=4000000, double rho=0.0, double rmap=0.0){
    // THRESHOLDS SCALE WITH THE FIELD. Bbody/Bfree are defined in MAP units: the
    // field is scaled by bscale, so compare against Bbody*bscale. M2..M9 share one
    // map scaled 1.1x -> 4.1x; with absolute thresholds, "inside the magnet" grew
    // with excitation -- by M7 (x3.4) the exit tail crossed 50 G ~90 mm into the
    // drift, the arc aperture check fired there and killed the reference itself.
    // The fringe SHAPE relative to Brho is excitation-independent, so the region
    // classed as magnet must be too.  M1 (bscale ~1.000) is unaffected.
    { const double s_=(bscale>0.0)?bscale:1.0; Bbody*=s_; Bfree*=s_; }
    double gam=gamma_from_KE(KE_eV), b=beta_from_gamma(gam), v=b*mt::C;
    Vec3 pos=v3(x_entrance,0,0), vel=v3(v,0,0);
    double t=0.0, bend=0.0; bool been_body=false, stopped=false;
    double backstop=1.25*theta_cap;                 // runaway guard
    for (int st=0; st<nmax; ++st){
        Vec3 B; bool in=sampleB(mf,pos,bscale,B,rho,rmap); double Bm=norm(B);
        if (Bm>Bbody) been_body=true;
        Vec3 ov=vel;
        Vec3 tv=scal(B, mt::Q*dt/(2.0*mt::ME*gam));
        Vec3 sv=scal(tv,2.0/(1.0+dot(tv,tv)));
        Vec3 vp=add(vel,cross(vel,tv)); vel=add(vel,cross(vp,sv));
        bend+=std::atan2(ov.x*vel.y-ov.y*vel.x, ov.x*vel.x+ov.y*vel.y);
        pos=add(pos,scal(vel,dt)); t+=dt;
        bool free_now=(Bm<Bfree)||(!in);
        if (been_body && free_now){ stopped=true; break; }   // natural field exit
        if (std::fabs(bend)>=backstop) break;                // runaway backstop
    }
    if (drift_after>0.0){ pos=add(pos,scal(unit(vel),drift_after)); t+=drift_after/v; }
    return RefResult{pos,vel,t,std::fabs(bend), stopped};
}

struct MagnetTransport {
    const MagnetField* mf;
    double KE_ref_eV, dt, bscale, x_entrance, drift_after, zgap;
    double rho_ref=0.0, rap=0.0;   // design radius + radial aperture [m]
    double rmap=0.0;               // map reference-orbit radius [m]; 0 = no placement
    double pre_gap=0.0;            // mexit=1: straight drift before x_entrance (map-edge clamp) [m]
    double exit_shift=0.0;         // mexit=1: how far the exit plane moved back [m]
    Vec3 ept, en, uy, uz;
    double ref_ylab, ref_zlab, ref_yp, ref_zp, ref_t, bend_rad;

    // theta_target [rad], rho [m], Brho [T*m] = p/|q| of the reference.
    bool init_folded(const MagnetField* field, double KE_ref, double dt_,
                     double x_entrance_, double drift_after_, double zgap_,
                     double theta_target, double rho, double Brho, double rap_=0.0,
                     double rmap_=0.0){
        mf=field; KE_ref_eV=KE_ref; dt=dt_;
        x_entrance=x_entrance_; drift_after=drift_after_; zgap=zgap_;
        rho_ref=rho; rap=rap_; rmap=rmap_;
        double dl=0.3*mf->dx;
        double Bdl1=design_Bdl(*mf,rho,theta_target,x_entrance,drift_after,1.0,dl,rmap);
        double need=Brho*theta_target;                         // T*m for theta bend
        bscale=(std::fabs(Bdl1)>1e-12)?(need/std::fabs(Bdl1)):1.0;
        RefResult r=push_reference(*mf,KE_ref,x_entrance,drift_after,dt,bscale,zgap,theta_target,
                                   mt::BBODY_DEF,mt::BFREE_DEF,4000000,rho,rmap);
        if(!r.ok) return false;
        // Exit plane from the reference push.
        ept=r.pos; en=unit(r.vel);
        pre_gap=0.0; exit_shift=0.0;
        if (mt::g_exit_wall && drift_after>0.0){
            // wall plane: normal = design exit direction ed, through W = hard-edge exit point
            // + drift_after * ed. Keep the reference's exit line (ept, en) and slide ept along
            // it to that plane, so the exit-drift aperture and the frame stay on the reference.
            Vec3 ed=v3(std::cos(theta_target),std::sin(theta_target),0.0);
            Vec3 W=add(v3(rho*std::sin(theta_target),rho*(1.0-std::cos(theta_target)),0.0),scal(ed,drift_after));
            double c=dot(en,ed);
            if (c>0.5){ double s=dot(sub(W,ept),ed)/c; ept=add(ept,scal(en,s)); exit_shift=-s; }
            if (-x_entrance<drift_after) pre_gap=drift_after+x_entrance;
        }
        uy=unit(cross(v3(0,0,1),en)); uz=v3(0,0,1);
        bend_rad=r.bend_rad;
        // CRITICAL: the reference's own deviations must be measured with the SAME
        // code path the particles use (push_through, integrating to the plane) --
        // NOT from push_reference, which drifts straight over drift_after and so
        // ignores residual fringe bending. Mixing the two puts a systematic angle
        // offset on every particle. Re-push the reference through push_through.
        ref_ylab=0.0; ref_zlab=0.0; ref_yp=0.0; ref_zp=0.0;
        {
            double gr=gamma_from_KE(KE_ref), br=beta_from_gamma(gr), vr=br*mt::C;
            PushResult rr=push_through(*mf, v3(x_entrance,0,0), v3(vr,0,0), KE_ref,
                                       ept, en, dt, bscale, zgap, 1.6*bend_rad,
                                       0.75*bend_rad, rho_ref, rap,
                                       mt::BBODY_DEF, mt::BFREE_DEF, 200000, rmap);
            if(!rr.ok){
                // Diagnose rather than die: report and fall back to the
                // push_reference values (which carry the systematic offset).
                double f_end=dot(sub(rr.pos,ept),en);
                std::printf("[init_folded] WARNING: reference re-push did NOT reach the exit "
                       "plane.\n   lost=%.0f (1=gap,2=runaway,0=ran out of steps)  "
                       "end pos=(%.4f,%.4f,%.4f)\n   ept=(%.4f,%.4f)  en=(%.4f,%.4f)  "
                       "f_end=%.4f m (needs to reach >=0)  zmax=%.1f mm\n"
                       "   -> falling back to push_reference values (systematic offset remains)\n",
                       rr.lost, rr.pos.x,rr.pos.y,rr.pos.z, ept.x,ept.y, en.x,en.y,
                       f_end, rr.zmax*1e3);
                Vec3 vh0=unit(r.vel); double vl0=dot(vh0,en); Vec3 d0=sub(r.pos,ept);
                ref_ylab=dot(d0,uy); ref_zlab=dot(d0,uz);
                ref_yp=dot(vh0,uy)/vl0; ref_zp=dot(vh0,uz)/vl0;
                ref_t=r.t+pre_gap/vr;
                return true;
            }
            Vec3 vh=unit(rr.vel); double vl=dot(vh,en); Vec3 d=sub(rr.pos,ept);
            ref_ylab=dot(d,uy); ref_zlab=dot(d,uz);
            ref_yp=dot(vh,uy)/vl; ref_zp=dot(vh,uz)/vl;
            ref_t=rr.t+pre_gap/vr;      // transit measured the same way as particles
        }
        return true;
    }

    // rc: 0=staged, 1=hit pole gap, 2=runaway, 3=never crossed exit plane
    // also reports zmax (max |z| reached) and whether it crossed, independently.
    int transport(double y,double yp,double z,double zp,double KE_eV,
                   double& y_out,double& yp_out,double& z_out,double& zp_out,
                   double& transit, double* zmax_out=0, bool* crossed_out=0) const {
        double g=gamma_from_KE(KE_eV), b=beta_from_gamma(g), v=b*mt::C;
        Vec3 dir=unit(v3(1.0,yp,zp));
        Vec3 pos=v3(x_entrance,y+yp*pre_gap,z+zp*pre_gap), vel=scal(dir,v);   // pre_gap = 0 unless mexit=1
        PushResult r=push_through(*mf,pos,vel,KE_eV,ept,en,dt,bscale,zgap,1.6*bend_rad,
                                  0.75*bend_rad, rho_ref,rap,
                                  mt::BBODY_DEF, mt::BFREE_DEF, 200000, rmap);
        if (zmax_out)    *zmax_out=r.zmax;
        if (crossed_out) *crossed_out=r.ok;
        if (r.lost>2.5) return 4;      // scraped radially (bore/pole)
        if (r.lost>1.5) return 2;      // runaway
        if (r.lost>0.5) return 1;      // hit pole gap
        if (!r.ok)      return 3;      // never crossed the exit plane
        Vec3 vh=unit(r.vel); double vl=dot(vh,en);
        if (vl<0.5) return 5;          // exits >60 deg off the design direction:
                                       // cannot re-enter the cavity; also guards the
                                       // vl->0 projection singularity.
        Vec3 d=sub(r.pos,ept);
        y_out=dot(d,uy)-ref_ylab;   z_out=dot(d,uz)-ref_zlab;
        yp_out=dot(vh,uy)/vl-ref_yp; zp_out=dot(vh,uz)/vl-ref_zp;
        transit=r.t+pre_gap*std::sqrt(1.0+yp*yp+zp*zp)/v;
        return 0;
    }
};
#endif
