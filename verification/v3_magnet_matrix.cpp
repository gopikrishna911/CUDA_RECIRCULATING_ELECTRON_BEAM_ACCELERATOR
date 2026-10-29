// v3_magnet_matrix.cpp -- V3: the tracker's magnet transport against the analytic sector-and-edge matrix,
// and the transfer matrices of the real maps.
//
// Uses the tracker's own code: magnet_transport.h (MagnetTransport::init_folded / transport, the same
// calls magnet_fieldmap.cu makes) and magnet_field.h (map reader and trilinear lookup). Host only.
//
// Build (in the tracker folder):
//   g++ -O2 -std=c++17 v3_magnet_matrix.cpp -o v3_magnet_matrix
// Run:
//   ./v3_magnet_matrix synth
//       Part A. Synthetic half-plane magnets with a straight pole face at edge angle eps and a logistic
//       fringe of width lambda (so FINT*2g = lambda exactly), built on a 0.5 mm grid with the first-order
//       off-midplane components Bx, By = z dBz/dx, z dBz/dy. Two cases, M1-like and M3-M9-like, each at
//       two fringe widths. Prints the 4x4 transfer matrix and dispersion from the tracker's transport
//       (central differences of offset rays), the analytic matrix Drift-Edge-Sector-Edge-Drift with and
//       without the first-order fringe correction psi = (lambda/rho)(1+sin^2 eps)/cos eps, their
//       differences, and the symplectic error |M^T J M - J|. Exit plane as before (the analytic exit drift
//       L2 is measured to the transport's own exit plane, so the comparison holds for either plane).
//   ./v3_magnet_matrix maps final_mx.mfz m1f_e5_5c.mag 97.2 m2fine_e8_5c.mag 167.7 m3fine_e9_0c.mag 170.5
//                      [berr2 berr39 [berr1]]
//       Part B. The nine real magnets at their saved settings (the machine file: theta, rho, drift, design
//       energy), trimmed as in the frozen machine. With berr2/berr39/berr1 (e.g. 0.012 0.009 0.006, the
//       final point) the particles see the field scaled after the trim, as the tracker does. The exit plane
//       is the one the machine file was closed with ("# exit plane: mexit=1" = the cavity wall, with the
//       straight gap from the wall to the map's first grid plane drifted, as the tracker does; no line = the
//       old plane). Prints the transfer matrix, the symplectic error, the vertical and horizontal focal
//       lengths, the reference transit and bend (to check against the log), and the reference orbit's
//       distance from the design arc -- which the map placement puts on the sleeve axis -- at the entrance
//       face, mid-arc and exit face.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include "magnet_transport.h"

#ifndef MT_DT
#define MT_DT 1.5e-13   // as magnet_fieldmap.cu
#endif

typedef double M4[4][4];

static double KE_from_p(double pc_eV){ return std::sqrt(pc_eV*pc_eV + mt::MC2*mt::MC2) - mt::MC2; }
static double p_from_KE(double KE_eV){ return std::sqrt((KE_eV+mt::MC2)*(KE_eV+mt::MC2) - mt::MC2*mt::MC2); }

// ---- rays. ray_boris: the tracker's own transport (MagnetTransport::transport). ray_rk4: an independent
// fourth-order Runge-Kutta integration of the Lorentz force in the same field lookup (sampleB, with the
// map placement), from the same launch point to the same exit plane, at a step of RK_H; its deviations are
// taken relative to its own reference ray.
typedef bool (*RayFn)(const MagnetTransport&, double, double, double, double, double, double*);
static bool ray_boris(const MagnetTransport& T, double y, double yp, double z, double zp, double KE, double* out){
    double tr; return T.transport(y,yp,z,zp,KE,out[0],out[1],out[2],out[3],tr)==0;
}
static double RK_H = 5.0e-14;   // 0.05 ps (the tracker: Boris at 0.15 ps)
static Vec3 rk_acc(const MagnetTransport& T, Vec3 p, Vec3 w, double k){
    Vec3 B; sampleB(*T.mf,p,T.bscale,B,T.rho_ref,T.rmap); return scal(cross(w,B),k);
}
static bool rk4_raw(const MagnetTransport& T, double y, double yp, double z, double zp, double KE, double* out){
    double g=gamma_from_KE(KE), v=beta_from_gamma(g)*mt::C, k=mt::Q/(mt::ME*g), h=RK_H;
    Vec3 X=v3(T.x_entrance,y+yp*T.pre_gap,z+zp*T.pre_gap), V=scal(unit(v3(1.0,yp,zp)),v);   // pre_gap as transport()
    double bend=0.0; bool behind=false;
    for(int s=0;s<4000000;s++){
        Vec3 a1=rk_acc(T,X,V,k),                                     x1=V;
        Vec3 a2=rk_acc(T,add(X,scal(x1,0.5*h)),add(V,scal(a1,0.5*h)),k), x2=add(V,scal(a1,0.5*h));
        Vec3 a3=rk_acc(T,add(X,scal(x2,0.5*h)),add(V,scal(a2,0.5*h)),k), x3=add(V,scal(a2,0.5*h));
        Vec3 a4=rk_acc(T,add(X,scal(x3,h)),add(V,scal(a3,h)),k),         x4=add(V,scal(a3,h));
        Vec3 Xn=add(X,scal(add(add(x1,scal(x2,2.0)),add(scal(x3,2.0),x4)),h/6.0));
        Vec3 Vn=add(V,scal(add(add(a1,scal(a2,2.0)),add(scal(a3,2.0),a4)),h/6.0));
        bend+=std::atan2(V.x*Vn.y-V.y*Vn.x, V.x*Vn.x+V.y*Vn.y);
        if(std::fabs(bend)>1.6*T.bend_rad) return false;
        if(std::fabs(bend)>=0.75*T.bend_rad){
            double f0=dot(sub(X,T.ept),T.en), f1=dot(sub(Xn,T.ept),T.en);
            if(!behind){ if(f1<0.0) behind=true; }
            else if(f0<0.0 && f1>=0.0){
                double fr=-f0/(f1-f0); Vec3 Xc=add(X,scal(sub(Xn,X),fr)), Vc=add(V,scal(sub(Vn,V),fr));
                Vec3 vh=unit(Vc); double vl=dot(vh,T.en); Vec3 d=sub(Xc,T.ept);
                out[0]=dot(d,T.uy); out[1]=dot(vh,T.uy)/vl; out[2]=dot(d,T.uz); out[3]=dot(vh,T.uz)/vl;
                return true;
            }
        }
        X=Xn; V=Vn;
    }
    return false;
}
static bool ray_rk4(const MagnetTransport& T, double y, double yp, double z, double zp, double KE, double* out){
    double ref[4];
    if(!rk4_raw(T,0,0,0,0,T.KE_ref_eV,ref) || !rk4_raw(T,y,yp,z,zp,KE,out)) return false;
    for(int i=0;i<4;i++) out[i]-=ref[i];
    return true;
}

// ---- transfer matrix by central differences; columns y, y', z, z'; plus dispersion and the on-axis ray
static bool numeric_matrix(RayFn F, const MagnetTransport& T, double KE, double h, M4& M, double D[2], double orbit[4]){
    if(!F(T,0,0,0,0,KE,orbit)) return false;
    for (int j=0;j<4;j++){
        double ip[4]={0,0,0,0}, im[4]={0,0,0,0}; ip[j]=h; im[j]=-h;
        double op[4], om[4];
        if(!F(T,ip[0],ip[1],ip[2],ip[3],KE,op) || !F(T,im[0],im[1],im[2],im[3],KE,om)) return false;
        for (int i=0;i<4;i++) M[i][j]=(op[i]-om[i])/(2*h);
    }
    double p=p_from_KE(KE), d=1e-4, op[4], om[4];
    if(!F(T,0,0,0,0,KE_from_p(p*(1+d)),op) || !F(T,0,0,0,0,KE_from_p(p*(1-d)),om)) return false;
    D[0]=(op[0]-om[0])/(2*d); D[1]=(op[1]-om[1])/(2*d);
    return true;
}
static double maxdiff(const M4& A, const M4& B){
    double d=0; for(int i=0;i<4;i++) for(int j=0;j<4;j++) d=std::fmax(d,std::fabs(A[i][j]-B[i][j])); return d;
}

static double symplectic_error(const M4& M){
    double J[4][4]={{0,1,0,0},{-1,0,0,0},{0,0,0,1},{0,0,-1,0}}, A[4][4], S=0.0;
    for(int i=0;i<4;i++) for(int j=0;j<4;j++){ A[i][j]=0; for(int k=0;k<4;k++) A[i][j]+=J[i][k]*M[k][j]; }
    for(int i=0;i<4;i++) for(int j=0;j<4;j++){ double s=0; for(int k=0;k<4;k++) s+=M[k][i]*A[k][j];
        S=std::fmax(S,std::fabs(s-J[i][j])); }
    return S;
}

static void mul2(const double A[2][2], const double B[2][2], double C[2][2]){
    for(int i=0;i<2;i++) for(int j=0;j<2;j++) C[i][j]=A[i][0]*B[0][j]+A[i][1]*B[1][j];
}
// analytic Drift(L2) Edge Sector Edge Drift(L1). Horizontal in TRANSPORT x (outward) -- the tracker's y points
// to the bend centre at both ends, so the 2x2 block is the same and the dispersion changes sign.
static void analytic(double rho,double theta,double eps,double psi,double L1,double L2, M4& M, double D[2]){
    double Dr1[2][2]={{1,L1},{0,1}}, Dr2[2][2]={{1,L2},{0,1}};
    double Ex[2][2]={{1,0},{std::tan(eps)/rho,1}}, Ez[2][2]={{1,0},{-std::tan(eps-psi)/rho,1}};
    double Sx[2][2]={{std::cos(theta),rho*std::sin(theta)},{-std::sin(theta)/rho,std::cos(theta)}};
    double Sz[2][2]={{1,rho*theta},{0,1}};
    double t1[2][2],t2[2][2],t3[2][2],X[2][2],Z[2][2];
    mul2(Ex,Dr1,t1); mul2(Sx,t1,t2); mul2(Ex,t2,t3); mul2(Dr2,t3,X);
    mul2(Ez,Dr1,t1); mul2(Sz,t1,t2); mul2(Ez,t2,t3); mul2(Dr2,t3,Z);
    std::memset(M,0,sizeof(M4));
    for(int i=0;i<2;i++) for(int j=0;j<2;j++){ M[i][j]=X[i][j]; M[2+i][2+j]=Z[i][j]; }
    // dispersion through edge-sector-edge, then the drift
    double d0=rho*(1-std::cos(theta)), d1=std::sin(theta);
    d1+=std::tan(eps)/rho*d0;                       // exit edge acts on the dispersion
    D[0]=-(d0+L2*d1); D[1]=-d1;                    // sign: tracker y = -x
}

static void print_m(const char* lab, const M4& M, const double D[2]){
    std::printf("  %s\n", lab);
    const char* r[4]={"y ","y'","z ","z'"};
    for(int i=0;i<4;i++) std::printf("    %s  %+11.5f %+11.5f %+11.5f %+11.5f   | D %+10.5f\n", r[i],
                                     M[i][0],M[i][1],M[i][2],M[i][3], i<2?D[i]:0.0);
}

// ---- Part A: synthetic half-plane magnet
static void build_halfplane(MagnetField& mf, double rho, double theta, double lam, double B0,
                            double drift, double h){
    double eps=0.5*(theta-M_PI);
    double nx=std::cos(eps), ny=std::sin(eps);                 // inward normal of the pole face (through 0,0)
    double xlo=-(drift+0.06), xhi=rho+0.04, ylo=-0.04, yhi=2.0*rho+0.04;
    mf.dx=mf.dy=h; mf.dz=1.0e-3;
    mf.nx=(int)((xhi-xlo)/h)+1; mf.ny=(int)((yhi-ylo)/h)+1; mf.nz=9;
    mf.x0=xlo; mf.y0=ylo; mf.z0=-4.0e-3;
    size_t n=(size_t)mf.nx*mf.ny*mf.nz; mf.Bx.assign(n,0); mf.By.assign(n,0); mf.Bz.assign(n,0);
    for(int i=0;i<mf.nx;i++){ double x=xlo+i*h;
      for(int j=0;j<mf.ny;j++){ double y=ylo+j*h; double d=x*nx+y*ny;
        double F=1.0/(1.0+std::exp(-d/lam)), dF=F*(1-F)/lam, d2F=dF*(1-2*F)/lam;
        for(int k=0;k<mf.nz;k++){ double z=mf.z0+k*mf.dz; size_t id=((size_t)i*mf.ny+j)*mf.nz+k;
            mf.Bz[id]=B0*(F-0.5*z*z*d2F); mf.Bx[id]=B0*z*dF*nx; mf.By[id]=B0*z*dF*ny; } } }
}

static void part_A(){
    mt::g_exit_wall=0;                                    // Part A as published: the transport's own exit plane
    struct Case { const char* name; double rho, theta_deg, KE_keV, drift; };
    Case cs[2]={{"M1-like",0.0972,190.0,956.0,0.1074},{"M3-M9-like",0.1705,198.0,4823.0,0.0735}};
    double lams[2]={1.0e-3,2.0e-3};
    std::printf("Part A -- synthetic half-plane magnets, straight pole face, logistic fringe (FINT*2g = lambda)\n");
    for (auto& c: cs) for (double lam: lams){
        double theta=c.theta_deg*M_PI/180.0, eps=0.5*(theta-M_PI), KE=c.KE_keV*1e3;
        double Brho=p_from_KE(KE)/mt::C;
        MagnetField mf; build_halfplane(mf,c.rho,theta,lam,Brho/c.rho,c.drift,0.5e-3);
        MagnetTransport T;
        if(!T.init_folded(&mf,KE,MT_DT,-c.drift,c.drift,0.025,theta,c.rho,Brho,0.025,0.0)){
            std::printf("  %s lambda %.1f mm: reference failed\n",c.name,lam*1e3); continue; }
        // exit-side drift from the pole-face crossing of the design orbit to the exit plane
        double Ex_=c.rho*std::sin(theta), Ey_=c.rho*(1-std::cos(theta));
        double L2=(T.ept.x-Ex_)*T.en.x+(T.ept.y-Ey_)*T.en.y;
        M4 Mn, Ma, Ma0; double Dn[2], Da[2], Da0[2], orb[4];
        if(!numeric_matrix(ray_boris,T,KE,1e-4,Mn,Dn,orb)){ std::printf("  ray failed\n"); continue; }
        double psi=(lam/c.rho)*(1+std::sin(eps)*std::sin(eps))/std::cos(eps);
        analytic(c.rho,theta,eps,psi,c.drift,L2,Ma,Da);
        analytic(c.rho,theta,eps,0.0,c.drift,L2,Ma0,Da0);
        std::printf("\n %s: rho %.1f mm, bend %.0f deg, edge %.1f deg, lambda %.1f mm, KE %.0f keV | bscale %.5f, "
                    "ref bend %.3f deg, drifts %.1f / %.1f mm, psi %.3f deg\n", c.name, c.rho*1e3, c.theta_deg,
                    eps*180/M_PI, lam*1e3, c.KE_keV, T.bscale, T.bend_rad*180/M_PI, c.drift*1e3, L2*1e3, psi*180/M_PI);
        print_m("tracker transport (central differences, 0.1 mm / 0.1 mrad):",Mn,Dn);
        print_m("analytic, hard edge + first-order fringe correction:",Ma,Da);
        double dmax=0, dmax0=0;
        for(int i=0;i<4;i++) for(int j=0;j<4;j++){ dmax=std::fmax(dmax,std::fabs(Mn[i][j]-Ma[i][j]));
                                                  dmax0=std::fmax(dmax0,std::fabs(Mn[i][j]-Ma0[i][j])); }
        std::printf("    max |tracker - analytic| = %.2e with the fringe correction, %.2e without | "
                    "vertical 1/f: tracker %+.4f, analytic %+.4f m^-1 | symplectic error %.1e\n",
                    dmax, dmax0, -Mn[3][2], -Ma[3][2], symplectic_error(Mn));
        // step-size check
        MagnetTransport T2; M4 M2; double D2[2], o2[4];
        if(T2.init_folded(&mf,KE,0.5*MT_DT,-c.drift,c.drift,0.025,theta,c.rho,Brho,0.025,0.0) &&
           numeric_matrix(ray_boris,T2,KE,1e-4,M2,D2,o2)){ double dd=0; for(int i=0;i<4;i++) for(int j=0;j<4;j++)
            dd=std::fmax(dd,std::fabs(M2[i][j]-Mn[i][j]));
            std::printf("    half the Boris step changes the matrix by at most %.1e\n", dd); }
        M4 Mr; double Dr[2], orr[4];
        if(numeric_matrix(ray_rk4,T,KE,1e-4,Mr,Dr,orr))
            std::printf("    independent RK4 (%.2f ps): max |RK4 - tracker| = %.1e, max |RK4 - analytic| = %.1e, "
                        "dispersion %+.5f / %+.5f\n", RK_H*1e12, maxdiff(Mr,Mn), maxdiff(Mr,Ma), Dr[0], Dr[1]);
    }
}

// ---- Part B: real maps
struct Mag { int id; double theta, rho, drift, ext, KE_keV; };
static int g_file_exit = 0;           // exit plane the machine file was closed with
static std::vector<Mag> read_mfz(const char* fn){
    std::vector<Mag> v; FILE* f=std::fopen(fn,"r"); if(!f){ std::printf("cannot open %s\n",fn); std::exit(1); }
    char line[1024];
    while(std::fgets(line,sizeof line,f)){
        if(line[0]=='#'){ const char* q=std::strstr(line,"mexit="); if(q) g_file_exit=std::atoi(q+6); continue; }
        Mag m; double p,B; int nrf;
        if(std::sscanf(line,"%d %lf %lf %lf %lf %lf %lf %lf %d",&m.id,&m.theta,&m.rho,&m.drift,&m.ext,&m.KE_keV,&p,&B,&nrf)>=6)
            v.push_back(m);
    }
    std::fclose(f); return v;
}

// reference trajectory's radial distance from the design arc (the sleeve axis, by the placement)
static void orbit_offsets(const MagnetTransport& T, double KE, double rmap, double out[3]){
    const MagnetField& mf=*T.mf; double gam=gamma_from_KE(KE), v=beta_from_gamma(gam)*mt::C;
    Vec3 pos=v3(T.x_entrance,0,0), vel=v3(v,0,0); double bend=0, rho=T.rho_ref, th=T.bend_rad;
    double best[3]={1e9,1e9,1e9}, val[3]={0,0,0}; double targ[3]={0.0, 0.5*th, th};
    for(int s=0;s<400000;s++){
        Vec3 B; sampleB(mf,pos,T.bscale,B,rho,rmap);
        Vec3 ov=vel, tv=scal(B,mt::Q*T.dt/(2.0*mt::ME*gam)), sv=scal(tv,2.0/(1.0+dot(tv,tv)));
        Vec3 vp=add(vel,cross(vel,tv)); vel=add(vel,cross(vp,sv));
        bend+=std::atan2(ov.x*vel.y-ov.y*vel.x, ov.x*vel.x+ov.y*vel.y);
        pos=add(pos,scal(vel,T.dt));
        double ang=std::atan2(pos.x,rho-pos.y); if(ang<0) ang+=2*M_PI;     // angle about the bend centre
        double dr=std::hypot(pos.x,pos.y-rho)-rho;                          // + = outside the arc
        for(int k=0;k<3;k++) if(std::fabs(ang-targ[k])<best[k] && (k==0 || bend>0.05*th)){ best[k]=std::fabs(ang-targ[k]); val[k]=dr; }
        if(bend>0.75*th && dot(sub(pos,T.ept),T.en)>0.0) break;     // past the exit plane
    }
    for(int k=0;k<3;k++) out[k]=val[k];
}

static void part_B(int argc,char** argv){
    std::vector<Mag> mags=read_mfz(argv[2]);
    mt::g_exit_wall=g_file_exit;
    MagnetField F[3]; double rm[3];
    for(int s=0;s<3;s++){ if(!load_magnet_field(argv[3+2*s],F[s])){ std::printf("cannot load %s\n",argv[3+2*s]); return; }
                          rm[s]=std::atof(argv[4+2*s])*1e-3; }
    double berr2=(argc>9)?std::atof(argv[9]):0.0, berr39=(argc>10)?std::atof(argv[10]):0.0,
           berr1=(argc>11)?std::atof(argv[11]):0.0;
    std::printf("Part B -- real maps at the saved settings of %s | exit plane: %s\n"
                "  field after the trim: M1 %+.3f %%, M2 %+.3f %%, M3-M9 %+.3f %%\n"
                "  (production runs with edge=0, so the tracker adds no thin-lens edge kick: the map is the whole magnet)\n\n",
                argv[2], g_file_exit? "cavity wall (mexit=1)" : "old (past the fringe)", berr1*100, berr2*100, berr39*100);
    std::printf("  mag  KE[keV]  bscale  bend[deg] transit[ns] |  R11     R12     R21     R22  |  R33     R34     R43     R44  |"
                "  D[m]    D'    | sympl.  | max|RK4-tracker|\n");
    struct Orb { int id; double o0[3], ob[3], sh[2]; bool err; };
    std::vector<Orb> orbs;
    for(const Mag& m: mags){
        int slot=(m.id==1)?0:(m.id==2)?1:2; const MagnetField& mf=F[slot];
        double KE=m.KE_keV*1e3, Brho=p_from_KE(KE)/mt::C, dmag=std::fabs(m.drift);
        double xe=-dmag, xmin=mf.x0+2.0*mf.dx; if(xe<xmin) xe=xmin;
        MagnetTransport T;
        if(!T.init_folded(&mf,KE,MT_DT,xe,dmag,0.025,m.theta,m.rho,Brho,0.025,rm[slot])){
            std::printf("  M%d: reference failed\n",m.id); continue; }
        double be=(m.id==1)?berr1:(m.id==2)?berr2:berr39;
        MagnetTransport Tb=T; Tb.bscale*=(1.0+be);          // as magnet_field_apply: after the reference is set
        Orb o; o.id=m.id; o.err=(be!=0.0);
        orbit_offsets(T,KE,rm[slot],o.o0); orbit_offsets(Tb,KE,rm[slot],o.ob);
        M4 M, Mr; double D[2], Dr[2], orb[4], orr[4];
        if(!numeric_matrix(ray_boris,Tb,KE,1e-4,M,D,orb)){ std::printf("  M%d: ray failed\n",m.id); continue; }
        bool okr=numeric_matrix(ray_rk4,Tb,KE,1e-4,Mr,Dr,orr);
        o.sh[0]=orb[0]; o.sh[1]=orb[1]; orbs.push_back(o);
        std::printf("  M%d %8.1f  %.5f %8.3f  %8.4f   | %+6.3f %+7.4f %+7.3f %+6.3f | %+6.3f %+7.4f %+7.3f %+6.3f |"
                    " %+6.3f %+7.4f | %.1e | ", m.id, m.KE_keV, Tb.bscale, T.bend_rad*180/M_PI, T.ref_t*1e9,
                    M[0][0],M[0][1],M[1][0],M[1][1], M[2][2],M[2][3],M[3][2],M[3][3], D[0], D[1], symplectic_error(M));
        if(okr) std::printf("%.1e\n", maxdiff(M,Mr)); else std::printf("RK4 ray failed\n");
    }
    std::printf("\n  Reference orbit against the design arc, which the map placement puts on the sleeve axis\n"
                "  (radial distance, + = outside; mm). With a field error, the orbit the particles follow after the trim,\n"
                "  and its offset and angle at the exit plane relative to the trimmed reference.\n");
    std::printf("  mag | at trim: entrance  mid-arc   exit | with the error: entrance  mid-arc   exit | exit y [mm]  y' [mrad]\n");
    for(const Orb& o: orbs){
        std::printf("  M%d  |         %+7.2f  %+7.2f %+7.2f |", o.id, o.o0[0]*1e3, o.o0[1]*1e3, o.o0[2]*1e3);
        if(o.err) std::printf("                %+7.2f  %+7.2f %+7.2f |   %+7.3f    %+7.3f\n",
                              o.ob[0]*1e3, o.ob[1]*1e3, o.ob[2]*1e3, o.sh[0]*1e3, o.sh[1]*1e3);
        else std::printf("                   (no error)\n");
    }
}

int main(int argc,char** argv){
    if(argc>=2 && !std::strcmp(argv[1],"synth")){ part_A(); return 0; }
    if(argc>=9 && !std::strcmp(argv[1],"maps")){ part_B(argc,argv); return 0; }
    std::printf("usage: %s synth\n       %s maps machine.mfz map1 rmap1_mm map2 rmap2_mm map3 rmap3_mm [berr2 berr39 [berr1]]\n",
                argv[0],argv[0]);
    return 1;
}
