// v2_poisson.cu -- V2: the tracker's space-charge path on analytic cases, with its own kernels.
//
// The tracker source is included whole (its main renamed), so every test runs the production kernels
// unchanged: mdeposit (cut-cell CIC deposit), msor (red-black Shortley-Weller SOR, Dirichlet on the pipe and
// the grid ends), mefield (central differences) and mtri (trilinear gather), on the 1 mm grid of constants.h.
//
// Build in the tracker folder with the tracker's own nvcc line, this file in place of recirc_tracker.cu:
//   nvcc <same flags> v2_poisson.cu cavity_field.cu magnet.cu magnet_fieldmap.cu <same libs> -o v2_poisson
// Run:
//   ./v2_poisson            all three tests (a few minutes; the gamma = 20 rest frame is a 5 m grid)
//   ./v2_poisson 1|2|3      one test
//   ./v2_poisson 3 a=5 l=200 t=0,20 g=1.1,2,5,20      test 3 options (mm, mm, mm, gamma list)
//
// 1  Manufactured solution. phi = J0(j01 r/R) sin(pi x/Lx) vanishes on the pipe and the grid ends; its
//    Laplacian is the source. Solved at R = 30, 15, 7.5 mm with Lx = 4R, i.e. 30, 15 and 7.5 cells per
//    radius: max and rms error of phi and of the field, and the order from successive halvings.
// 2  Charged cylinder against Gauss's law. A uniform cylinder (radius 10 mm, length 400 mm, 1 nC of
//    electrons) in the 30 mm grounded pipe, deposited with mdeposit from 1 M macroparticles: the deposited
//    charge, E_r(r) at mid-length over 8 azimuths against -lambda r/(2 pi eps0 a^2) and -lambda/(2 pi eps0 r),
//    and E_x there (zero by symmetry). Tests the units of deposit -> solve -> field -> gather end to end.
// 3  1/gamma^2 on a moving uniform cylinder. The tracker multiplies the field of the bunch at rest in the
//    lab by 1/gamma^2 in every component. The exact field of the moving bunch in a perfectly conducting
//    pipe is the boost of its rest-frame electrostatic field: the bunch is gamma times longer at rest, and a
//    co-moving charge at lab (x, r) feels E'_perp(gamma x, r)/gamma across and E'_par(gamma x, r) along.
//    Both are computed with the same kernels. Flat-top length l, linear end ramps of length t, radius a.
//    Printed: exact / tracker for the transverse field at mid-bunch and at the end of the flat top
//    (r = a/2), for the peak longitudinal field on axis, and for the potential drop from the bunch
//    centre to the far field along the axis (the integrated longitudinal kick).
#define main tracker_main
#include "recirc_tracker.cu"
#undef main

#include <string>

static const double J01 = 2.404825557695773;

// ------------------------------------------------------------------ grid helpers
struct Grid { int Nx, Ny; double x0, Lx, R; size_t NC; double *rho=nullptr, *phi=nullptr, *Ex=nullptr, *Ey=nullptr, *Ez=nullptr; };

static void grid_open(Grid& G, double R, double Lx){
    G.R=R; G.Ny=(int)std::lround(2.0*R/INJ_dy)+1; G.x0=0.0; G.Nx=(int)std::lround(Lx/INJ_dx)+1; G.Lx=(G.Nx-1)*INJ_dx;
    g_R=R; g_Ny=g_Nz=G.Ny;
    CK(cudaMemcpyToSymbol(c_Ny,&g_Ny,sizeof(int))); CK(cudaMemcpyToSymbol(c_Nz,&g_Nz,sizeof(int)));
    CK(cudaMemcpyToSymbol(c_R,&g_R,sizeof(double)));
    G.NC=(size_t)G.Nx*G.Ny*G.Ny;
    for(double** p: {&G.rho,&G.phi,&G.Ex,&G.Ey,&G.Ez}){ CK(cudaMalloc(p,G.NC*sizeof(double))); CK(cudaMemset(*p,0,G.NC*sizeof(double))); }
}
static void grid_close(Grid& G){ for(double* p: {G.rho,G.phi,G.Ex,G.Ey,G.Ez}) cudaFree(p); }
static inline size_t hidx(const Grid& G,int i,int j,int k){ return (size_t)i*G.Ny*G.Ny+(size_t)j*G.Ny+k; }
static inline bool h_in(const Grid& G,double x,double y,double z){ return (y*y+z*z)<G.R*G.R && x>G.x0 && x<G.x0+G.Lx; }

// SOR to convergence with the tracker's kernel and over-relaxation factor
static int solve(Grid& G, double tol=1e-12, int maxsw=40000, int chunk=200){
    dim3 t3(8,8,8), nb((G.Nx+7)/8,(G.Ny+7)/8,(G.Ny+7)/8);
    std::vector<double> a(G.NC), b(G.NC);
    CK(cudaMemcpy(a.data(),G.phi,G.NC*sizeof(double),cudaMemcpyDeviceToHost));
    int sw=0;
    for(; sw<maxsw; sw+=chunk){
        for(int s=0;s<chunk;s++){ msor<<<nb,t3>>>(G.phi,G.rho,G.Nx,G.x0,G.Lx,g_somega,0);
                                  msor<<<nb,t3>>>(G.phi,G.rho,G.Nx,G.x0,G.Lx,g_somega,1); }
        CK(cudaMemcpy(b.data(),G.phi,G.NC*sizeof(double),cudaMemcpyDeviceToHost));
        double dm=0, pm=0; for(size_t n=0;n<G.NC;n++){ dm=std::fmax(dm,std::fabs(b[n]-a[n])); pm=std::fmax(pm,std::fabs(b[n])); }
        a.swap(b);
        if(pm>0 && dm<tol*pm){ sw+=chunk; break; }
    }
    int tpb=256; mefield<<<(G.NC+tpb-1)/tpb,tpb>>>(G.phi,G.Ex,G.Ey,G.Ez,G.Nx,G.x0,G.Lx); CKK();
    CK(cudaDeviceSynchronize());
    return sw;
}

__global__ void v2_gather(const double* Ex,const double* Ey,const double* Ez,const double* q,int n,int Nx,double x0,double* out){
    int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=n) return;
    double x=q[3*t], y=q[3*t+1], z=q[3*t+2];
    out[3*t]=mtri(Ex,x,y,z,Nx,x0); out[3*t+1]=mtri(Ey,x,y,z,Nx,x0); out[3*t+2]=mtri(Ez,x,y,z,Nx,x0);
}
static std::vector<double> gather(const Grid& G, const std::vector<double>& pts){
    int n=(int)pts.size()/3; double *dq,*dout; std::vector<double> out(pts.size());
    CK(cudaMalloc(&dq,pts.size()*sizeof(double))); CK(cudaMalloc(&dout,pts.size()*sizeof(double)));
    CK(cudaMemcpy(dq,pts.data(),pts.size()*sizeof(double),cudaMemcpyHostToDevice));
    v2_gather<<<(n+255)/256,256>>>(G.Ex,G.Ey,G.Ez,dq,n,G.Nx,G.x0,dout); CKK();
    CK(cudaMemcpy(out.data(),dout,pts.size()*sizeof(double),cudaMemcpyDeviceToHost));
    cudaFree(dq); cudaFree(dout); return out;
}

// deposit a group of macroparticles, each carrying q [C], with the tracker's kernel (adds to rho)
static void deposit(Grid& G, const std::vector<P>& hp, double q){
    if(hp.empty()) return;
    P* dp; CK(cudaMalloc(&dp,hp.size()*sizeof(P)));
    CK(cudaMemcpy(dp,hp.data(),hp.size()*sizeof(P),cudaMemcpyHostToDevice));
    double inje=q/(permt*INJ_dx*INJ_dy*INJ_dz);
    mdeposit<<<((int)hp.size()+255)/256,256>>>(dp,(int)hp.size(),G.rho,G.Nx,G.x0,inje); CKK();
    CK(cudaDeviceSynchronize()); cudaFree(dp);
}
// transverse lattice (0.5 mm, offset 0.25 mm) filling radius a
static std::vector<std::pair<double,double>> disk_lattice(double a){
    std::vector<std::pair<double,double>> v; const double s=0.5e-3;
    for(double y=-a+0.25e-3; y<a; y+=s) for(double z=-a+0.25e-3; z<a; z+=s) if(y*y+z*z<a*a) v.push_back({y,z});
    return v;
}
static P mkP(double x,double y,double z){ P p; p.x=x; p.y=y; p.z=z; p.ux=p.uy=p.uz=0.0; p.alive=1; return p; }

// ------------------------------------------------------------------ test 1
static void test1(){
    std::printf("\nV2-1  Manufactured solution  phi = J0(j01 r/R) sin(pi x/Lx),  Lx = 4R,  1 mm cells, SOR omega %.2f\n", g_somega);
    std::printf("   R [mm]  cells/R  sweeps | phi: max err   rms err  | E: max err (all nodes)  max err (r < R-2 mm)  rms err | order (phi max, E interior)\n");
    double prev_p=0, prev_e=0;
    for(double R: {0.030, 0.015, 0.0075}){
        Grid G; grid_open(G,R,4.0*R);
        std::vector<double> rho(G.NC,0.0), ex(G.NC,0.0);
        double k2=J01*J01/(R*R)+M_PI*M_PI/(G.Lx*G.Lx), pmax=0;
        for(int i=0;i<G.Nx;i++) for(int j=0;j<G.Ny;j++) for(int k=0;k<G.Ny;k++){
            double x=G.x0+i*INJ_dx, y=-R+j*INJ_dy, z=-R+k*INJ_dz;
            if(!h_in(G,x,y,z)) continue;
            double r=std::hypot(y,z), ph=::j0(J01*r/R)*std::sin(M_PI*x/G.Lx);
            ex[hidx(G,i,j,k)]=ph; rho[hidx(G,i,j,k)]=-k2*ph; pmax=std::fmax(pmax,std::fabs(ph)); }
        CK(cudaMemcpy(G.rho,rho.data(),G.NC*sizeof(double),cudaMemcpyHostToDevice));
        int sw=solve(G);
        std::vector<double> ph(G.NC), Ex(G.NC), Ey(G.NC), Ez(G.NC);
        CK(cudaMemcpy(ph.data(),G.phi,G.NC*sizeof(double),cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(Ex.data(),G.Ex,G.NC*sizeof(double),cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(Ey.data(),G.Ey,G.NC*sizeof(double),cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(Ez.data(),G.Ez,G.NC*sizeof(double),cudaMemcpyDeviceToHost));
        double pe=0, ps=0, ee=0, ei=0, es=0, emax=0; long n=0, ni=0;
        for(int i=0;i<G.Nx;i++) for(int j=0;j<G.Ny;j++) for(int k=0;k<G.Ny;k++){
            double x=G.x0+i*INJ_dx, y=-R+j*INJ_dy, z=-R+k*INJ_dz; if(!h_in(G,x,y,z)) continue;
            size_t id=hidx(G,i,j,k); double r=std::hypot(y,z);
            double d=std::fabs(ph[id]-ex[id]); pe=std::fmax(pe,d); ps+=d*d; n++;
            double s=std::sin(M_PI*x/G.Lx), c=std::cos(M_PI*x/G.Lx);
            double eX=-(M_PI/G.Lx)*::j0(J01*r/R)*c, eR=(J01/R)*::j1(J01*r/R)*s;   // E = -grad phi
            double eY=(r>0)?eR*y/r:0.0, eZ=(r>0)?eR*z/r:0.0;
            emax=std::fmax(emax,std::sqrt(eX*eX+eY*eY+eZ*eZ));
            double de=std::sqrt((Ex[id]-eX)*(Ex[id]-eX)+(Ey[id]-eY)*(Ey[id]-eY)+(Ez[id]-eZ)*(Ez[id]-eZ));
            ee=std::fmax(ee,de); if(r<R-2.0e-3){ ei=std::fmax(ei,de); es+=de*de; ni++; } }
        double rp=pe/pmax, re=ei/emax;
        std::printf("   %6.1f   %5.1f   %6d | %.2e  %.2e  | %.2e               %.2e            %.2e |",
                    R*1e3, R/INJ_dy, sw, rp, std::sqrt(ps/n)/pmax, ee/emax, re, std::sqrt(es/std::max(ni,1L))/emax);
        if(prev_p>0) std::printf("  %.2f  %.2f", std::log2(rp/prev_p), std::log2(re/prev_e));
        std::printf("\n"); prev_p=rp; prev_e=re;
        grid_close(G);
    }
    std::printf("   errors relative to max|phi| and max|E|. Order: log2 of the error ratio per halving of cells/R "
                "(2 = second order).\n");
}

// ------------------------------------------------------------------ test 2
static void test2(){
    const double R=0.030, a=0.010, len=0.400, Lx=1.0, Q=1.0e-9, xc=0.5;
    Grid G; grid_open(G,R,Lx);
    std::vector<P> hp; auto disk=disk_lattice(a);
    for(double x=xc-0.5*len+0.25e-3; x<xc+0.5*len; x+=0.5e-3) for(auto& yz: disk) hp.push_back(mkP(x,yz.first,yz.second));
    deposit(G,hp,Q/hp.size());
    std::vector<double> rho(G.NC); CK(cudaMemcpy(rho.data(),G.rho,G.NC*sizeof(double),cudaMemcpyDeviceToHost));
    double sum=0; for(double v: rho) sum+=v; sum*=permt*INJ_dx*INJ_dy*INJ_dz;
    int sw=solve(G);
    std::printf("\nV2-2  Uniform cylinder against Gauss's law: a = %.0f mm, length %.0f mm, %.1f nC of electrons, pipe R = %.0f mm,"
                " %zu macroparticles\n", a*1e3, len*1e3, Q*1e9, R*1e3, hp.size());
    std::printf("   deposited charge / Q = %.6f   (SOR %d sweeps)\n", sum/Q, sw);
    double lam=Q/len, ae=std::sqrt(disk.size()*0.25e-6/M_PI);   // radius of the lattice's own area (0.5 mm cells)
    std::printf("   lattice: %zu points per slice, equal-area radius %.4f mm (used for the field inside)\n", disk.size(), ae*1e3);
    std::printf("   r [mm]   E_r tracker [kV/m]   Gauss [kV/m]   ratio   spread over 8 azimuths\n");
    for(double r_mm: {1.0,3.0,5.0,7.0,8.5,12.0,15.0,20.0,25.0,28.0}){
        double r=r_mm*1e-3; std::vector<double> pts;
        for(int q=0;q<8;q++){ double th=(q+0.5)*M_PI/4; pts.insert(pts.end(),{xc,r*std::cos(th),r*std::sin(th)}); }
        auto E=gather(G,pts); double m=0, m2=0;
        for(int q=0;q<8;q++){ double th=(q+0.5)*M_PI/4, er=E[3*q+1]*std::cos(th)+E[3*q+2]*std::sin(th); m+=er; m2+=er*er; }
        m/=8; double sd=std::sqrt(std::fmax(0.0,m2/8-m*m));
        double g=-(lam/(2*M_PI*permt))*((r<a)? r/(ae*ae) : 1.0/r);
        std::printf("   %5.1f    %+12.3f        %+12.3f    %.4f   %.1e\n", r_mm, m*1e-3, g*1e-3, m/g, sd/std::fabs(m));
    }
    auto Ec=gather(G,{xc,0.0,0.0,xc,0.005,0.0});
    std::printf("   E_x at mid-length: %.2e V/m on axis, %.2e V/m at r = 5 mm (zero by symmetry; peak E_r is %.0f kV/m)\n",
                Ec[0], Ec[3], lam/(2*M_PI*permt*a)*1e-3);
    std::printf("   the 1 mm cells around r = a smear the edge of the charge; points within a cell of it are left out.\n");
    grid_close(G);
}

// ------------------------------------------------------------------ test 3
// profile: flat top of length l, linear ramps of length t, total length l+2t, centred on xc
static double profile(double u,double l,double t){       // u = x - xc
    double au=std::fabs(u); if(au<=0.5*l) return 1.0; if(t<=0 || au>=0.5*l+t) return 0.0; return 1.0-(au-0.5*l)/t;
}
// deposit the cylinder (radius a, profile stretched by s) with total charge Q; slice spacing 0.5 mm
static void deposit_cyl(Grid& G,double xc,double a,double l,double t,double s,double Q){
    auto disk=disk_lattice(a);
    double L=s*l, T=s*t, h=0.5e-3;
    std::vector<double> xs, ws; double wsum=0;
    for(double u=-0.5*L-T+0.5*h; u<0.5*L+T; u+=h){ double w=profile(u,L,T); if(w>0){ xs.push_back(u); ws.push_back(w); wsum+=w; } }
    double qslice=Q/(wsum*disk.size());                     // charge per macroparticle at weight 1
    std::vector<P> flat; std::vector<P> one;
    for(size_t n=0;n<xs.size();n++){
        if(ws[n]==1.0){ for(auto& yz: disk) flat.push_back(mkP(xc+xs[n],yz.first,yz.second)); continue; }
        one.clear(); for(auto& yz: disk) one.push_back(mkP(xc+xs[n],yz.first,yz.second));
        deposit(G,one,qslice*ws[n]);
    }
    deposit(G,flat,qslice);
}
struct Line { std::vector<double> u, Ex; };
// on axis from the bunch centre to umax beyond it, in the grid's own frame, 0.25 mm apart
static Line axis_line(const Grid& G,double xc,double umax){
    Line L; std::vector<double> pts; for(double u=0; u<=umax; u+=0.25e-3){ L.u.push_back(u); pts.insert(pts.end(),{xc+u,0.0,0.0}); }
    auto E=gather(G,pts); for(size_t n=0;n<L.u.size();n++) L.Ex.push_back(E[3*n]); return L;
}
static void line_stats(const Line& L,double& peak,double& integ){
    peak=0; integ=0;
    for(size_t n=0;n<L.u.size();n++){ peak=std::fmax(peak,std::fabs(L.Ex[n]));
        if(n>0) integ+=0.5*(L.u[n]-L.u[n-1])*(L.Ex[n]+L.Ex[n-1]); }
}
static double Er_at(const Grid& G,double x,double r){
    std::vector<double> pts; for(int q=0;q<8;q++){ double th=(q+0.5)*M_PI/4; pts.insert(pts.end(),{x,r*std::cos(th),r*std::sin(th)}); }
    auto E=gather(G,pts); double m=0; for(int q=0;q<8;q++){ double th=(q+0.5)*M_PI/4; m+=E[3*q+1]*std::cos(th)+E[3*q+2]*std::sin(th); }
    return m/8;
}
static void test3(double a,double l,const std::vector<double>& ts,const std::vector<double>& gs){
    const double R=0.030, Q=1.0e-9, margin=0.25;
    std::printf("\nV2-3  1/gamma^2 on a moving uniform cylinder: a = %.1f mm, flat top %.0f mm, %.1f nC, pipe R = %.0f mm\n",
                a*1e3, l*1e3, Q*1e9, R*1e3);
    std::printf("   exact = boosted rest-frame field (bunch gamma times longer at rest); tracker = lab field at rest / gamma^2\n");
    std::printf("   ramp [mm]  gamma | E_perp exact/tracker: mid-bunch  end of flat top | E_par on axis: peak exact/tracker  "
                "potential drop exact/tracker | sweeps lab/rest\n");
    for(double t: ts){
        // lab (gamma-independent): the bunch at rest in the lab frame
        Grid GL; grid_open(GL,R,l+2*t+2*margin); double xcL=0.5*GL.Lx;
        deposit_cyl(GL,xcL,a,l,t,1.0,Q); int swL=solve(GL);
        double xmax=0.5*l+t+0.20;                          // lab: centre to 200 mm beyond the head
        Line LL=axis_line(GL,xcL,xmax); double pkL0,iL0; line_stats(LL,pkL0,iL0);
        double erL_mid=Er_at(GL,xcL,0.5*a), erL_end=Er_at(GL,xcL+0.5*l,0.5*a);
        for(double g: gs){
            Grid GR; grid_open(GR,R,g*(l+2*t)+2*margin); double xcR=0.5*GR.Lx;
            deposit_cyl(GR,xcR,a,l,t,g,Q); int swR=solve(GR);
            Line LR=axis_line(GR,xcR,0.5*GR.Lx); double pkR,iR0; line_stats(LR,pkR,iR0);
            double erR_mid=Er_at(GR,xcR,0.5*a), erR_end=Er_at(GR,xcR+g*0.5*l,0.5*a);
            double ig2=1.0/(g*g);
            double rmid=(erR_mid/g)/(erL_mid*ig2), rend=(erR_end/g)/(erL_end*ig2);
            // exact: E_par(x) = E'_par(gamma x), so its peak is the rest-frame peak and its integral over lab x
            // is the rest-frame integral / gamma. tracker: the lab field at rest / gamma^2.
            double pkL=pkL0*ig2, iL=iL0*ig2, iR=iR0/g;
            std::printf("   %6.0f    %6.2f |                     %.4f      %.4f      |              %.4f               "
                        "%.4f            | %d / %d\n", t*1e3, g, rmid, rend, pkR/pkL, iR/iL, swL, swR);
            grid_close(GR);
        }
        grid_close(GL);
    }
    std::printf("   1 = the tracker's 1/gamma^2 is exact. E_par is the field a co-moving electron feels on the axis ahead of the\n"
                "   bunch centre; the potential drop is its integral from the centre to the far field.\n");
}

static std::vector<double> parse_list(const std::string& s, double scale){
    std::vector<double> v; size_t p=0; while(p<s.size()){ size_t q=s.find(',',p); if(q==std::string::npos) q=s.size();
        v.push_back(std::atof(s.substr(p,q-p).c_str())*scale); p=q+1; } return v;
}

int main(int argc,char** argv){
    int which=0; double a=5e-3, l=0.200; std::vector<double> ts={0.0,0.020}, gs={1.1,2.0,5.0,20.0};
    for(int i=1;i<argc;i++){ std::string s=argv[i];
        if(s=="1"||s=="2"||s=="3") which=std::atoi(argv[i]);
        else if(!s.compare(0,2,"a=")) a=std::atof(s.c_str()+2)*1e-3;
        else if(!s.compare(0,2,"l=")) l=std::atof(s.c_str()+2)*1e-3;
        else if(!s.compare(0,2,"t=")) ts=parse_list(s.substr(2),1e-3);
        else if(!s.compare(0,2,"g=")) gs=parse_list(s.substr(2),1.0);
        else { std::printf("unknown argument %s\n",argv[i]); return 1; } }
    std::printf("V2 -- space-charge kernels of recirc_tracker.cu | cells %.3f x %.3f x %.3f mm | SOR omega %.2f\n",
                INJ_dx*1e3, INJ_dy*1e3, INJ_dz*1e3, g_somega);
    if(which==0||which==1) test1();
    if(which==0||which==2) test2();
    if(which==0||which==3) test3(a,l,ts,gs);
    return 0;
}
