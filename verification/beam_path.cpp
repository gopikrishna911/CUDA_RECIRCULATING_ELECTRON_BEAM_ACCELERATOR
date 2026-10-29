// beam_path.cpp -- the path of the bunch centroid through the nine return magnets, for Fig. layout.
//
// Uses the tracker's own magnet_transport.h and magnet_field.h, set up as magnet_field_apply does on the
// frozen machine (mload): the reference at the saved design energy sets the trim, then the field error of
// the final point is applied, so only the beam sees it. The centroid is launched as the production run
// handed it to each magnet: its energy from the summary table "beam at each magnet ENTRANCE", its offsets
// and slopes from the [dbg-in] line of that magnet. It is pushed with the tracker's Boris step to the exit
// plane, and its position is written every STRIDE steps.
//
// Exit plane: read from the machine file. A file saved with mexit=1 carries "# exit plane: mexit=1"; the
// transit then ends at the cavity wall and any straight gap between the wall and the map's first grid
// plane is drifted, exactly as the tracker does (magnet_transport.h, pre_gap). A file without the line is
// the old exit plane.
//
// Build (in the tracker folder, next to magnet_transport.h and magnet_field.h):
//   g++ -O2 -std=c++17 beam_path.cpp -o beam_path
// Run (seconds):
//   ./beam_path final_mx.mfz scan_prodn_xon__phi=251.5.log m1f_e5_5c.mag 97.2 m2fine_e8_5c.mag 167.7
//               m3fine_e9_0c.mag 170.5 0.012 0.009 0.006 > beam_path.csv   (one line)
//   (the last three numbers are berr2, berr39 and berr1 of the run; berr1 may be left out, = 0)
//
// Output (CSV, no header row; '#' lines are comments): magnet, x, y, z in metres, in the magnet's local frame:
// origin on the design orbit at the entrance pole face, x along the incoming crossing line, y toward the
// bend centre, z vertical. The first point is the exit-record plane of the pass (x = -drift, the wall).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include "magnet_transport.h"

#ifndef MT_DT
#define MT_DT 1.5e-13   // as magnet_fieldmap.cu
#endif
static const double G_PIPE = 0.025;   // pole half-gap and radial aperture, as the tracker sets them
static const int STRIDE = 10;         // write every 10th step (about 0.45 mm)

struct Mag { int id; double theta, rho, drift, KE_keV; };

static int g_file_exit = 0;           // exit plane the machine file was closed with
static std::vector<Mag> read_mfz(const char* fn){
    std::vector<Mag> v; FILE* f=std::fopen(fn,"r");
    if(!f){ std::fprintf(stderr,"cannot open %s\n",fn); std::exit(1); }
    char line[1024];
    while(std::fgets(line,sizeof line,f)){
        if(line[0]=='#'){ const char* q=std::strstr(line,"mexit="); if(q) g_file_exit=std::atoi(q+6); continue; }
        Mag m; double ext;
        if(std::sscanf(line,"%d %lf %lf %lf %lf %lf",&m.id,&m.theta,&m.rho,&m.drift,&ext,&m.KE_keV)==6) v.push_back(m);
    }
    std::fclose(f); return v;
}

// launch values from the production log: E[k] (keV) and y, z (mm), yp, zp (mrad) per magnet k = 1..9
struct Launch { double E=-1, y=0, z=0, yp=0, zp=0; bool have_in=false; };

static void read_log(const char* fn, Launch L[10]){
    FILE* f=std::fopen(fn,"r");
    if(!f){ std::fprintf(stderr,"cannot open %s\n",fn); std::exit(1); }
    char line[4096]; bool table=false;
    while(std::fgets(line,sizeof line,f)){
        if(std::strstr(line,"beam at each magnet ENTRANCE")){ table=true; continue; }
        if(table){
            int k; double E;
            if(std::sscanf(line," M%d %lf",&k,&E)==2){ if(k>=1 && k<=9) L[k].E=E; }
            else if(!std::strstr(line,"magnet")) table=false;
            continue;
        }
        const char* p=std::strstr(line,"[dbg-in]");
        if(p){
            int i,n; double y,z,yp,zp;
            if(std::sscanf(p,"[dbg-in] mag %d: N=%d | <y>=%lf <z>=%lf mm <yp>=%lf <zp>=%lf",&i,&n,&y,&z,&yp,&zp)==6
               && i>=0 && i<9){ Launch& q=L[i+1]; q.y=y; q.z=z; q.yp=yp; q.zp=zp; q.have_in=true; }
        }
    }
    std::fclose(f);
}

// the centroid's path: the Boris step and exit-plane test of push_through, writing the positions.
// The launch is at x_entrance after the straight pre_gap from the wall, as MagnetTransport::transport does.
static bool trace(const MagnetTransport& T, double KE_eV, double y, double yp, double z, double zp,
                  std::vector<Vec3>& pts){
    double g=gamma_from_KE(KE_eV), v=beta_from_gamma(g)*mt::C;
    Vec3 pos=v3(T.x_entrance,y+yp*T.pre_gap,z+zp*T.pre_gap), vel=scal(unit(v3(1.0,yp,zp)),v);
    double bend=0.0; bool behind=false;
    pts.push_back(pos);
    for(int s=1;s<400000;s++){
        Vec3 B; sampleB(*T.mf,pos,T.bscale,B,T.rho_ref,T.rmap);
        Vec3 ov=vel, tv=scal(B,mt::Q*T.dt/(2.0*mt::ME*g)), sv=scal(tv,2.0/(1.0+dot(tv,tv)));
        Vec3 vp=add(vel,cross(vel,tv)); vel=add(vel,cross(vp,sv));
        bend+=std::atan2(ov.x*vel.y-ov.y*vel.x, ov.x*vel.x+ov.y*vel.y);
        Vec3 prev=pos; pos=add(pos,scal(vel,T.dt));
        if(std::fabs(bend)>1.6*T.bend_rad) return false;
        if(std::fabs(bend)>=0.75*T.bend_rad){
            double f0=dot(sub(prev,T.ept),T.en), f1=dot(sub(pos,T.ept),T.en);
            if(!behind){ if(f1<0.0) behind=true; }
            else if(f0<0.0 && f1>=0.0){
                double fr=-f0/(f1-f0); pts.push_back(add(prev,scal(sub(pos,prev),fr))); return true;
            }
        }
        if(s%STRIDE==0) pts.push_back(pos);
    }
    return false;
}

int main(int argc,char** argv){
    if(argc<11){
        std::fprintf(stderr,"usage: %s machine.mfz production.log map1 rmap1_mm map2 rmap2_mm map3 rmap3_mm berr2 berr39 [berr1]\n",argv[0]);
        return 1;
    }
    std::vector<Mag> mags=read_mfz(argv[1]);
    mt::g_exit_wall=g_file_exit;
    Launch L[10]; read_log(argv[2],L);
    MagnetField F[3]; double rm[3];
    for(int s=0;s<3;s++){
        if(!load_magnet_field(argv[3+2*s],F[s])){ std::fprintf(stderr,"cannot load %s\n",argv[3+2*s]); return 1; }
        rm[s]=std::atof(argv[4+2*s])*1e-3;
    }
    double berr2=std::atof(argv[9]), berr39=std::atof(argv[10]), berr1=(argc>11)?std::atof(argv[11]):0.0;
    std::printf("# beam_path.cpp: bunch centroid through each return magnet; columns magnet, x, y, z (m), local frame\n"
                "# machine %s (exit plane mexit=%d), launch from %s, berr1 %+.4f, berr2 %+.4f, berr39 %+.4f\n",
                argv[1], g_file_exit, argv[2], berr1, berr2, berr39);
    std::fprintf(stderr,"  exit plane: %s\n", g_file_exit? "cavity wall (mexit=1)" : "old (past the fringe)");
    std::fprintf(stderr,"  mag  E[keV]   launch y[mm] yp[mrad] | bscale  | pre-gap[mm] exit moved[mm] | exit offset from the reference plane y[mm] yp[mrad]\n");
    for(const Mag& m: mags){
        Launch& q=L[m.id];
        if(q.E<0 || !q.have_in){ std::fprintf(stderr,"M%d: no entrance energy or [dbg-in] line in %s\n",m.id,argv[2]); return 1; }
        int slot=(m.id==1)?0:(m.id==2)?1:2; const MagnetField& mf=F[slot];
        double KEd=m.KE_keV*1e3, Brho=std::sqrt((KEd+mt::MC2)*(KEd+mt::MC2)-mt::MC2*mt::MC2)/mt::C;
        double dmag=std::fabs(m.drift), xe=-dmag, xmin=mf.x0+2.0*mf.dx; if(xe<xmin) xe=xmin;
        MagnetTransport T;
        if(!T.init_folded(&mf,KEd,MT_DT,xe,dmag,G_PIPE,m.theta,m.rho,Brho,G_PIPE,rm[slot])){
            std::fprintf(stderr,"M%d: reference failed\n",m.id); return 1; }
        T.bscale*=1.0+((m.id==1)?berr1:(m.id==2)?berr2:berr39);
        std::vector<Vec3> pts;
        if(!trace(T,q.E*1e3,q.y*1e-3,q.yp*1e-3,q.z*1e-3,q.zp*1e-3,pts)){
            std::fprintf(stderr,"M%d: the centroid did not reach the exit plane\n",m.id); return 1; }
        Vec3 last=pts.back(), d=sub(last,T.ept);
        Vec3 a=pts[pts.size()-2]; Vec3 dir=unit(sub(last,a));
        std::printf("# M%d: E %.1f keV, ept %.6f %.6f, en %.6f %.6f\n",m.id,q.E,T.ept.x,T.ept.y,T.en.x,T.en.y);
        std::printf("%d,%.6f,%.6f,%.6f\n",m.id,-dmag,q.y*1e-3,q.z*1e-3);       // exit-record plane (the wall)
        for(const Vec3& p: pts) std::printf("%d,%.6f,%.6f,%.6f\n",m.id,p.x,p.y,p.z);
        std::fprintf(stderr,"  M%d %8.1f   %+8.3f  %+8.3f    | %.5f | %8.2f   %8.2f     | %+8.3f  %+8.3f\n",m.id,q.E,q.y,q.yp,T.bscale,
                     T.pre_gap*1e3,T.exit_shift*1e3,dot(d,T.uy)*1e3,dot(dir,T.uy)/dot(dir,T.en)*1e3);
    }
    return 0;
}
