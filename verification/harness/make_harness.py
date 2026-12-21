# Build xharness.cpp from the tracker source, as in the original test: the kick function, the source loader
# and the kernel's centre-plane kick block, compiled for the CPU. Usage: make_harness.py <source.cu> <out.cpp> [old]
# "old" puts back the old-kernel softening line, to check the rebuild against the original 4e-7 result.
import sys
src, out = sys.argv[1], sys.argv[2]
old = len(sys.argv) > 3 and sys.argv[3] == "old"
s = open(src).read()
def cut(a, b, text=None):
    t = s if text is None else text
    assert t.count(a) == 1 and t.count(b) >= 1, (a, b)
    i = t.index(a); return t[i:t.index(b, i)]
kick = cut('#define XK_SOFT2', '__global__ void mreset')
NEWCP = 'float cp=om*(Px*Px+Py*Py+Pz*Pz+XK_SOFT2)+bP*bP;'
assert kick.count(NEWCP) == 1
if old:
    kick = kick.replace(NEWCP, 'float cp=om*(Px*Px+Py*Py+Pz*Pz)+bP*bP+XK_SOFT2;')
loader = cut('static std::vector<float> g_xs[11];', 'struct XKick {')
blk = cut('        if(xs && xn>0){   /* xsrc=: kick', '            q.ux+=dux;')
for a, b in (('double dk=q.x-x_old, fk=(dk!=0.0)?(xcav-x_old)/dk:0.0;', 'double fk=0.0;'), ('t_glob+fk*dt', 't_glob')):
    assert blk.count(a) == 1, a
    blk = blk.replace(a, b)
head = r'''
#define __host__
#define __device__
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
constexpr double PI=3.14159265358979323846, RF_OMEGA=6.749283e8, RF_FREQ=RF_OMEGA/(2.0*PI), RF_PERIOD=1.0/RF_FREQ;
constexpr double permt=8.8541878128e-12, vel_c=299792458.0, m_e=9.1093837015e-31, e_chg=1.602176634e-19, dt=1.0e-12;
static const double I_PEAK=0.96, T_60=(PI/3.0)/RF_OMEGA;
static const char* g_xsrc=""; static int g_xninj=0, g_xnsrc=20000, g_xevery=1, g_xlin=0, g_xmode=0; static double g_xwin=0.3333;
'''
main = r'''
int main(int argc,char** argv){
    g_xsrc=argv[1]; g_xninj=atoi(argv[2]); g_xnsrc=atoi(argv[3]); xsrc_load();
    FILE* out=fopen("harness_out.txt","w");
    const int xlin=0; const double l0=0,l1=0,l2=0,l3=0,l4=0,l5=0;
    for(int pass=1;pass<=10;pass++){
        std::vector<float> buf; for(int j=1;j<=10;j++) if(j!=pass) buf.insert(buf.end(),g_xs[j].begin(),g_xs[j].end());
        const float* xs=buf.data(); int xn=(int)(buf.size()/8); double xtshift=(pass-1)*RF_PERIOD+g_xs_tref, xwin=g_xwin;
        char fn[256]; snprintf(fn,sizeof(fn),"%s_p%02d_centre.bin",g_xsrc,pass); FILE* f=fopen(fn,"rb");
        int hdr[2]; double hd[2]; if(fread(hdr,4,2,f)!=2||fread(hd,8,2,f)!=2) return 1;
        std::vector<double> rows((size_t)hdr[0]*6); if(fread(rows.data(),8,rows.size(),f)!=rows.size()) return 1; fclose(f);
        double xazim=hd[0];
        for(int i=0;i<hdr[0];i++){
            struct { double x,y,z,ux,uy,uz; } q; double* r=&rows[(size_t)i*6];
            double xcav=0.0, x_old=-1e-4, y_old=r[1], z_old=r[2], t_glob=r[0]; (void)xcav; (void)x_old;
            q.x=1e-4; q.y=r[1]; q.z=r[2]; q.ux=r[3]; q.uy=r[4]; q.uz=r[5];
            auto boris_gamma=[](double a,double b,double c){ return sqrt(1.0+(a*a+b*b+c*c)/(vel_c*vel_c)); };
''' + blk + r'''
            double um=sqrt(q.ux*q.ux+q.uy*q.uy+q.uz*q.uz);
            fprintf(out,"%d %d %.9e %.9e\n",pass,i,duz/um,duy/um);
        } }
    }
    fclose(out); return 0;
}
'''
open(out, "w").write(head + kick + loader + main)
print("wrote", out, "(old-kernel softening)" if old else "(fixed kernel, as in the source)")
