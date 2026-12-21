# Build xcheck.cu from the tracker source: the xmode=1,2 field code (device and host parts),
# the source loader and the XKick struct, cut out by exact text markers, with a main that kicks
# every step-th record of each pass's centre dump and writes the kicks for comparison with
# xref.py. Usage: make_xcheck.py <recirc_tracker.cu> <out.cu> [cpu]
# "cpu" builds the same code for the CPU (cpu_shim.h stands in for CUDA and cuFFT).
import sys
src, out = sys.argv[1], sys.argv[2]
cpu = len(sys.argv) > 3 and sys.argv[3] == "cpu"
s = open(src).read()


def cut(a, b):
    assert s.count(a) == 1 and s.count(b) >= 1, (a, b)
    i = s.index(a); return s[i:s.index(b, i)]


dev = cut('/* xmode=1,2 (device part)', '/* xmode=1,2 (device part end) */')
ck = cut('#define CK(c)', '/* dump=: one file per pass')
loader = cut('static std::vector<float> g_xs[11];', 'struct XKick {')
xkick = cut('struct XKick {', 'static XKick xkick_begin(int pass){')
host = cut('/* xmode=1,2 (host part)', '/* xmode=1,2 (host part end) */')
if cpu:
    a = 'xf_cmul<<<(unsigned)((NC+255)/256),256>>>(cD,cG,NC,1.0/(double)NR); CKK();'
    assert host.count(a) == 1
    host = host.replace(a, 'for(size_t ii=0;ii<NC;ii++){ double re=cD[ii].x*cG[ii].x-cD[ii].y*cG[ii].y, im=cD[ii].x*cG[ii].y+cD[ii].y*cG[ii].x;'
                           ' cD[ii].x=re/(double)NR; cD[ii].y=im/(double)NR; }')
head = (r'''#include "cpu_shim.h"
#define PUSH_FN
''' if cpu else r'''#define PUSH_FN __device__
#include <cuda_runtime.h>
#include <cufft.h>
''') + r'''#include "constants.h"
#include "boris_push.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
static double I_PEAK=0.96; static const double T_60=(PI/3.0)/RF_OMEGA;
static const char* g_xsrc=""; static int g_xninj=0, g_xnsrc=20000, g_xlin=0, g_xevery=1, g_xmode=0; static double g_xwin=0.3333;
'''
kern = r'''
__global__ void xcheck_kernel(const double* rows,int n,int step,const XFDev* xf,int xfn,int xmode,
                              double az,double tshift,double xwin,double* out){
    int t=blockIdx.x*blockDim.x+threadIdx.x; size_t i=(size_t)t*step; if(i>=(size_t)n) return;
    const double* r=rows+6*i; double dux,duy,duz;
    xfield_kick(xf,xfn,xmode,az,tshift,xwin,r[0],r[1],r[2],r[3],r[4],r[5],&dux,&duy,&duz);
    double um=sqrt(r[3]*r[3]+r[4]*r[4]+r[5]*r[5]);
    out[2*t]=duz/um; out[2*t+1]=duy/um;
}
'''
if cpu:
    launch = r'''        #pragma omp parallel for schedule(dynamic,4)
        for(int t=0;t<m;t++){ const double* r=dr+6*(size_t)t*step; double dux,duy,duz;
            xfield_kick(x.xf,x.xfn,g_xmode,az,x.tshift,g_xwin,r[0],r[1],r[2],r[3],r[4],r[5],&dux,&duy,&duz);
            double um=sqrt(r[3]*r[3]+r[4]*r[4]+r[5]*r[5]); dout[2*t]=duz/um; dout[2*t+1]=duy/um; }
        float ms=0.0f;
'''
else:
    launch = r'''        cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventRecord(e0));
        xcheck_kernel<<<(m+127)/128,128>>>(dr,n,step,x.xf,x.xfn,g_xmode,az,x.tshift,g_xwin,dout); CKK();
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float ms=0.0f; CK(cudaEventElapsedTime(&ms,e0,e1));
'''
main = r'''
int main(int argc,char** argv){
    if(argc<5){ printf("usage: xcheck <prefix> <xninj> <xmode> <step>\n"); return 1; }
    g_xsrc=argv[1]; g_xninj=atoi(argv[2]); g_xmode=atoi(argv[3]); int step=atoi(argv[4]);
    if(g_xmode<1 || g_xmode>2){ printf("xcheck tests xmode=1 and 2\n"); return 1; }
    xsrc_load(); xfield_load();
    char ofn[64]; snprintf(ofn,sizeof(ofn),"xcheck_x%d.txt",g_xmode); FILE* fo=fopen(ofn,"w");
    for(int pass=1;pass<=10;pass++){
        char fn[512]; snprintf(fn,sizeof(fn),"%s_p%02d_centre.bin",g_xsrc,pass); FILE* f=fopen(fn,"rb"); if(!f) continue;
        int hdr[2]; double hd[2]; if(fread(hdr,4,2,f)!=2||fread(hd,8,2,f)!=2) return 1;
        int n=hdr[0]; std::vector<double> rows((size_t)n*6); if(fread(rows.data(),8,rows.size(),f)!=rows.size()) return 1; fclose(f);
        double az=hd[0];
        XKick x; xfield_begin(x,pass); if(!x.xf) continue;
        int m=(n+step-1)/step; std::vector<double> o(2*(size_t)m);
        double *dr,*dout; CK(cudaMalloc(&dr,rows.size()*sizeof(double))); CK(cudaMalloc(&dout,o.size()*sizeof(double)));
        CK(cudaMemcpy(dr,rows.data(),rows.size()*sizeof(double),cudaMemcpyHostToDevice));
''' + launch + r'''        CK(cudaMemcpy(o.data(),dout,o.size()*sizeof(double),cudaMemcpyDeviceToHost));
        double s2=0.0; for(int t=0;t<m;t++){ fprintf(fo,"%d %d %.9e %.9e\n",pass,t*step,o[2*t],o[2*t+1]); s2+=o[2*t]*o[2*t]; }
        printf("  [xcheck] pass %d: %d test particles, rms dz' %.4f mrad | kernel %.2f ms, %.4f ms per particle\n",
               pass,m,1e3*sqrt(s2/m),ms,ms/m);
        cudaFree(dr); cudaFree(dout); cudaFree(x.xf); cudaFree(x.s2); cudaFree(x.cnt);
    }
    fclose(fo); printf("wrote %s\n",ofn); return 0;
}
'''
open(out, "w").write(head + ck + dev + loader + xkick + host + kern + main)
print("wrote", out, "(CPU build)" if cpu else "")
