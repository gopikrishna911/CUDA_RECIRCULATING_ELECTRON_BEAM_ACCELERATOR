# make_xkicks.py -- build xkicks.cu from the tracker source: the tracker's own xmode=1,2 field code (device and
# host parts), its source loader and the XKick struct, cut out by the same text markers as make_xcheck.py, with a
# main that applies the field of EACH source pass separately to every step-th record of each pass's centre dump.
# The kicks of the separate sources add up to the tracker's kick (the field is linear in the charge).
# Output, one file per test pass: <out>_pKK.bin = int32 m, int32 nsrc, int32 step, int32 xmode,
#   int32 source passes[nsrc], float64 du[nsrc][m][3]  (change of u = gamma v in the pass frame, m/s;
#   test row t is record t*step of <prefix>_pKK_centre.bin).
# Usage: make_xkicks.py <recirc_tracker.cu> <out.cu> [cpu]     ("cpu": development build with cpu_shim.h)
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
static const char* g_xsrc=""; static int g_xninj=0, g_xnsrc=5000, g_xlin=0, g_xevery=1, g_xmode=0; static double g_xwin=0.3333;
'''
kern = r'''
__global__ void xkicks_kernel(const double* rows,int n,int step,const XFDev* xf,int xmode,
                              double az,double tshift,double xwin,double* out){
    int t=blockIdx.x*blockDim.x+threadIdx.x; size_t i=(size_t)t*step; if(i>=(size_t)n) return;
    const double* r=rows+6*i; double dux,duy,duz;
    xfield_kick(xf,1,xmode,az,tshift,xwin,r[0],r[1],r[2],r[3],r[4],r[5],&dux,&duy,&duz);
    out[3*t]=dux; out[3*t+1]=duy; out[3*t+2]=duz;
}
'''
if cpu:
    launch = r'''            #pragma omp parallel for schedule(dynamic,64)
            for(int t=0;t<m;t++){ const double* r=dr+6*(size_t)t*step; double dux,duy,duz;
                xfield_kick(x.xf+s,1,g_xmode,az,x.tshift,g_xwin,r[0],r[1],r[2],r[3],r[4],r[5],&dux,&duy,&duz);
                dout[3*t]=dux; dout[3*t+1]=duy; dout[3*t+2]=duz; }
'''
else:
    launch = r'''            xkicks_kernel<<<(m+127)/128,128>>>(dr,n,step,x.xf+s,g_xmode,az,x.tshift,g_xwin,dout); CKK();
            CK(cudaDeviceSynchronize());
'''
main = r'''
int main(int argc,char** argv){
    if(argc<6){ printf("usage: xkicks <dump prefix> <xninj> <xmode> <step> <out prefix>\n"); return 1; }
    g_xsrc=argv[1]; g_xninj=atoi(argv[2]); g_xmode=atoi(argv[3]); int step=atoi(argv[4]); const char* outp=argv[5];
    if(g_xmode<1 || g_xmode>2 || step<1){ printf("xkicks needs xmode 1 or 2 and step >= 1\n"); return 1; }
    xsrc_load(); xfield_load();
    for(int pass=1;pass<=10;pass++){
        char fn[512]; snprintf(fn,sizeof(fn),"%s_p%02d_centre.bin",g_xsrc,pass); FILE* f=fopen(fn,"rb"); if(!f) continue;
        int hdr[2]; double hd[2]; if(fread(hdr,4,2,f)!=2||fread(hd,8,2,f)!=2){ printf("FATAL: %s header\n",fn); return 1; }
        int n=hdr[0]; std::vector<double> rows((size_t)n*6);
        if(fread(rows.data(),8,rows.size(),f)!=rows.size()){ printf("FATAL: %s is truncated\n",fn); return 1; } fclose(f);
        double az=hd[0];
        XKick x; xfield_begin(x,pass); if(!x.xf) continue;
        std::vector<int> src;                        /* the order xfield_begin uploads the source passes in */
        for(int j=1;j<=10;j++) if(j!=pass && (j-pass)%g_xevery==0 && g_xfrows[j]>0) src.push_back(j);
        int m=(n+step-1)/step, ns=(int)src.size();
        std::vector<double> o((size_t)ns*m*3), tot((size_t)m*3,0.0);
        double *dr,*dout; CK(cudaMalloc(&dr,rows.size()*sizeof(double))); CK(cudaMalloc(&dout,(size_t)m*3*sizeof(double)));
        CK(cudaMemcpy(dr,rows.data(),rows.size()*sizeof(double),cudaMemcpyHostToDevice));
        for(int s=0;s<ns;s++){
''' + launch + r'''            CK(cudaMemcpy(&o[(size_t)s*m*3],dout,(size_t)m*3*sizeof(double),cudaMemcpyDeviceToHost));
            for(size_t q=0;q<(size_t)m*3;q++) tot[q]+=o[(size_t)s*m*3+q];
        }
        char ofn[600]; snprintf(ofn,sizeof(ofn),"%s_p%02d.bin",outp,pass); FILE* fo=fopen(ofn,"wb");
        int h4[4]={m,ns,step,g_xmode}; fwrite(h4,4,4,fo); fwrite(src.data(),4,ns,fo); fwrite(o.data(),8,o.size(),fo); fclose(fo);
        double s2=0.0;
        for(int t=0;t<m;t++){ const double* r=&rows[(size_t)t*step*6]; double um=sqrt(r[3]*r[3]+r[4]*r[4]+r[5]*r[5]);
                              double dz=tot[3*t+2]/um; s2+=dz*dz; }
        printf("  [xkicks] pass %d: %d test records (every %d of %d), %d source passes | rms dz' %.4f mrad -> %s\n",
               pass,m,step,n,ns,1e3*sqrt(s2/m),ofn);
        cudaFree(dr); cudaFree(dout); cudaFree(x.xf); cudaFree(x.s2); cudaFree(x.cnt);
    }
    return 0;
}
'''
open(out, "w").write(head + ck + dev + loader + xkick + host + kern + main)
print("wrote", out, "(CPU build)" if cpu else "")
