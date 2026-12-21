# patch_xlin_xmode.py -- lets xlin=1 (lens-only crossing kick) run with xmode=1,2.
# The lens is fitted, as for point charges, on the pass's own sampled centre records (g_xtest), but with the kick
# of the smooth field model: a small kernel evaluates xfield_kick on those records, the host fits dy' vs y and
# dz' vs z, and push_all applies the fitted lens in the xmode block instead of the full kick.
# The point-charge path (xmode=0) is not touched. Runs without xlin give the same kicks as before.
# Usage: python3 patch_xlin_xmode.py <recirc_tracker.cu in> <out.cu>   (checks the input md5 first)
import hashlib
import sys

src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
md5 = hashlib.md5(s.encode()).hexdigest()
if md5 != "a87ce796139c06c2e675c61bb8bcfce5":
    sys.exit(f"input md5 {md5} is not the xmode source a87ce796...; send me your recirc_tracker.cu")

EDITS = [
    # 1. test kernel after xfield_kick
    ("/* xmode=1,2 (device part end) */\n",
     "/* xlin=1 with xmode=1,2: the field-model kick on sampled centre records, for the lens fit. */\n"
     "__global__ void xfield_test_kick(const XFDev* xf,int xfn,int xmode,double xazim,double xtshift,double xwin,\n"
     "                                 const double* rows,int m,double* out){\n"
     "    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=m) return;\n"
     "    const double* r=rows+(size_t)i*6; double dux,duy,duz;\n"
     "    xfield_kick(xf,xfn,xmode,xazim,xtshift,xwin,r[0],r[1],r[2],r[3],r[4],r[5],&dux,&duy,&duz);\n"
     "    out[3*i]=dux; out[3*i+1]=duy; out[3*i+2]=duz;\n"
     "}\n"
     "/* xmode=1,2 (device part end) */\n"),
    # 2. push_all, xmode block: the fitted lens when xlin=1
    ("            double dux,duy,duz;\n"
     "            xfield_kick(xf,xfn,xmode,xazim,xtshift,xwin,t_glob+fk*dt,yc,zc,q.ux,q.uy,q.uz,&dux,&duy,&duz);\n",
     "            double dux,duy,duz;\n"
     "            if(xlin){        /* xlin=: lens part only, as in the xmode=0 block */\n"
     "                double um0=sqrt(q.ux*q.ux+q.uy*q.uy+q.uz*q.uz);\n"
     "                dux=0.0; duy=um0*(l0+l1*(yc-l2)); duz=um0*(l3+l4*(zc-l5));\n"
     "            } else\n"
     "            xfield_kick(xf,xfn,xmode,xazim,xtshift,xwin,t_glob+fk*dt,yc,zc,q.ux,q.uy,q.uz,&dux,&duy,&duz);\n"),
    # 3. xfield_begin: fit the lens with the field-model kick
    ("    CK(cudaMalloc(&x.s2,2*sizeof(double))); CK(cudaMemset(x.s2,0,2*sizeof(double)));\n"
     "    CK(cudaMalloc(&x.cnt,sizeof(int)));     CK(cudaMemset(x.cnt,0,sizeof(int)));\n"
     "}\n"
     "/* xmode=1,2 (host part end) */\n",
     "    CK(cudaMalloc(&x.s2,2*sizeof(double))); CK(cudaMemset(x.s2,0,2*sizeof(double)));\n"
     "    CK(cudaMalloc(&x.cnt,sizeof(int)));     CK(cudaMemset(x.cnt,0,sizeof(int)));\n"
     "    if(g_xlin){                       /* fit the lens: dy' vs y, dz' vs z, field-model kick */\n"
     "        const std::vector<double>& R=g_xtest[pass]; int m=(int)(R.size()/6);\n"
     "        if(m<10){ printf(\"FATAL: xlin=1: too few particles of pass %d in the source dumps\\n\",pass); exit(1); }\n"
     "        std::vector<double> K((size_t)m*3); double *dr=NULL,*dk=NULL;\n"
     "        CK(cudaMalloc(&dr,R.size()*sizeof(double))); CK(cudaMalloc(&dk,K.size()*sizeof(double)));\n"
     "        CK(cudaMemcpy(dr,R.data(),R.size()*sizeof(double),cudaMemcpyHostToDevice));\n"
     "        xfield_test_kick<<<(m+127)/128,128>>>(x.xf,x.xfn,g_xmode,g_xaz[pass],x.tshift,g_xwin,dr,m,dk);\n"
     "        CK(cudaGetLastError());\n"
     "        CK(cudaMemcpy(K.data(),dk,K.size()*sizeof(double),cudaMemcpyDeviceToHost));\n"
     "        cudaFree(dr); cudaFree(dk);\n"
     "        std::vector<double> Y(m),Z(m),DY(m),DZ(m);\n"
     "        for(int i=0;i<m;i++){\n"
     "            const double* r=&R[(size_t)i*6]; double um=sqrt(r[3]*r[3]+r[4]*r[4]+r[5]*r[5]);\n"
     "            Y[i]=r[1]; Z[i]=r[2]; DY[i]=K[3*i+1]/um; DZ[i]=K[3*i+2]/um;\n"
     "        }\n"
     "        double r2[2];\n"
     "        for(int q=0;q<2;q++){\n"
     "            const std::vector<double>& X=q?Z:Y; const std::vector<double>& V=q?DZ:DY;\n"
     "            double sx=0,sv=0; for(int i=0;i<m;i++){ sx+=X[i]; sv+=V[i]; }\n"
     "            double mx=sx/m, mv=sv/m, sxx=0,sxv=0,svv=0;\n"
     "            for(int i=0;i<m;i++){ double u=X[i]-mx, v=V[i]-mv; sxx+=u*u; sxv+=u*v; svv+=v*v; }\n"
     "            double b=(sxx>0)?sxv/sxx:0.0;\n"
     "            x.c[3*q]=mv; x.c[3*q+1]=b; x.c[3*q+2]=mx; r2[q]=(svv>0)?b*b*sxx/svv:0.0;\n"
     "        }\n"
     "        x.lin=1;\n"
     "        printf(\"  [xlin] pass %d: lens fitted on %d particles (xmode %d) | dz' = %+.3f mrad %+.4f mrad/mm (z - %.2f mm), linear share %.0f %% |\"\n"
     "               \" dy' = %+.3f mrad %+.4f mrad/mm (y - %.2f mm), %.0f %%\\n\", pass, m, g_xmode, x.c[3]*1e3, x.c[4], x.c[5]*1e3, 100.0*r2[1],\n"
     "               x.c[0]*1e3, x.c[1], x.c[2]*1e3, 100.0*r2[0]);\n"
     "    }\n"
     "}\n"
     "/* xmode=1,2 (host part end) */\n"),
    # 4. the guard goes
    ("    if(g_xmode && g_xlin){ printf(\"FATAL: xlin=1 fits its lens with the point-charge kick; it is not implemented for xmode=%d\\n\",g_xmode); return 1; }\n",
     ""),
]
for a, b in EDITS:
    n = s.count(a)
    assert n == 1, (n, a[:70])
    s = s.replace(a, b)
open(out, "w").write(s)
print("patched ->", out, hashlib.md5(s.encode()).hexdigest())
