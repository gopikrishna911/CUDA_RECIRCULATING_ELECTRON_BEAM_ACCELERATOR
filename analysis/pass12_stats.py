# pass12_stats.py -- passes 1-2 of a two-pass run at the exit and centre planes: macroparticles kept, energy, rms sizes,
# normalised rms emittances and mean arrival time. Gives the tracker column of the CST comparison (Sec. VII D,
# Table VIII) from the dumps of runs/cst_compare_runs.sh.
# Usage (in the folder with the dumps): python3 ../analysis/pass12_stats.py <dump prefix> <macroparticles injected>
import numpy as np, sys, glob
C=299792458.0; MC2=510.99895
def read_dump(fn):
    with open(fn,'rb') as f:
        n,ncol=np.fromfile(f,dtype=np.int32,count=2); az,trf=np.fromfile(f,dtype=np.float64,count=2)
        r=np.fromfile(f,dtype=np.float64,count=int(n)*int(ncol)).reshape(int(n),int(ncol))
    return r, az, trf
def emit(u,pu):
    du,dp=u-u.mean(),pu-pu.mean(); return np.sqrt(max((du*du).mean()*(dp*dp).mean()-(du*dp).mean()**2,0))
pre=sys.argv[1]; ninj=int(sys.argv[2])
for p in (1,2):
    r,az,trf=read_dump('%s_p%02d_exit.bin'%(pre,p))
    KE,y,yp,z,zp,t=r.T; g=1+KE/MC2; bg=np.sqrt(g**2-1); nrm=np.sqrt(1+yp**2+zp**2)
    py,pz=bg*yp/nrm,bg*zp/nrm
    print('pass %d exit (azimuth %.1f): N %d (%.2f %% of %d)  KE %.1f +- %.1f keV  y_rms %.2f z_rms %.2f mm  <y> %.2f mm  eps_n y %.2f z %.2f mm mrad  t %.3f +- %.3f ns' %
          (p, az, len(KE), 100*len(KE)/ninj, ninj, KE.mean(), KE.std(), y.std()*1e3, z.std()*1e3, y.mean()*1e3, emit(y,py)*1e6, emit(z,pz)*1e6, t.mean()*1e9, t.std()*1e9))
C = 299792458.0
for p in (1, 2):
    r, az, trf = read_dump('%s_p%02d_centre.bin' % (pre, p))
    t, y, z, ux, uy, uz = r.T
    px, py, pz = ux/C, uy/C, uz/C; KE = (np.sqrt(1+px**2+py**2+pz**2)-1)*MC2
    print('pass %d centre: N %d (%.2f %%)  KE %.1f +- %.1f keV  y_rms %.2f z_rms %.2f mm  eps_n y %.2f z %.2f  t %.3f +- %.3f ns' %
          (p, len(t), 100*len(t)/ninj, KE.mean(), KE.std(), y.std()*1e3, z.std()*1e3, emit(y, py)*1e6, emit(z, pz)*1e6, t.mean()*1e9, t.std()*1e9))
