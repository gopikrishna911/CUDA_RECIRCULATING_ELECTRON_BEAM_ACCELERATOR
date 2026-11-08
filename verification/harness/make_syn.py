# Ten synthetic centre dumps, same recipe as the original harness (seed 7, 1500 particles per pass).
import sys, numpy as np
out = sys.argv[1]
C=299792458.0; TRF=1.0/(6.749283e8/(2*np.pi)); MC2=510998.95
rng=np.random.default_rng(7)
for k in range(1,11):
    n=1500
    KE=477e3+965e3*(k-1)
    g=1+KE/MC2; bet=np.sqrt(1-1/g**2); u0=g*bet*C
    y=rng.normal(0,5e-3,n); z=rng.normal(0,6e-3,n)
    ux=u0*(1+rng.normal(0,2e-3,n)); uy=u0*rng.normal(0,2e-3,n); uz=u0*rng.normal(0,3e-3,n)
    t=20e-9+(k-1)*TRF+rng.normal(0,0.45e-9,n)
    az=np.radians(0 if k==1 else 10+18*(k-2))
    rows=np.stack([t,y,z,ux,uy,uz],1)
    with open(f"{out}/syn_p{k:02d}_centre.bin","wb") as f:
        np.array([n,6],dtype=np.int32).tofile(f); np.array([az,TRF],dtype=np.float64).tofile(f); rows.astype(np.float64).tofile(f)
print("wrote 10 synthetic centre dumps in", out)
