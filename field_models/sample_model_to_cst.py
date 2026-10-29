"""Sample a curved-frame model onto a grid and write it in CST ASCII export format (half model, z >= 0),
so the tracker's existing CST converter turns it into a .mag file.

Grid: either copy the node set of an existing CST export (--like) or give a box and step (--box, --step).
Uses dipole_model_curved_axisfix.py (Appendix A). Field at the reference excitation, in tesla.

  python sample_model_to_cst.py --model m39e90_curved.npz --like M3M9_map_fine_2mm.txt --out m3g_e9_0x.txt
  python sample_model_to_cst.py --model m2e85_curved.npz  --box -215 215 -199.5 214.5 0 40 --step 2 --out m2g_e8_5x.txt
  python sample_model_to_cst.py --model m1e55_curved.npz --m1 --box -132 132 -180 180 0 64 --step 1 --out m1g_e5_5x.txt

--m1 supplies M1's geometry, which its first-generation file does not store (rho_b 97.2 mm, 190 deg, face at s = 140).
Outside 20 mm from the design orbit the evaluator holds its boundary value; those nodes are outside the model's validity.
"""
import argparse, numpy as np, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from dipole_model_curved_axisfix import CurvedGG
ap=argparse.ArgumentParser()
ap.add_argument('--model',required=True); ap.add_argument('--out',required=True); ap.add_argument('--m1',action='store_true')
ap.add_argument('--like'); ap.add_argument('--box',nargs=6,type=float); ap.add_argument('--step',type=float)
a=ap.parse_args()
f=CurvedGG(a.model,97.2,np.radians(190.),140.,1/97.2) if a.m1 else CurvedGG(a.model)
if a.like:
    try:
        import pandas as pd; xyz=pd.read_csv(a.like,sep=r'\s+',skiprows=2,header=None,usecols=[0,1,2],dtype=float).values
    except ImportError: xyz=np.loadtxt(a.like,skiprows=2,usecols=(0,1,2))
    ux,uy,uz=(np.unique(xyz[:,i]) for i in range(3)); del xyz
else:
    x0,x1,y0,y1,z0,z1=a.box; h=a.step
    ux=np.arange(x0,x1+h/2,h); uy=np.arange(y0,y1+h/2,h); uz=np.arange(max(z0,0.),z1+h/2,h)
n=ux.size*uy.size*uz.size; print("grid %d x %d x %d = %d nodes"%(ux.size,uy.size,uz.size,n),flush=True)
with open(a.out,'w') as fh:
    fh.write("%17s%17s%17s%17s%17s%17s\n"%("x [mm]","y [mm]","z [mm]","x [V.s/m^2]","y [V.s/m^2]","z [V.s/m^2]"))
    fh.write("-"*102+"\n")
    X,Y=np.meshgrid(ux,uy,indexing='xy')                 # CST order: x fastest, then y, then z
    X=X.ravel(); Y=Y.ravel()
    for z in uz:
        bx,by,bz=f.B(X,Y,np.full(X.size,z))
        np.savetxt(fh,np.column_stack([X,Y,np.full(X.size,z),bx,by,bz]),fmt=['%17g','%17g','%17g','%17.8g','%17.8g','%17.8g'],delimiter='')
print("written",a.out,flush=True)
