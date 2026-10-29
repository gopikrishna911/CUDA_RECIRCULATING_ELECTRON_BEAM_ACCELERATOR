"""make_aperture_tables.py -- correction fields at a beam aperture, for the tracker.

Solves the axisymmetric quasi-static potential around one circular hole (radius Rh, wall
thickness t) for two geometries, with a uniform normal field E0 = 1 far on the cavity side:
   geometry 0  OUTER WALL      : hole into a pipe of radius Rp
   geometry 1  INNER CONDUCTOR : hole into open field-free space
and tabulates the CORRECTION the tracker must add to the no-hole field it already has:
   dEs = Es_true - Es_nohole,   dEr = Er_true      (Es_nohole = E0 for s < 0, 0 beyond)
Local frame: s along the hole axis, 0 at the cavity-side wall face, s < 0 in the cavity;
rho = distance from the hole axis. Normalised to E0 = +1 along +s.
Writes aperture_fields.bin (float32 tables) for the tracker.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, struct, time, sys

def solve(Rh, t, Rp, h, L, Rmax):
    ns=int(round(2*L/h))+1; nr=int(round(Rmax/h))+1
    s=-L+h*np.arange(ns); r=h*np.arange(nr); S,R=np.meshgrid(s,r,indexing='ij'); eps=1e-9
    cond=(S>=-eps)&(S<=t+eps)&(R>=Rh-eps)
    if Rp is not None: cond|=(S>t+eps)&(R>=Rp-eps)
    fixed=cond.copy(); val=np.zeros((ns,nr))
    fixed[0,:]=True; val[0,:]=L
    m=(R>=Rmax-eps)&(S<0); fixed|=m; val[m]=-S[m]
    fixed[-1,:]=True
    m=(R>=Rmax-eps)&(S>t); fixed|=m
    unk=~fixed; n=int(unk.sum()); idx=-np.ones((ns,nr),np.int64); idx[unk]=np.arange(n)
    I,J=np.nonzero(unk); k=idx[I,J]
    rows=[k]; cols=[k]; data=[np.where(J==0,-6.0,-4.0)]; b=np.zeros(n)
    def nb(di,dj,w):
        ii=I+di; jj=np.abs(J+dj)                      # axis mirror handled by weights below
        f=fixed[ii,jj]
        np.add.at(b,k[f],-w[f]*val[ii[f],jj[f]])
        rows.append(k[~f]); cols.append(idx[ii[~f],jj[~f]]); data.append(w[~f])
    one=np.ones_like(k,dtype=float); rr=np.where(J>0,r[J],1.0)
    nb(+1,0,one); nb(-1,0,one)
    wp=np.where(J==0,4.0,1.0+h/(2*rr)); nb(0,+1,wp)
    wm=np.where(J==0,0.0,1.0-h/(2*rr)); sel=J>0
    I0,J0,k0=I,J,k                                     # rho-minus neighbour only off-axis
    I,J,k=I0[sel],J0[sel],k0[sel]; nb(0,-1,wm[sel]); I,J,k=I0,J0,k0
    A=sp.csr_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n))
    phi=val.copy(); phi[unk]=spl.spsolve(A,b)
    Es=-np.gradient(phi,h,axis=0); Er=-np.gradient(phi,h,axis=1); Er[:,0]=0.0
    return s,r,phi,Es,Er,cond

h=0.25; L=150.0; RMAX=150.0; S_TAB=100.0; R_TAB=25.0; TAPER=10.0
Rh,t,Rp=20.0,3.0,25.0
tabs=[]
for g,(name,rp) in enumerate([("OUTER WALL (hole into 25 mm pipe)",Rp),("INNER CONDUCTOR (hole into open interior)",None)]):
    t0=time.time(); s,r,phi,Es,Er,cond=solve(Rh,t,rp,h,L,RMAX)
    dEs=Es-np.where(s[:,None]<0,1.0,0.0); dEr=Er.copy()
    dEs[cond]=0.0; dEr[cond]=0.0                       # inside metal: no correction
    i0=np.searchsorted(s,-S_TAB-1e-9); i1=np.searchsorted(s,S_TAB+1e-9); j1=int(round(R_TAB/h))+1
    ss=s[i0:i1]; dEs_t=dEs[i0:i1,:j1].copy(); dEr_t=dEr[i0:i1,:j1].copy()
    w=np.ones_like(ss); edge=np.abs(ss)>S_TAB-TAPER
    w[edge]=0.5*(1+np.cos(np.pi*(np.abs(ss[edge])-(S_TAB-TAPER))/TAPER))
    dEs_t*=w[:,None]; dEr_t*=w[:,None]
    # lens check: integral of the tabulated correction E_rho over s, per unit rho -> E0/2 = 0.5
    K=[np.trapezoid(dEr_t[:,int(round(q/h))],ss)/q for q in (2,10,18)]
    Kfull=np.trapezoid(Er[:,int(round(10/h))],s)/10
    print(f"{name}: solved in {time.time()-t0:.0f} s")
    print(f"   lens integral / rho, full solve {Kfull:.4f};  table (+-{S_TAB:.0f} mm, tapered) at rho 2/10/18 mm: "
          f"{K[0]:.4f} {K[1]:.4f} {K[2]:.4f}   (exact 0.5000)")
    tabs.append((dEs_t.astype(np.float32),dEr_t.astype(np.float32)))
ns,nr=tabs[0][0].shape
with open("aperture_fields.bin","wb") as f:
    f.write(struct.pack("<II",0xA9E7F001,1)); f.write(struct.pack("<ii",ns,nr))
    f.write(struct.pack("<6d",float(ss[0])*1e-3,h*1e-3,h*1e-3,Rh*1e-3,t*1e-3,Rp*1e-3))
    for dEs_t,dEr_t in tabs: f.write(dEs_t.tobytes()); f.write(dEr_t.tobytes())
print(f"wrote aperture_fields.bin: {ns} x {nr} per table, s {ss[0]:.1f}..{ss[-1]:.1f} mm, rho 0..{R_TAB:.0f} mm, 4 tables (float32)")
