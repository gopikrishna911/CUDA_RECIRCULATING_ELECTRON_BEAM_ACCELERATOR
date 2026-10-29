import numpy as np
from scipy.interpolate import RegularGridInterpolator
class CurvedGG:
    """Curved-frame field model on a tube of radius R around the beam path.
    CurvedGG(fn) for files that carry their geometry; CurvedGG(fn, RB, BEND, E, kappa) for the first M1 file.
    B(x, y, z): mm in, Tesla out, lab frame of the CST maps. Valid for r < R around the path.
    Axis fix (Oct 24): inside the innermost radial node (0.25 mm) the field is interpolated linearly through
    the axis instead of being held at the node value, which stepped Bu across the axis."""
    def __init__(self,fn,RB=None,BEND=None,E=None,kappa=None,NPHI=64):
        d=np.load(fn); psi=d['psi'].astype(float); self.rr=d['rr']; self.ss=d['ss']; self.R=float(d['R'])
        self.RB=float(d['RB']) if 'RB' in d.files else RB; self.BEND=float(d['BEND']) if 'BEND' in d.files else BEND
        self.E=float(d['E']) if 'E' in d.files else E
        self.B0ref=float(d['B0ref']) if 'B0ref' in d.files else np.nan
        self.ARC=self.RB*self.BEND; self.XF=self.E+self.ARC
        self.kap=d['kap'] if 'kap' in d.files else np.where((self.ss>=self.E)&(self.ss<=self.XF),1/self.RB if kappa is None else kappa,0.)
        self.ue=np.array([np.cos(self.BEND),np.sin(self.BEND)]); self.te=np.array([-np.sin(self.BEND),np.cos(self.BEND)]); self.pe=self.RB*self.ue
        NR,NP,NS=psi.shape; L=(self.ss[1]-self.ss[0])*NS; dr=self.rr[1]-self.rr[0]
        F=np.fft.fft(psi,axis=1); Fu=np.zeros((NR,NPHI,NS),complex); h=NP//2
        Fu[:,:h]=F[:,:h]; Fu[:,-h+1:]=F[:,-h+1:]; Fu[:,h]=0.5*F[:,h]; Fu[:,-h]=0.5*F[:,h]
        psi=np.real(np.fft.ifft(Fu,axis=1))*NPHI/NP; self.ph=np.arange(NPHI)*2*np.pi/NPHI
        kk=2*np.pi*np.fft.fftfreq(NS,L/NS); mm=np.fft.fftfreq(NPHI,1/NPHI)
        dps=np.real(np.fft.ifft((1j*kk)[None,None,:]*np.fft.fft(psi,axis=2),axis=2))
        dpp=np.real(np.fft.ifft((1j*mm)[None,:,None]*np.fft.fft(psi,axis=1),axis=1))
        dpr=np.gradient(psi,dr,axis=0,edge_order=2)
        Br=-dpr; Bp=-dpp/self.rr[:,None,None]; Bs=-dps
        c=np.cos(self.ph)[None,:,None]; s=np.sin(self.ph)[None,:,None]
        phx=np.r_[self.ph,2*np.pi]; pad=lambda a: np.concatenate([a,a[:,:1,:]],axis=1)
        self.itp=RegularGridInterpolator((self.rr,phx,self.ss),np.stack([pad(Br*c-Bp*s),pad(Br*s+Bp*c),pad(Bs)],-1).astype(np.float32),bounds_error=False,fill_value=None)
    def _local(self,x,y):
        ph=np.degrees(np.arctan2(y,x)); ph=np.where(ph<-90,ph+360,ph); r=np.hypot(x,y)
        bd=np.degrees(self.BEND); inb=(ph>=0)&(ph<=bd); ent=ph<0
        s=np.where(inb,self.E+np.radians(ph)*self.RB,np.where(ent,self.E+y,self.XF+(x-self.pe[0])*self.te[0]+(y-self.pe[1])*self.te[1]))
        u=np.where(inb,r-self.RB,np.where(ent,x-self.RB,(x-self.pe[0])*self.ue[0]+(y-self.pe[1])*self.ue[1]))
        th=np.radians(ph)
        ur=np.where(inb,np.cos(th),np.where(ent,1.,self.ue[0])); ui=np.where(inb,np.sin(th),np.where(ent,0.,self.ue[1]))
        tr=np.where(inb,-np.sin(th),np.where(ent,0.,self.te[0])); ti=np.where(inb,np.cos(th),np.where(ent,1.,self.te[1]))
        return s,u,ur,ui,tr,ti
    def B(self,x,y,z):
        x,y,z=(np.atleast_1d(np.asarray(a,float)) for a in (x,y,z))
        s,u,ur,ui,tr,ti=self._local(x,y)
        r_true=np.hypot(u,z); phi=np.mod(np.arctan2(z,u),2*np.pi); r0=self.rr[0]
        r=np.clip(r_true,r0,self.rr[-1])
        b=self.itp(np.column_stack([r,phi,s])).astype(float)
        inner=r_true<r0
        if inner.any():
            # inside the innermost ring: linear interpolation through the axis from the opposite ring points,
            # B = (B+ + B-)/2 + (r/r0)(B+ - B-)/2 -- exact for the dipole and gradient terms, continuous at r = 0
            si=s[inner]; pi_=phi[inner]
            bp=self.itp(np.column_stack([np.full(si.size,r0),pi_,si])).astype(float)
            bm=self.itp(np.column_stack([np.full(si.size,r0),np.mod(pi_+np.pi,2*np.pi),si])).astype(float)
            b[inner]=0.5*(bp+bm)+(r_true[inner]/r0)[:,None]*0.5*(bp-bm)
        k=np.interp(s,self.ss,self.kap); Bs=b[:,2]/(1+k*u)
        return b[:,0]*ur+Bs*tr, b[:,0]*ui+Bs*ti, b[:,1]
