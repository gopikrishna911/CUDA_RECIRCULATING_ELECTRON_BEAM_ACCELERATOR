import numpy as np, csv, sys, os
D=dict(
 M1   =dict(rho=99.2, rb=97.2, B=190., psi=5.5, R=(49.2,149.2,174.2,219.2), far=111.0, half=5.),
 M2   =dict(rho=172.2,rb=167.7,B=198., psi=8.5, R=(112.2,232.2,257.2,302.2), far=58.5, half=9.),
 M3M9 =dict(rho=172.2,rb=170.5,B=198., psi=9.0, R=(112.2,232.2,257.2,302.2), far=75.0, half=9.))
G_STAND=10.; MU_RIN=25.; MU_ROUT=28.; OVER=5.; NSEG=48; COIL_W=25.; MAXSEG=1.5   # mm
def dens(P,maxseg=MAXSEG):
    out=[P[0]]
    for a,b in zip(P[:-1],P[1:]):
        n=max(1,int(np.ceil(np.hypot(*(b-a))/maxseg)))
        for k in range(1,n+1): out.append(a+(b-a)*k/n)
    return np.array(out)
def arc(R,t0,t1):
    n=max(2,int(np.ceil(abs(t1-t0)*R/MAXSEG))+1); t=np.linspace(t0,t1,n); return np.column_stack([R*np.cos(t),R*np.sin(t)])
def face_t(rho,psi,R): c=np.cos(psi); return -rho*c+np.sqrt(rho*rho*c*c-rho*rho+R*R)
def face_pt(p,R,end):
    rho,psi,B=p['rho'],np.radians(p['psi']),np.radians(p['B']); t=face_t(rho,psi,R)
    if end=='in': return np.array([rho+t*np.cos(psi),t*np.sin(psi)])
    F=rho*np.array([np.cos(B),np.sin(B)]); U=np.array([np.cos(B-psi),np.sin(B-psi)]); return F+t*U
def sector(p,Ra,Rb):
    ai,ao=face_pt(p,Ra,'in'),face_pt(p,Ra,'out'); bi,bo=face_pt(p,Rb,'in'),face_pt(p,Rb,'out')
    th=lambda q: np.arctan2(q[1],q[0])%(2*np.pi) if q[1]>=0 or q[0]<0 else np.arctan2(q[1],q[0])
    t_ai,t_ao,t_bi,t_bo=(np.arctan2(q[1],q[0]) for q in (ai,ao,bi,bo))
    t_ao=t_ao%(2*np.pi); t_bo=t_bo%(2*np.pi)
    P=np.vstack([arc(Ra,t_ai,t_ao),dens(np.array([ao,bo]))[1:],arc(Rb,t_bo,t_bi)[1:],dens(np.array([bi,ai]))[1:]])
    return P
def mirror(p,P):
    B=np.radians(p['B']); M=np.array([[np.cos(B),np.sin(B)],[np.sin(B),-np.cos(B)]]); return P@M.T
def sleeve_in(p,a):
    rho,rb,psi,far=p['rho'],p['rb'],np.radians(p['psi']),p['far']
    O=np.array([rho+G_STAND*np.sin(psi),-G_STAND*np.cos(psi)]); U=np.array([np.cos(psi),np.sin(psi)])
    def ycut(x): s=(x-O[0])/U[0]; return O[1]+s*U[1]
    P=np.array([[rb+a,-far],[rb+a,ycut(rb+a)],[rb-a,ycut(rb-a)],[rb-a,-far],[rb+a,-far]])
    return dens(P)
def coil_path(p):
    R2,R3,R4=p['R'][1],p['R'][2],p['R'][3]; Rin=(R2+R3)/2; Rout=R4+17; th0,th1=-OVER,p['B']+OVER
    th=np.radians(th0+(th1-th0)*np.arange(NSEG+1)/NSEG)
    P=np.vstack([np.column_stack([Rin*np.cos(th),Rin*np.sin(th)]),np.column_stack([Rout*np.cos(th[::-1]),Rout*np.sin(th[::-1])]),[[Rin*np.cos(th[0]),Rin*np.sin(th[0])]]])
    return dens(P),Rin,Rout,np.radians(th0),np.radians(th1)
def coil_band(Rin,Rout,t0,t1,side):
    h=COIL_W/2
    if side=='outer': ra,rb_,da,db=Rin-h,Rout+h,-h,+h          # offset away from the enclosed region
    else:            ra,rb_,da,db=Rin+h,Rout-h,+h,-h
    # end lines: parallel to the radial lines at t0 (signed offset da) and t1 (db)
    a0=t0+np.arcsin(da/ra); a1=t1+np.arcsin(db/ra); b0=t0+np.arcsin(da/rb_); b1=t1+np.arcsin(db/rb_)
    P=np.vstack([arc(ra,a0,a1),dens(np.array([[ra*np.cos(a1),ra*np.sin(a1)],[rb_*np.cos(b1),rb_*np.sin(b1)]]))[1:],
                 arc(rb_,b1,b0)[1:],dens(np.array([[rb_*np.cos(b0),rb_*np.sin(b0)],[ra*np.cos(a0),ra*np.sin(a0)]]))[1:]])
    return P
def to_local(p,P): return np.column_stack([P[:,1],p['rb']-P[:,0]])/1000.   # x = Y_cst, y = rho_b - X_cst, metres
def build(name):
    p=D[name]; R1,R2,R3,R4=p['R']; parts=[]
    parts+= [('yoke',0,sector(p,R1,R4)),('yoke',1,sector(p,R2,R3)),('pole',0,sector(p,R1,R2))]
    cp,Rin,Rout,t0,t1=coil_path(p)
    parts+= [('coil',0,cp),('coil',1,coil_band(Rin,Rout,t0,t1,'outer')),('coil',2,coil_band(Rin,Rout,t0,t1,'inner'))]
    for part,a in (('sleeve',MU_ROUT),('pipe',MU_RIN)):
        s=sleeve_in(p,a); parts+= [(part,0,s),(part,1,mirror(p,s))]
    out=[]
    for part,piece,P in parts:
        P=np.asarray(P)
        if np.hypot(*(P[0]-P[-1]))>1e-9: P=np.vstack([P,P[:1]])
        out.append((part,piece,to_local(p,P)))
    return p,out
if __name__=="__main__":
    for name,fn in (('M1','outline_M1.csv'),('M2','outline_M2.csv'),('M3M9','outline_M3-M9.csv')):
        p,out=build(name)
        with open(fn,'w',newline='') as fh:
            w=csv.writer(fh); w.writerow(['part','piece','x_m','y_m'])
            for part,piece,P in out:
                for x,y in P: w.writerow([part,piece,"%.6f"%x,"%.6f"%y])
        print(fn, sum(len(P) for _,_,P in out),"points;", ", ".join("%s%d:%d"%(a,b,len(P)) for a,b,P in out))
