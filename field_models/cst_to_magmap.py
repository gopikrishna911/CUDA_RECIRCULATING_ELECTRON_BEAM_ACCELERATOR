#!/usr/bin/env python3
"""
cst_to_magmap.py -- convert a CST ASCII B-field export into the tracker's
.mag binary format (see magnet_fieldio.py).

Handles the CST field-monitor format where field columns are labelled by axis
(x/y/z) and unit [V.s/m^2] (= Wb/m^2 = Tesla), the same as the position columns
but with a different unit. Columns are classified by UNIT, not just axis letter.

Robust to: delimiter (whitespace/comma/semicolon/tab); column order (identified
from header); point ordering in the file (each value placed at its own x,y,z);
position units (mm/cm/m); field units (T, V.s/m^2, Wb/m^2, Gauss, A/m).

REQUIREMENTS on the export: a REGULAR uniform grid; must span the full beam path.

FRAME: tracker wants the magnet-LOCAL frame (origin = entrance on the design
orbit; +x = entrance beam direction; +z vertical). For the M1 CST map (origin at
bend centre, entrance (163,0,0) mm going +Y, CCW 198 deg):
    --origin 163 0 0 --rot-deg 90
translates to the entrance and rotates +Y -> +x_local (grid stays axis-aligned).

USAGE:
    python3 cst_to_magmap.py M1_export.txt magnet1.mag --origin 163 0 0 --rot-deg 90

HALF-MODEL EXPORTS (--half-z).  A CST export covering z >= 0 only must be
mirrored before the tracker can use it: magnet_field.h returns ZERO field
outside the grid, so an unmirrored half-model leaves every particle below the
median plane with no magnet at all.  --half-z does three things:
    1. zeroes Bx, By on z = 0.  By median-plane symmetry they are exactly zero
       there; CST's exported layer carries ~1 G of spurious in-plane field,
       which would otherwise act as a vertical steering kick on the whole beam.
    2. mirrors to z < 0 with the dipole parities: Bz EVEN in z, Bx and By ODD.
    3. checks the sign of Bz on the median plane.  The tracker needs Bz > 0
       (electron, v = +x, orbit curving toward +y).  A negative sign means the
       CST coil current runs the other way; fix with --bscale -1.

M2-M9 (bend centre at origin, entrance at (172.2, 0, 0) mm going +Y):
    python3 cst_to_magmap.py M2_map_bare_2007_mu_e3_1.txt m2_e3_1.mag \
            --origin 172.2 0 0 --rot-deg 90 --half-z
"""
import sys, re, argparse
import numpy as np
import magnet_fieldio as mio

LEN_UNITS = {'mm':1e-3,'cm':1e-2,'m':1.0,'meter':1.0,'metre':1.0,'um':1e-6}

def field_unit(u):
    """return (canonical_unit, scale_to_Tesla) or (None,None)."""
    u = u.replace(' ','')
    if u in ('t','tesla'): return ('T',1.0)
    if any(k in u for k in ('v.s/m','vs/m','v*s/m','wb/m','weber/m')): return ('T',1.0)
    if u in ('g','gauss'): return ('T',1e-4)
    if 'a/m' in u: return ('A/m',None)
    return (None,None)

def sniff_delimiter(line):
    for d in [';', ',', '\t']:
        if d in line: return d
    return None

def merge_unit_tokens(toks):
    out=[]
    for t in toks:
        if re.fullmatch(r'[\[\(].*[\]\)]', t) and out: out[-1]=out[-1]+' '+t
        else: out.append(t)
    return out

def looks_like_header(ln):
    low=ln.lower()
    has_xyz = ('x' in low and 'y' in low and 'z' in low)
    has_field = any(k in low for k in ('v.s/m','vs/m','wb/m','weber','tesla','[t]','a/m','gauss',
                                       'bx','by','bz','hx','hy','hz'))
    has_pos = any(k in low for k in ('[mm]','(mm)','[cm]','[m]','[um]'))
    nums = re.findall(r'[-+]?\d*\.\d+[eE][-+]?\d+|[-+]?\d+\.\d+', ln)
    return has_xyz and (has_field or has_pos) and len(nums)<=2

def find_header(lines):
    for i,ln in enumerate(lines[:60]):
        if looks_like_header(ln):
            delim=sniff_delimiter(ln)
            toks=[t.strip().strip('"').strip("'") for t in (ln.split(delim) if delim else ln.split())]
            toks=[t for t in toks if t]
            toks=merge_unit_tokens(toks)
            return i,toks,delim
    return None,None,None

def classify_columns(tokens):
    idx={}; pos_scale=1.0; pos_unit='m'; b_scale=1.0; b_unit='unknown'
    for j,t in enumerate(tokens):
        tl=t.lower().replace(' ','')
        m=re.search(r'[\[\(]([^\]\)]*)[\]\)]',tl)
        unit=m.group(1) if m else ''
        base=re.split(r'[\[\(]',tl)[0]
        # axis letter: bare x/y/z, or b/h-prefixed
        axl=None
        if base and base[-1] in 'xyz' and (len(base)==1 or base[0] in 'bh'):
            axl=base[-1]
        elif base in ('posx','xpos'): axl='x'
        elif base in ('posy','ypos'): axl='y'
        elif base in ('posz','zpos'): axl='z'
        if axl is None: continue
        lu=LEN_UNITS.get(unit); fu,fs=field_unit(unit)
        if lu is not None:
            idx[axl]=j; pos_scale=lu; pos_unit=unit
        elif fu is not None:
            idx['B'+axl]=j; b_unit=fu; b_scale=(fs if fs is not None else 1.0)
        elif base[0] in 'bh':
            idx['B'+axl]=j
        else:  # bare axis, ambiguous -> position first, then field
            if axl not in idx: idx[axl]=j
            elif 'B'+axl not in idx: idx['B'+axl]=j
    return idx, pos_scale, pos_unit, b_scale, b_unit

def parse_cst_ascii(path):
    with open(path,'r',errors='ignore') as f: lines=f.readlines()
    hi,toks,delim=find_header(lines)
    need=['x','y','z','Bx','By','Bz']
    if hi is None:
        # fallback: no header; assume 6 cols x,y,z,Bx,By,Bz, mm + Tesla
        idx={k:i for i,k in enumerate(need)}
        pos_scale,pos_unit,b_scale,b_unit=1e-3,'mm(assumed)',1.0,'T(assumed)'
        start=0; delim=None
        print("WARNING: no header found; assuming columns x,y,z,Bx,By,Bz in mm + Tesla.")
    else:
        idx,pos_scale,pos_unit,b_scale,b_unit=classify_columns(toks)
        missing=[k for k in need if k not in idx]
        if missing: raise ValueError(f"missing columns {missing}; header tokens={toks}")
        start=hi+1
    rows=[]
    for ln in lines[start:]:
        s=ln.strip()
        if not s or set(s)<=set('-=_ \t'): continue
        parts=ln.split(delim) if delim else ln.split()
        try: vals=[float(parts[idx[k]]) for k in need]
        except (ValueError,IndexError): continue
        rows.append(vals)
    if not rows: raise ValueError("no numeric data rows parsed")
    a=np.asarray(rows,float)
    return dict(x=a[:,0],y=a[:,1],z=a[:,2],Bx=a[:,3],By=a[:,4],Bz=a[:,5],
                pos_scale=pos_scale,pos_unit=pos_unit,b_scale=b_scale,b_unit=b_unit,header=toks)

def apply_frame(x,y,z,Bx,By,Bz,origin_m,rot_deg):
    xm=x-origin_m[0]; ym=y-origin_m[1]; zm=z-origin_m[2]
    th=np.radians(rot_deg); c,s=np.cos(th),np.sin(th)
    xr=c*xm+s*ym; yr=-s*xm+c*ym; zr=zm
    Bxr=c*Bx+s*By; Byr=-s*Bx+c*By; Bzr=Bz
    return xr,yr,zr,Bxr,Byr,Bzr

def to_regular_grid(x,y,z,Bx,By,Bz,tol=1e-6):
    def axis(v): return np.unique(np.round(v/tol)*tol)
    xs,ys,zs=axis(x),axis(y),axis(z)
    def sp(u,nm):
        if len(u)<2: raise ValueError(f"{nm} has <2 unique values (grid degenerate)")
        d=np.diff(u)
        if (d.max()-d.min())/d.mean()>1e-3:
            raise ValueError(f"{nm} not uniform ({d.min():.3e}..{d.max():.3e} m); re-export on a regular grid")
        return d.mean()
    dx,dy,dz=sp(xs,'x'),sp(ys,'y'),sp(zs,'z'); nx,ny,nz=len(xs),len(ys),len(zs)
    x0,y0,z0=xs[0],ys[0],zs[0]
    BX=np.full((nx,ny,nz),np.nan);BY=np.full_like(BX,np.nan);BZ=np.full_like(BX,np.nan)
    xi=np.round((x-x0)/dx).astype(int);yi=np.round((y-y0)/dy).astype(int);zi=np.round((z-z0)/dz).astype(int)
    BX[xi,yi,zi]=Bx;BY[xi,yi,zi]=By;BZ[xi,yi,zi]=Bz
    nmiss=int(np.isnan(BX).sum())
    if nmiss:
        print(f"WARNING: {nmiss}/{nx*ny*nz} grid points missing -> filled 0.")
        BX=np.nan_to_num(BX);BY=np.nan_to_num(BY);BZ=np.nan_to_num(BZ)
    return dict(nx=nx,ny=ny,nz=nz,x0=x0,y0=y0,z0=z0,dx=dx,dy=dy,dz=dz,Bx=BX,By=BY,Bz=BZ)

def mirror_half_z(g):
    """z >= 0 grid -> full grid.  Bz even, Bx/By odd; Bx=By=0 on z=0."""
    if abs(g['z0'])>0.25*g['dz']:
        raise ValueError(f"--half-z needs the grid to start at z=0; it starts at "
                         f"z={g['z0']*1e3:.3f} mm. Is this really a half-model export?")
    Bx,By,Bz=g['Bx'],g['By'],g['Bz']
    resid=max(abs(Bx[:,:,0]).max(),abs(By[:,:,0]).max())
    print(f"median plane: max in-plane |B| before zeroing = {resid*1e4:.3f} G "
          f"(should be 0 by symmetry)")
    Bx=Bx.copy(); By=By.copy(); Bx[:,:,0]=0.0; By[:,:,0]=0.0
    g['Bz']=np.concatenate([ Bz[:,:,:0:-1], Bz],axis=2)   # even
    g['Bx']=np.concatenate([-Bx[:,:,:0:-1], Bx],axis=2)   # odd
    g['By']=np.concatenate([-By[:,:,:0:-1], By],axis=2)   # odd
    g['z0']=-(g['nz']-1)*g['dz']; g['nz']=2*g['nz']-1
    print(f"mirrored: nz -> {g['nz']}, z from {g['z0']*1e3:.1f} to {-g['z0']*1e3:.1f} mm")
    return g

def pipe_mask(g,rho,theta_deg,r_pipe):
    """Zero B outside the beam pipe, i.e. further than r_pipe from the design
    orbit.  A CST export includes the field INSIDE magnetic material -- the
    MuMetal sleeve wall reaches ~0.8 T right at the 25 mm aperture edge -- and
    trilinear interpolation on a coarse grid leaks it into the beam region.
    This is what the M1 map's converter already did (model_to_magmap: 'zeroed
    N nodes outside the 25 mm pipe').  Tracker frame: entrance at the origin
    travelling +x, bend centre at (0, rho), sweeping theta."""
    th=np.radians(theta_deg)
    X=g['x0']+np.arange(g['nx'])*g['dx']; Y=g['y0']+np.arange(g['ny'])*g['dy']
    Z=g['z0']+np.arange(g['nz'])*g['dz']
    X,Y,Z=np.meshgrid(X,Y,Z,indexing='ij')
    a=np.arctan2(X,rho-Y); a=np.where(a<-np.pi/2,a+2*np.pi,a)   # angle swept
    ex=np.array([rho*np.sin(th),rho*(1-np.cos(th))]); nrm=np.array([-np.sin(th),np.cos(th)])
    u=np.where((a>=0)&(a<=th), np.hypot(X,Y-rho)-rho,           # body
      np.where(a<0, Y,                                          # entrance drift
               (X-ex[0])*nrm[0]+(Y-ex[1])*nrm[1]))              # exit drift
    r=np.hypot(u,Z); out=r>r_pipe
    peak=max(abs(g['Bx'][out]).max(),abs(g['By'][out]).max(),abs(g['Bz'][out]).max()) if out.any() else 0
    for k in ('Bx','By','Bz'): g[k]=np.where(out,0.0,g[k])
    print(f"pipe mask r > {r_pipe*1e3:.1f} mm: zeroed {out.sum():,} of {out.size:,} nodes "
          f"({100*out.mean():.1f}%), largest field removed {peak*1e4:.0f} G")
    # Where is the strongest field that SURVIVED?  Inside the pipe a dipole's
    # field is of order B0; anything several times larger is magnetic material
    # the radius cut missed (e.g. sleeve wall offset from the design orbit).
    Bm=np.sqrt(g['Bx']**2+g['By']**2+g['Bz']**2)
    k=np.unravel_index(np.argmax(Bm),Bm.shape)
    reg='body' if 0<=a[k]<=th else ('entrance drift' if a[k]<0 else 'exit drift')
    med=np.median(Bm[(~out)&(Bm>0)])
    print(f"strongest surviving field {Bm[k]*1e4:.0f} G at r = {r[k]*1e3:.1f} mm from the orbit, "
          f"z = {Z[k]*1e3:+.1f} mm, {reg}  (median inside the pipe {med*1e4:.0f} G)")
    # distance from the nearer pole face, for locating residual field
    dface=np.where((a>=0)&(a<=th), np.minimum(a,th-a)*rho,
          np.where(a<0, -X, (X-ex[0])*np.cos(th)+(Y-ex[1])*np.sin(th)))
    g['_r']=r; g['_Bm']=Bm; g['_med']=med; g['_a']=a; g['_th']=th; g['_Z']=Z; g['_df']=dface
    g['_mask']=out
    return g

def report_top(g,n=6):
    """Where do the strongest SURVIVING fields sit?  Near a pole face at large |z|
    is the pole corner (legitimate); 10-70 mm out in a drift at r ~ 25 is sleeve."""
    Bm=np.sqrt(g['Bx']**2+g['By']**2+g['Bz']**2)
    idx=np.argsort(Bm.ravel())[::-1][:n]
    a,th,r,Z,df=g['_a'],g['_th'],g['_r'],g['_Z'],g['_df']
    print(f"top {n} surviving fields (median inside pipe {g['_med']*1e4:.0f} G):")
    print("     |B| [G]   region            r [mm]   z [mm]   from nearer face [mm]")
    for i in idx:
        k=np.unravel_index(i,Bm.shape)
        reg='body' if 0<=a[k]<=th else ('entrance drift' if a[k]<0 else 'exit drift')
        print(f"    {Bm[k]*1e4:7.0f}   {reg:15s}  {r[k]*1e3:6.1f}   {Z[k]*1e3:+6.1f}   {df[k]*1e3:8.1f}")

def field_ceiling(g,bmax):
    """Zero nodes whose |B| exceeds bmax: material that survived the radius cut."""
    Bm=np.sqrt(g['Bx']**2+g['By']**2+g['Bz']**2); hit=Bm>bmax
    r=g.get('_r')
    where=(f", at r = {r[hit].min()*1e3:.1f}-{r[hit].max()*1e3:.1f} mm from the orbit" if (r is not None and hit.any()) else "")
    for k in ('Bx','By','Bz'): g[k]=np.where(hit,0.0,g[k])
    print(f"field ceiling {bmax*1e4:.0f} G: zeroed {hit.sum():,} nodes{where}")
    g['_mask']=(g['_mask']|hit) if '_mask' in g else hit
    return g

def fill_mask(g):
    """Replace every masked node with the field at its NEAREST UNMASKED node.

    Zeroing the masked region leaves a field cliff at the pipe wall, and
    trilinear interpolation on a coarse grid drags that cliff up to one cell
    INSIDE the pipe: a particle at r ~ 22-24.5 mm, alive and inside the
    aperture, sees field falling away that isn't physical.  Filling continues
    the vacuum field smoothly past the wall instead.  The tracker still kills
    at the aperture, so no particle ever sits in the filled region -- it only
    feeds the interpolation stencil of particles just inside."""
    m=g.get('_mask')
    if m is None or not m.any(): return g
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError:
        sys.exit("fill needs scipy (pip install scipy), or rerun with --zero-outside")
    idx=distance_transform_edt(m,return_distances=False,return_indices=True)
    for k in ('Bx','By','Bz'): g[k]=g[k][tuple(idx)]
    print(f"filled {m.sum():,} masked nodes from their nearest unmasked neighbour "
          f"(no field cliff at the wall)")
    return g

def check_sign(g):
    k0=int(round(-g['z0']/g['dz']))                       # index of z = 0
    mp=g['Bz'][:,:,k0]; i=np.unravel_index(np.argmax(abs(mp)),mp.shape)
    v=mp[i]
    print(f"median-plane peak Bz = {v*1e4:+.2f} G  "
          f"{'OK (Bz > 0)' if v>0 else '*** NEGATIVE -- rerun with --bscale -1 ***'}")
    return v>0

def convert(in_path,out_path,origin=(0,0,0),rot_deg=0.0,bscale=None,half_z=False,mask=None,max_field=None,zero_outside=False):
    d=parse_cst_ascii(in_path)
    print(f"parsed {len(d['x'])} points; header={d['header']}")
    print(f"position unit={d['pos_unit']} (scale {d['pos_scale']:g}), B unit={d['b_unit']} (scale {d['b_scale']:g})")
    if d['b_unit']=='A/m':
        print("WARNING: field is H (A/m), not B. Pass --bscale 1.2566e-6 (mu0) if in vacuum.")
    # to metres + Tesla
    x=d['x']*d['pos_scale']; y=d['y']*d['pos_scale']; z=d['z']*d['pos_scale']
    bs=d['b_scale'] if bscale is None else bscale
    Bx=d['Bx']*bs; By=d['By']*bs; Bz=d['Bz']*bs
    origin_m=np.asarray(origin)*d['pos_scale']   # origin given in export (position) units
    x,y,z,Bx,By,Bz=apply_frame(x,y,z,Bx,By,Bz,origin_m,rot_deg)
    g=to_regular_grid(x,y,z,Bx,By,Bz)
    if half_z:
        g=mirror_half_z(g)
    if mask is not None:
        g=pipe_mask(g,mask[0]*1e-3,mask[1],mask[2]*1e-3)
    if max_field is not None:
        g=field_ceiling(g,max_field)
    if mask is not None: report_top(g)
    if (mask is not None or max_field is not None) and not zero_outside:
        g=fill_mask(g)
    elif zero_outside:
        print("masked region left at ZERO (--zero-outside): expect a field cliff at the wall")
    for k in ('_r','_Bm','_med','_a','_th','_Z','_df','_mask'): g.pop(k,None)
    if half_z:
        # AFTER the mask: before it, the median-plane peak is the MuMetal wall
        # (~0.8 T), and the check would be testing the sleeve, not the gap field.
        if mask is None:
            print("NOTE: no --pipe-mask, so the sign check below may be reading "
                  "field inside magnetic material rather than the gap.")
        check_sign(g)
    xr=(g['x0'],g['x0']+(g['nx']-1)*g['dx']); yr=(g['y0'],g['y0']+(g['ny']-1)*g['dy']); zr=(g['z0'],g['z0']+(g['nz']-1)*g['dz'])
    print(f"grid {g['nx']}x{g['ny']}x{g['nz']}  spacing ({g['dx']*1e3:.3f},{g['dy']*1e3:.3f},{g['dz']*1e3:.3f}) mm (local frame)")
    print(f"local extents  x:[{xr[0]:.4f},{xr[1]:.4f}]  y:[{yr[0]:.4f},{yr[1]:.4f}]  z:[{zr[0]:.4f},{zr[1]:.4f}] m")
    bmax=max(abs(g['Bx']).max(),abs(g['By']).max(),abs(g['Bz']).max())
    print(f"|B|max={bmax:.5f} T  (|Bz|max={abs(g['Bz']).max():.5f} T)")
    mio.write_field(out_path,g['x0'],g['y0'],g['z0'],g['dx'],g['dy'],g['dz'],g['Bx'],g['By'],g['Bz'])
    print(f"wrote {out_path}")
    return g

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('input'); ap.add_argument('output')
    ap.add_argument('--origin',nargs=3,type=float,default=[0,0,0])
    ap.add_argument('--rot-deg',type=float,default=0.0)
    ap.add_argument('--bscale',type=float,default=None)
    ap.add_argument('--half-z',action='store_true',
                    help='export covers z>=0 only: zero Bx,By on z=0, mirror, check sign')
    ap.add_argument('--pipe-mask',nargs=3,type=float,default=None,metavar=('RHO_MM','THETA_DEG','RPIPE_MM'),
                    help='zero B further than RPIPE_MM from the design orbit (removes field inside magnetic material)')
    ap.add_argument('--max-field',type=float,default=None,metavar='TESLA',
                    help='also zero any node with |B| above this (material the radius cut missed)')
    ap.add_argument('--zero-outside',action='store_true',
                    help='leave the masked region at zero instead of filling it (old behaviour)')
    a=ap.parse_args()
    convert(a.input,a.output,tuple(a.origin),a.rot_deg,a.bscale,a.half_z,a.pipe_mask,a.max_field,a.zero_outside)
