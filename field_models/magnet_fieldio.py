"""
magnet_fieldio.py  --  read/write the tracker magnet field-map binary format.

Binary layout (little-endian):
    uint32  magic   = 0x4D41474E
    uint32  version = 1
    int32   nx, ny, nz
    float64 x0, y0, z0          # grid origin (m), magnet-local frame
    float64 dx, dy, dz          # uniform spacing per axis (m)
    float64 Bx[nx*ny*nz]        # C order, idx = (i*ny + j)*nz + k
    float64 By[nx*ny*nz]
    float64 Bz[nx*ny*nz]

Frame convention (magnet-local):
    origin  = magnet entrance on the design orbit
    +x_hat  = design beam direction entering the magnet (bend plane)
    +y_hat  = transverse in the bend plane
    +z_hat  = vertical
B is in tesla, positions in metres. The grid MUST span the full beam
excursion (drifts + curved body + fringe), or transport truncates the field.
"""
import numpy as np
import struct

MAGIC = 0x4D41474E
VERSION = 1

def write_field(path, x0,y0,z0, dx,dy,dz, Bx,By,Bz):
    Bx=np.ascontiguousarray(Bx,dtype=np.float64)
    By=np.ascontiguousarray(By,dtype=np.float64)
    Bz=np.ascontiguousarray(Bz,dtype=np.float64)
    nx,ny,nz = Bx.shape
    assert By.shape==(nx,ny,nz) and Bz.shape==(nx,ny,nz)
    with open(path,'wb') as f:
        f.write(struct.pack('<II', MAGIC, VERSION))
        f.write(struct.pack('<iii', nx,ny,nz))
        f.write(struct.pack('<ddd', x0,y0,z0))
        f.write(struct.pack('<ddd', dx,dy,dz))
        f.write(Bx.tobytes()); f.write(By.tobytes()); f.write(Bz.tobytes())

def read_field(path):
    with open(path,'rb') as f:
        magic,ver = struct.unpack('<II', f.read(8))
        assert magic==MAGIC, f"bad magic {magic:#x}"
        nx,ny,nz = struct.unpack('<iii', f.read(12))
        x0,y0,z0 = struct.unpack('<ddd', f.read(24))
        dx,dy,dz = struct.unpack('<ddd', f.read(24))
        n=nx*ny*nz
        Bx=np.frombuffer(f.read(8*n),dtype=np.float64).reshape(nx,ny,nz).copy()
        By=np.frombuffer(f.read(8*n),dtype=np.float64).reshape(nx,ny,nz).copy()
        Bz=np.frombuffer(f.read(8*n),dtype=np.float64).reshape(nx,ny,nz).copy()
    return dict(nx=nx,ny=ny,nz=nz,x0=x0,y0=y0,z0=z0,dx=dx,dy=dy,dz=dz,Bx=Bx,By=By,Bz=Bz)
