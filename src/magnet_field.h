// magnet_field.h -- load + trilinearly interpolate a Cartesian B-field grid
// in the magnet-local frame. Binary format matches magnet_fieldio.py.
//
// NOTE: magnet_B_at is written as PLAIN flat code (no lambdas) -- a nested
// lambda version miscompiled under nvcc (--extended-lambda --fmad=false),
// silently returning wrong interpolated values while raw array indexing was
// correct. Keep it lambda-free.
#ifndef MAGNET_FIELD_H
#define MAGNET_FIELD_H
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct MagnetField {
    int    nx, ny, nz;
    double x0, y0, z0;      // grid origin (m)
    double dx, dy, dz;      // spacing (m)
    std::vector<double> Bx, By, Bz;  // flat, idx=(i*ny+j)*nz+k
};

static inline bool load_magnet_field(const char* path, MagnetField& mf) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "magnet_field: cannot open %s\n", path); return false; }
    uint32_t magic=0, ver=0;
    size_t rd=0;
    rd+=std::fread(&magic,4,1,f); rd+=std::fread(&ver,4,1,f);
    if (magic != 0x4D41474Eu) { std::fprintf(stderr,"magnet_field: bad magic %#x\n",magic); std::fclose(f); return false; }
    rd+=std::fread(&mf.nx,4,1,f); rd+=std::fread(&mf.ny,4,1,f); rd+=std::fread(&mf.nz,4,1,f);
    rd+=std::fread(&mf.x0,8,1,f); rd+=std::fread(&mf.y0,8,1,f); rd+=std::fread(&mf.z0,8,1,f);
    rd+=std::fread(&mf.dx,8,1,f); rd+=std::fread(&mf.dy,8,1,f); rd+=std::fread(&mf.dz,8,1,f);
    size_t n = (size_t)mf.nx*mf.ny*mf.nz;
    mf.Bx.resize(n); mf.By.resize(n); mf.Bz.resize(n);
    rd+=std::fread(mf.Bx.data(),8,n,f);
    rd+=std::fread(mf.By.data(),8,n,f);
    rd+=std::fread(mf.Bz.data(),8,n,f);
    std::fclose(f);
    (void)rd;
    return true;
}

// trilinear interpolation; returns false (and zero field) if outside the grid.
// PLAIN CODE -- no lambdas (see note above).
static inline bool magnet_B_at(const MagnetField& mf, double x, double y, double z,
                               double& Bx, double& By, double& Bz) {
    double fx = (x - mf.x0)/mf.dx;
    double fy = (y - mf.y0)/mf.dy;
    double fz = (z - mf.z0)/mf.dz;
    int i = (int)std::floor(fx);
    int j = (int)std::floor(fy);
    int k = (int)std::floor(fz);
    if (i<0 || i>=mf.nx-1 || j<0 || j>=mf.ny-1 || k<0 || k>=mf.nz-1) {
        Bx=By=Bz=0.0; return false;
    }
    double wx=fx-i, wy=fy-j, wz=fz-k;
    const int ny=mf.ny, nz=mf.nz;
    // eight corner flat indices
    size_t i000=((size_t)( i   *ny+ j   )*nz+ k   );
    size_t i100=((size_t)((i+1)*ny+ j   )*nz+ k   );
    size_t i010=((size_t)( i   *ny+(j+1))*nz+ k   );
    size_t i110=((size_t)((i+1)*ny+(j+1))*nz+ k   );
    size_t i001=((size_t)( i   *ny+ j   )*nz+(k+1));
    size_t i101=((size_t)((i+1)*ny+ j   )*nz+(k+1));
    size_t i011=((size_t)( i   *ny+(j+1))*nz+(k+1));
    size_t i111=((size_t)((i+1)*ny+(j+1))*nz+(k+1));
    const double* A;
    // Bx
    A=mf.Bx.data();
    { double c00=A[i000]+wx*(A[i100]-A[i000]);
      double c01=A[i001]+wx*(A[i101]-A[i001]);
      double c10=A[i010]+wx*(A[i110]-A[i010]);
      double c11=A[i011]+wx*(A[i111]-A[i011]);
      double c0=c00+wy*(c10-c00), c1=c01+wy*(c11-c01);
      Bx=c0+wz*(c1-c0); }
    // By
    A=mf.By.data();
    { double c00=A[i000]+wx*(A[i100]-A[i000]);
      double c01=A[i001]+wx*(A[i101]-A[i001]);
      double c10=A[i010]+wx*(A[i110]-A[i010]);
      double c11=A[i011]+wx*(A[i111]-A[i011]);
      double c0=c00+wy*(c10-c00), c1=c01+wy*(c11-c01);
      By=c0+wz*(c1-c0); }
    // Bz
    A=mf.Bz.data();
    { double c00=A[i000]+wx*(A[i100]-A[i000]);
      double c01=A[i001]+wx*(A[i101]-A[i001]);
      double c10=A[i010]+wx*(A[i110]-A[i010]);
      double c11=A[i011]+wx*(A[i111]-A[i011]);
      double c0=c00+wy*(c10-c00), c1=c01+wy*(c11-c01);
      Bz=c0+wz*(c1-c0); }
    return true;
}
#endif
