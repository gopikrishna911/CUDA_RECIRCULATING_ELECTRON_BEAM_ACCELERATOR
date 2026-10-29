/* aperture_field.cuh -- local fields at the beam apertures (the "hole lenses").
 *
 * The cavity field map can't resolve the 20 mm beam holes (its cells are bigger than
 * the holes), so on its own the tracker has no hole effects. Near a hole the field is
 * quasi-static (20 mm hole vs 2.8 m RF wavelength), so an axisymmetric electrostatic
 * solve gives it exactly (make_aperture_tables.py). This header adds the CORRECTION
 * (true field - the no-hole field the map already has) near each of the four holes a
 * pass crosses, scaled at every step by the actual RF field at that hole's wall.
 *
 * Physics check built into the tables: along any straight line through a hole, the
 * integrated sideways field equals half the wall field times the distance off-axis --
 * exactly, whatever the hole shape. That is the aperture lens: entering an
 * accelerating gap focuses, leaving it defocuses.
 *
 * Local frame per hole: s along the beam, 0 at the cavity-side wall face, s < 0 in the
 * cavity gap; rho = distance from the beam axis. Tables are normalised to a wall field
 * of +1 along +s.
 *    hole          wall face (x_rel)   s = sigma*(x_rel - face)   table
 *    outer entry       -b_cav              sigma = -1             0 (into 25 mm pipe)
 *    inner entry       -a                  sigma = +1             1 (into open interior)
 *    inner exit        +a                  sigma = -1             1
 *    outer exit        +b_cav              sigma = +1             0
 */
#pragma once
#include "cavity_field.cuh"
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cstring>

struct ApTab {
    int    on;              /* 0 = hole fields off                              */
    int    ns, nr;          /* table size (s, rho)                              */
    double s0, ds, dr;      /* table grid [m]                                   */
    double a, bcav;         /* inner-conductor and outer-wall face radii [m]    */
    double delta;           /* wall field is sampled this far into the gap [m]  */
    const float* dEs[2];    /* [0] outer wall, [1] inner conductor (device ptrs)*/
    const float* dEr[2];
    /* WALL MODE: the cavity pass ends at the handoff b_cav + t_wall (the back face of
     * the wall). The part of each outer-hole lens lying in the pipe beyond it is applied
     * as one thin kick at the handoff -- to each particle as it exits, and to each staged
     * particle as it re-enters. Ks, Kr: the outer table integrated over s > t_wall, per
     * rho [m]. Thin is accurate here: the beam is >= ~1 MeV at these holes, and that
     * part of the lens lies within a few cm of the wall. */
    int    wall;            /* 1 = wall mode                                     */
    double twall;           /* wall thickness [m]                                */
    const float* Ks;        /* integral of dEs over s > t_wall, per rho [m]      */
    const float* Kr;        /* integral of dEr over s > t_wall, per rho [m]      */
};

/* bilinear lookup of one table; returns false outside it */
__host__ __device__ inline bool _ap_lookup(const ApTab& T, int g, double s, double rho,
                                           double* es, double* er){
    double fi=(s-T.s0)/T.ds, fj=rho/T.dr;
    if(fi<0.0 || fj<0.0 || fi>(double)(T.ns-1) || fj>(double)(T.nr-1)) return false;
    int i0=(int)fi, j0=(int)fj; if(i0>=T.ns-1) i0=T.ns-2; if(j0>=T.nr-1) j0=T.nr-2;
    double wi=fi-i0, wj=fj-j0;
    const float* A=T.dEs[g]; const float* B=T.dEr[g];
    size_t k00=(size_t)i0*T.nr+j0, k10=k00+T.nr;
    *es=(1-wi)*((1-wj)*A[k00]+wj*A[k00+1])+wi*((1-wj)*A[k10]+wj*A[k10+1]);
    *er=(1-wi)*((1-wj)*B[k00]+wj*B[k00+1])+wi*((1-wj)*B[k10]+wj*B[k10+1]);
    return true;
}

/* Add the hole corrections at tracker position (xr = x - xcav, y, z), time t. */
__device__ inline void aperture_dE(const ApTab& T, const CavityHandle& h,
        double xr, double y, double z, double t, double* ex, double* ey, double* ez){
    if(!T.on) return;
    double rho=sqrt(y*y+z*z);
    const double face[4] ={-T.bcav, -T.a, +T.a, +T.bcav};
    const double sigma[4]={-1.0,    +1.0, -1.0, +1.0};
    const int    tab[4]  ={0, 1, 1, 0};
    for(int k=0;k<4;k++){
        double s=sigma[k]*(xr-face[k]);
        double es,er;
        if(!_ap_lookup(T,tab[k],s,rho,&es,&er)) continue;
        /* wall field along +s: sample the map on axis, delta into the gap, and carry it
         * to the wall face with the coaxial 1/r law. Per-pass rotation and RF phase
         * come with the map. */
        double xe=face[k]-sigma[k]*T.delta, Ex,Ey,Ez,Bx,By,Bz;
        cavity_EB_at(h,xe,0.0,0.0,t,&Ex,&Ey,&Ez,&Bx,&By,&Bz);
        double kap=sigma[k]*Ex*fabs(xe)/fabs(face[k]);
        *ex+=sigma[k]*kap*es;
        if(rho>0.0){ *ey+=kap*er*y/rho; *ez+=kap*er*z/rho; }
        return;                          /* holes are >0.6 m apart: at most one in range */
    }
}

/* Thin kick for the pipe-side part of an outer-hole lens, at the handoff plane.
 * side +1: exit hole (face +b_cav), -1: entry hole (face -b_cav). Updates u = gamma*v.
 * dp = (q/v) * integral(E ds): longitudinal sigma*kap*Ks, transverse kap*Kr*(r_perp/rho). */
__device__ inline void aperture_lump(const ApTab& T, const CavityHandle& h, int side, double t,
                                     double y, double z, double* ux, double* uy, double* uz){
    if(!T.on || !T.wall) return;
    const double QE=1.602176634e-19, ME=9.1093837015e-31, C0=2.99792458e8;
    double rho=sqrt(y*y+z*z), fj=rho/T.dr;
    if(fj>(double)(T.nr-1)) return;
    int j0=(int)fj; if(j0>=T.nr-1) j0=T.nr-2; double w=fj-j0;
    double Ks=(1-w)*T.Ks[j0]+w*T.Ks[j0+1], Kr=(1-w)*T.Kr[j0]+w*T.Kr[j0+1];
    double sigma=(double)side, face=side*T.bcav, xe=face-sigma*T.delta;
    double Ex,Ey,Ez,Bx,By,Bz; cavity_EB_at(h,xe,0.0,0.0,t,&Ex,&Ey,&Ez,&Bx,&By,&Bz);
    double kap=sigma*Ex*fabs(xe)/fabs(face);
    double u2=(*ux)*(*ux)+(*uy)*(*uy)+(*uz)*(*uz), g=sqrt(1.0+u2/(C0*C0)), v=sqrt(u2)/g;
    double f=(-QE)/(ME*v);                     /* electron */
    *ux+=f*sigma*kap*Ks;
    if(rho>0.0){ *uy+=f*kap*Kr*y/rho; *uz+=f*kap*Kr*z/rho; }
}

/* Host: load aperture_fields.bin, upload the tables, return the descriptor (on=0 on failure). */
inline ApTab aperture_tables_load(const char* fn, const CavityHandle& h){
    ApTab T; memset(&T,0,sizeof(T));
    FILE* f=fopen(fn,"rb");
    if(!f){ printf("[aperture] cannot open %s -- hole fields OFF\n",fn); return T; }
    uint32_t mv[2]; int32_t n2[2]; double g[6];
    if(fread(mv,4,2,f)!=2||mv[0]!=0xA9E7F001u||fread(n2,4,2,f)!=2||fread(g,8,6,f)!=6){
        printf("[aperture] %s: bad header -- hole fields OFF\n",fn); fclose(f); return T; }
    T.ns=n2[0]; T.nr=n2[1]; T.s0=g[0]; T.ds=g[1]; T.dr=g[2];
    size_t N=(size_t)T.ns*T.nr; std::vector<float> buf(N);
    for(int k=0;k<4;k++){
        if(fread(buf.data(),sizeof(float),N,f)!=N){ printf("[aperture] %s: short read -- hole fields OFF\n",fn);
            fclose(f); memset(&T,0,sizeof(T)); return T; }
        float* d=nullptr; cudaMalloc(&d,N*sizeof(float));
        cudaMemcpy(d,buf.data(),N*sizeof(float),cudaMemcpyHostToDevice);
        if(k==0) T.dEs[0]=d; else if(k==1) T.dEr[0]=d; else if(k==2) T.dEs[1]=d; else T.dEr[1]=d;
    }
    fclose(f);
    {   /* pipe-side integrals of the OUTER tables (s > wall thickness), for wall mode */
        std::vector<float> A(N),B(N), ks(T.nr),kr(T.nr);
        cudaMemcpy(A.data(),T.dEs[0],N*sizeof(float),cudaMemcpyDeviceToHost);
        cudaMemcpy(B.data(),T.dEr[0],N*sizeof(float),cudaMemcpyDeviceToHost);
        const double tw=g[4];
        for(int j=0;j<T.nr;j++){ double as=0,ar=0;
            for(int i=0;i<T.ns-1;i++){ double s0=T.s0+i*T.ds, s1=s0+T.ds;
                if(s1<=tw) continue; double lo=(s0<tw)?tw:s0, fr=(s1-lo)/T.ds;  /* partial first cell */
                size_t k0=(size_t)i*T.nr+j, k1=k0+T.nr;
                double a0=A[k0]+(A[k1]-A[k0])*(1-fr), b0=B[k0]+(B[k1]-B[k0])*(1-fr);
                as+=0.5*(a0+A[k1])*(s1-lo); ar+=0.5*(b0+B[k1])*(s1-lo); }
            ks[j]=(float)as; kr[j]=(float)ar; }
        float *dk=nullptr,*dr_=nullptr; cudaMalloc(&dk,T.nr*sizeof(float)); cudaMalloc(&dr_,T.nr*sizeof(float));
        cudaMemcpy(dk,ks.data(),T.nr*sizeof(float),cudaMemcpyHostToDevice);
        cudaMemcpy(dr_,kr.data(),T.nr*sizeof(float),cudaMemcpyHostToDevice);
        T.Ks=dk; T.Kr=dr_; T.twall=tw;
    }
    T.a=h.p.a; T.bcav=(h.p.b_cavity>0.0)?h.p.b_cavity:1.00; T.delta=6.0e-3; T.on=1;
    printf("[aperture] %s: hole fields ON | tables %dx%d, s %.0f..%.0f mm, rho 0..%.0f mm | "
           "hole %.0f mm, wall %.1f mm, pipe %.0f mm | faces a=%.4f m, b_cav=%.4f m\n",
           fn,T.ns,T.nr,T.s0*1e3,(T.s0+(T.ns-1)*T.ds)*1e3,(T.nr-1)*T.dr*1e3,
           g[3]*1e3,g[4]*1e3,g[5]*1e3,T.a,T.bcav);
    return T;
}
