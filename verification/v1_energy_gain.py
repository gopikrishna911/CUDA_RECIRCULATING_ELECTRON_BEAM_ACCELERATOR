#!/usr/bin/env python3
"""v1_energy_gain.py -- V1: energy gain per crossing, tracker against an independent integration.

The field is read from the same files the tracker reads (the cavity eigenmode bin and, with
aplens=1, aperture_fields.bin) and evaluated with the same rules as cavity_field.cuh and
aperture_field.cuh (trilinear in r, phi, z; sharp walls with the coaxial 1/r carry; per-pass
crossing azimuth; hole corrections scaled by the wall field; pipe-side lens as a thin kick at the
handoff). What is independent is the integration: a fourth-order Runge-Kutta push of the full
Lorentz force at a step of 0.1-0.2 ps (the tracker: relativistic Boris at 1 ps), in double
precision on the CPU.

Three parts:
  A  the tracker's [P] self-test, reproduced: one particle per 1 ps step for 1551 steps, emitted at
     the gun plane at 50 keV along +x, no solenoid, no space charge, through pass 1 to the exit
     plane. Prints the mean exit energy, the gain and TTF = gain / V_tot exactly as the [P] line
     does: on axis at each step size given, and over the 6 mm gun spot at the first.
  B  the second half of every pass, from the tracker's own centre-plane records (dump files):
     each sampled particle is started at the centre plane, inside the RF-free inner conductor,
     and pushed to the exit plane through the same apertures. Its mean exit energy, exit time and
     survival are compared with the tracker's records of the same pass (gain and time paired per
     particle in V1, against the means over all the tracker's records). Use dumps from a
     crossing-off run: in a crossing-on run the centre kick comes after the record. Quarter-
     resolution runs have space charge in passes 1-2 only, so passes 3-10 are a clean test.
  C  the beta -> 1 limit: the gain of a rigid particle crossing at constant speed, maximised over
     phase, against the gain of a fully integrated particle at its best phase, at several
     energies. Their difference must vanish as beta -> 1; TTF(beta) = max gain / V_tot.

Usage (in the run folder, next to the bin files and dumps):
  python3 v1_energy_gain.py A --bin cavity_field_ap20.0_pipe25.0_pat10-18_ICclosed.bin \
      --apfile aperture_fields.bin --phi0 5.323369 --pdeg 248.5
  python3 v1_energy_gain.py B --bin ... --apfile aperture_fields.bin --phi0 5.323369 --prefix scbr30
  python3 v1_energy_gain.py C --bin ... --apfile aperture_fields.bin
phi0 is printed in every log ("phi0 = ... rad"); the dumps must come from a run with that phi0.
Options: --escale 1.5e6 (CAVITY_PEAK_ER x (1+rfamp)), --xcav 1.425, --xgun -0.50, --nowall,
--noap, --dt-ps 0.2,0.1 (A), --nsample 2000 --passes 1-10 --seed 1 (B), --dt-ps 0.2 (B, C).
Reference values for A: the [P] line of the same run, e.g.
  [P] exit 1551/1551  E=960.0 keV (gain 910.0, V_tot 1098.6 keV, TTF 0.8284)
(take it from a crossing-off log: in a crossing-on run the [P] particles also get the centre kick).
"""
import argparse, os, sys, time
import numpy as np

QE, ME, C0 = 1.602176634e-19, 9.1093837015e-31, 299792458.0
MC2_KEV = ME * C0 * C0 / QE / 1e3
REST_EV = 510.99895e3
REL_BETA0 = 0.41268698                       # constants.h, 50 keV
RF_OMEGA_CONST = 6.749283e8                  # constants.h RF_OMEGA (used only for phi0 compensation)
V_GAP_IDEAL = 0.366200                       # constants.h CAVITY_V_GAP_IDEAL
R_BORE, R_GAP, R_PIPE = 0.020, 0.200, 0.030  # constants.h apertures, injector pipe R
A_INNER_CONST = 0.3333                       # constants.h CAV_a_inner (aper_machine uses it)


# ----------------------------------------------------------------------------- field files
class Cavity:
    def __init__(self, fn, escale, z_off=None):
        hd = np.dtype([("magic", "<u4"), ("version", "<u4"), ("Nr", "<i4"), ("Nphi", "<i4"), ("Nz", "<i4"),
                       ("pad", "<i4"), ("a", "<f8"), ("b", "<f8"), ("L", "<f8"), ("dr", "<f8"), ("dphi", "<f8"),
                       ("dz", "<f8"), ("omega", "<f8"), ("freq", "<f8"), ("peak", "<f8"), ("res", "<f8", 3)])
        with open(fn, "rb") as f:
            h = np.frombuffer(f.read(hd.itemsize), dtype=hd)[0]
            if h["magic"] != 0xCAFE0001:
                sys.exit(f"{fn}: bad magic {h['magic']:#x}")
            ver = int(h["version"])
            ngeo = 5 if ver == 4 else 9 if ver == 5 else 0
            geo = np.frombuffer(f.read(8 * ngeo), dtype="<f8") if ngeo else np.zeros(0)
            self.Nr, self.Nphi, self.Nz = int(h["Nr"]), int(h["Nphi"]), int(h["Nz"])
            n = self.Nr * self.Nphi * self.Nz
            arrs = [np.frombuffer(f.read(8 * n), dtype="<f8").reshape(self.Nz, self.Nphi, self.Nr) for _ in range(6)]
        self.Er, self.Ephi, self.Ez, self.Br, self.Bphi, self.Bz = arrs
        self.version, self.a, self.b_outer, self.L = ver, h["a"], h["b"], h["L"]
        self.dr, self.dphi, self.dz, self.omega = h["dr"], h["dphi"], h["dz"], h["omega"]
        self.b_cavity = geo[0] if len(geo) > 0 else 0.0
        self.E_scale = self.B_scale = escale
        self.z_off = 0.5 * self.L if z_off is None else z_off
        self.phi0, self.phi_rot, self.sharp = 0.0, 0.0, 0
        print(f"[cavity] {fn}: v{ver}, grid {self.Nr}x{self.Nphi}x{self.Nz}, a={self.a:.4f} b_outer={self.b_outer:.4f} "
              f"b_cav={self.b_cavity:.4f} L={self.L:.4f} m, f={self.omega/2/np.pi/1e6:.4f} MHz, E_scale={escale:.4e}")

    def EB(self, xr, y, z, t):
        """cavity_EB_at, vectorised. Arrays in, (Ex,Ey,Ez,Bx,By,Bz) out."""
        xr, y, z = np.broadcast_arrays(np.asarray(xr, float), np.asarray(y, float), np.asarray(z, float))
        t = np.broadcast_to(np.asarray(t, float), xr.shape)
        out = [np.zeros(xr.shape) for _ in range(6)]
        zc = z + self.z_off
        r = np.hypot(xr, y)
        m = (zc >= 0.0) & (zc <= self.L) & (r >= self.a) & (r <= self.b_outer)
        if not m.any():
            return out
        xr_, y_, zc_, r_, t_ = xr[m], y[m], zc[m], r[m], t[m]
        phi = np.mod(np.arctan2(y_, xr_) + self.phi_rot, 2 * np.pi)
        inv_dr = 1.0 / self.dr
        fi = (r_ - self.a) * inv_dr - 0.5
        sc = np.ones_like(fi)
        keep = np.ones_like(fi, dtype=bool)
        if self.sharp:
            if self.b_cavity > 0.0:
                keep = r_ <= self.b_cavity
                fi_in = np.floor((self.b_cavity - self.a) * inv_dr - 0.5)
                over = fi > fi_in
                sc = np.where(over, (self.a + (fi_in + 0.5) / inv_dr) / r_, sc)
                fi = np.where(over, fi_in, fi)
            under = fi < 0.0
            sc = np.where(under, (self.a + 0.5 / inv_dr) / r_, sc)
        fj = phi / self.dphi - 0.5
        fk = zc_ / self.dz - 0.5
        i0 = np.floor(fi).astype(int); j0 = np.floor(fj).astype(int); k0 = np.floor(fk).astype(int)
        wr, wp, wz = fi - i0, fj - j0, fk - k0
        lo = i0 < 0; hi = i0 >= self.Nr - 1
        i1 = i0 + 1
        i0 = np.where(lo, 0, np.where(hi, self.Nr - 1, i0)); i1 = np.where(lo | hi, i0, i1)
        wr = np.where(lo | hi, 0.0, wr)
        lo = k0 < 0; hi = k0 >= self.Nz - 1
        k1 = k0 + 1
        k0 = np.where(lo, 0, np.where(hi, self.Nz - 1, k0)); k1 = np.where(lo | hi, k0, k1)
        wz = np.where(lo | hi, 0.0, wz)
        j1 = np.mod(j0 + 1, self.Nphi); j0 = np.mod(j0, self.Nphi)

        def tri(F):
            c000, c100 = F[k0, j0, i0], F[k0, j0, i1]
            c010, c110 = F[k0, j1, i0], F[k0, j1, i1]
            c001, c101 = F[k1, j0, i0], F[k1, j0, i1]
            c011, c111 = F[k1, j1, i0], F[k1, j1, i1]
            c00 = c000 + wr * (c100 - c000); c01 = c001 + wr * (c101 - c001)
            c10 = c010 + wr * (c110 - c010); c11 = c011 + wr * (c111 - c011)
            c0 = c00 + wp * (c10 - c00); c1 = c01 + wp * (c11 - c01)
            return (c0 + wz * (c1 - c0)) * sc
        vEr, vEp, vEz, vBr, vBp, vBz = (tri(F) for F in (self.Er, self.Ephi, self.Ez, self.Br, self.Bphi, self.Bz))
        ph = self.omega * t_ + self.phi0
        Ec, Bc = self.E_scale * np.cos(ph), self.B_scale * np.sin(ph)
        cph = np.where(r_ > 1e-14, xr_ / np.where(r_ > 1e-14, r_, 1.0), 1.0)
        sph = np.where(r_ > 1e-14, y_ / np.where(r_ > 1e-14, r_, 1.0), 0.0)
        vals = (Ec * (vEr * cph - vEp * sph), Ec * (vEr * sph + vEp * cph), Ec * vEz,
                Bc * (vBr * cph - vBp * sph), Bc * (vBr * sph + vBp * cph), Bc * vBz)
        for o, v in zip(out, vals):
            o[m] = np.where(keep, v, 0.0)
        return out


class Holes:
    """aperture_field.cuh: hole corrections (aperture_dE) and the pipe-side thin kick (aperture_lump)."""

    def __init__(self, fn, cav, wall=True):
        with open(fn, "rb") as f:
            mv = np.frombuffer(f.read(8), dtype="<u4")
            if mv[0] != 0xA9E7F001:
                sys.exit(f"{fn}: bad magic")
            n2 = np.frombuffer(f.read(8), dtype="<i4")
            g = np.frombuffer(f.read(48), dtype="<f8")
            self.ns, self.nr = int(n2[0]), int(n2[1])
            N = self.ns * self.nr
            T = [np.frombuffer(f.read(4 * N), dtype="<f4").astype(float).reshape(self.ns, self.nr) for _ in range(4)]
        self.dEs, self.dEr = [T[0], T[2]], [T[1], T[3]]
        self.s0, self.ds, self.drr, self.twall = g[0], g[1], g[2], g[4]
        self.a = cav.a
        self.bcav = cav.b_cavity if cav.b_cavity > 0 else 1.0
        self.delta, self.cav, self.wall = 6.0e-3, cav, wall
        # pipe-side integrals of the OUTER tables over s > twall, per rho (as aperture_tables_load)
        A, B = self.dEs[0], self.dEr[0]
        ks, kr = np.zeros(self.nr), np.zeros(self.nr)
        for i in range(self.ns - 1):
            s0 = self.s0 + i * self.ds; s1 = s0 + self.ds
            if s1 <= self.twall:
                continue
            lo = max(s0, self.twall); fr = (s1 - lo) / self.ds
            a0 = A[i] + (A[i + 1] - A[i]) * (1 - fr); b0 = B[i] + (B[i + 1] - B[i]) * (1 - fr)
            ks += 0.5 * (a0 + A[i + 1]) * (s1 - lo); kr += 0.5 * (b0 + B[i + 1]) * (s1 - lo)
        self.Ks, self.Kr = ks.astype(np.float32).astype(float), kr.astype(np.float32).astype(float)
        print(f"[holes] {fn}: tables {self.ns}x{self.nr}, s {self.s0*1e3:.0f}..{(self.s0+(self.ns-1)*self.ds)*1e3:.0f} mm, "
              f"wall {self.twall*1e3:.1f} mm, faces a={self.a:.4f} b_cav={self.bcav:.4f}")

    def _lookup(self, g, s, rho):
        fi, fj = (s - self.s0) / self.ds, rho / self.drr
        ok = (fi >= 0) & (fj >= 0) & (fi <= self.ns - 1) & (fj <= self.nr - 1)
        i0 = np.minimum(np.where(ok, fi, 0).astype(int), self.ns - 2)
        j0 = np.minimum(np.where(ok, fj, 0).astype(int), self.nr - 2)
        wi, wj = np.where(ok, fi - i0, 0.0), np.where(ok, fj - j0, 0.0)
        A, B = self.dEs[g], self.dEr[g]
        es = (1 - wi) * ((1 - wj) * A[i0, j0] + wj * A[i0, j0 + 1]) + wi * ((1 - wj) * A[i0 + 1, j0] + wj * A[i0 + 1, j0 + 1])
        er = (1 - wi) * ((1 - wj) * B[i0, j0] + wj * B[i0, j0 + 1]) + wi * ((1 - wj) * B[i0 + 1, j0] + wj * B[i0 + 1, j0 + 1])
        return ok, es, er

    def _wall_field(self, face, sigma, t):
        # the wall field E_x(face - sigma*delta, 0, 0, t): the mode is a standing wave, so it is the static
        # profile times cos(omega t + phi0). The profile is cached per (phi_rot, phi0) -- same value as
        # evaluating the cavity at every call, at a fraction of the cost.
        key = (self.cav.phi_rot, self.cav.phi0)
        if getattr(self, "_wkey", None) != key:
            t_star = np.array([-self.cav.phi0 / self.cav.omega])
            self._wS = {f: self.cav.EB(np.array([f - sg * self.delta]), 0.0, 0.0, t_star)[0][0]
                        for f, sg in ((-self.bcav, -1.0), (-self.a, 1.0), (self.a, -1.0), (self.bcav, 1.0))}
            self._wkey = key
        xe = face - sigma * self.delta
        Ex = self._wS[face] * np.cos(self.cav.omega * t + self.cav.phi0)
        return sigma * Ex * abs(xe) / abs(face)

    def dE(self, xr, y, z, t):
        """aperture_dE: the first face whose table covers the particle (outer exit, inner, inner, outer)."""
        rho = np.hypot(y, z)
        ex, ey, ez = np.zeros_like(xr), np.zeros_like(xr), np.zeros_like(xr)
        free = np.ones(xr.shape, dtype=bool)
        smax = self.s0 + (self.ns - 1) * self.ds
        rmax = (self.nr - 1) * self.drr
        for face, sigma, tab in ((-self.bcav, -1.0, 0), (-self.a, 1.0, 1), (self.a, -1.0, 1), (self.bcav, 1.0, 0)):
            s = sigma * (xr - face)
            idx = np.nonzero(free & (s >= self.s0) & (s <= smax) & (rho <= rmax))[0]
            if idx.size == 0:
                continue
            ok, es, er = self._lookup(tab, s[idx], rho[idx])
            kap = self._wall_field(face, sigma, t[idx])
            r_ = rho[idx]; rr = np.where(r_ > 0, r_, 1.0); pos = r_ > 0
            ex[idx] = sigma * kap * es
            ey[idx] = np.where(pos, kap * er * y[idx] / rr, 0.0)
            ez[idx] = np.where(pos, kap * er * z[idx] / rr, 0.0)
            free[idx] = False
        return ex, ey, ez

    def lump(self, side, t, y, z, ux, uy, uz):
        """aperture_lump: returns the updated (ux, uy, uz)."""
        if not self.wall:
            return ux, uy, uz
        rho = np.hypot(y, z); fj = rho / self.drr
        ok = fj <= self.nr - 1
        j0 = np.minimum(np.where(ok, fj, 0).astype(int), self.nr - 2); w = np.where(ok, fj - j0, 0.0)
        Ks = (1 - w) * self.Ks[j0] + w * self.Ks[j0 + 1]; Kr = (1 - w) * self.Kr[j0] + w * self.Kr[j0 + 1]
        sigma = float(side); face = side * self.bcav
        kap = self._wall_field(face, sigma, t)
        u2 = ux * ux + uy * uy + uz * uz; g = np.sqrt(1 + u2 / C0 ** 2); v = np.sqrt(u2) / g
        f = -QE / (ME * v)
        rr = np.where(rho > 0, rho, 1.0)
        ux = ux + np.where(ok, f * sigma * kap * Ks, 0.0)
        uy = uy + np.where(ok & (rho > 0), f * kap * Kr * y / rr, 0.0)
        uz = uz + np.where(ok & (rho > 0), f * kap * Kr * z / rr, 0.0)
        return ux, uy, uz


class Machine:
    def __init__(self, cav, holes, xcav, wall=True):
        self.cav, self.holes, self.xcav, self.wall = cav, holes, xcav, wall
        cav.sharp = 1 if wall else 0
        bcav = holes.bcav if holes is not None else (cav.b_cavity if cav.b_cavity > 0 else 1.0)
        self.bcav = bcav
        self.twall = holes.twall if holes is not None else 0.003
        self.RH = bcav + self.twall if wall else 1.05          # handoff (exit / staging) radius

    def fields(self, xr, y, z, t):
        Ex, Ey, Ez, Bx, By, Bz = self.cav.EB(xr, y, z, t)
        if self.holes is not None:
            dx, dy, dz = self.holes.dE(xr, y, z, t)
            Ex, Ey, Ez = Ex + dx, Ey + dy, Ez + dz
        return Ex, Ey, Ez, Bx, By, Bz

    def aperture(self, xr):
        axc = np.abs(xr)
        if self.wall:
            return np.where(axc < A_INNER_CONST, R_BORE, np.where(axc < self.bcav, R_GAP,
                            np.where(axc <= self.bcav + self.twall, R_BORE, R_PIPE)))
        return np.where(axc < A_INNER_CONST, R_BORE, np.where(np.abs(axc - 1.05) < 0.02, R_BORE,
                        np.where(axc < 1.05, R_GAP, R_PIPE)))


# ----------------------------------------------------------------------------- integrator
def deriv(M, X, U, t):
    """dX/dt = v, dU/dt = (q/m)(E + v x B), U = gamma v, electron."""
    g = np.sqrt(1.0 + (U * U).sum(0) / C0 ** 2)
    V = U / g
    Ex, Ey, Ez, Bx, By, Bz = M.fields(X[0], X[1], X[2], t)
    qm = -QE / ME
    dU = qm * np.array([Ex + V[1] * Bz - V[2] * By, Ey + V[2] * Bx - V[0] * Bz, Ez + V[0] * By - V[1] * Bx])
    return V, dU


def rk4(M, X, U, t, h):
    k1x, k1u = deriv(M, X, U, t)
    k2x, k2u = deriv(M, X + 0.5 * h * k1x, U + 0.5 * h * k1u, t + 0.5 * h)
    k3x, k3u = deriv(M, X + 0.5 * h * k2x, U + 0.5 * h * k2u, t + 0.5 * h)
    k4x, k4u = deriv(M, X + h * k3x, U + h * k3u, t + h)
    return X + h / 6 * (k1x + 2 * k2x + 2 * k3x + k4x), U + h / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)


def push_to_plane(M, X, U, t, x_end, h, kill=True, max_steps=10 ** 6):
    """Push every particle until x_rel >= x_end. Each particle's last step is cut at the plane (linear
    interpolation inside one small step). Returns X, U, t at the plane and an alive mask."""
    n = X.shape[1]
    alive = np.ones(n, dtype=bool); done = np.zeros(n, dtype=bool)
    Xo, Uo, to = X.copy(), U.copy(), t.copy()
    X, U, t = X.copy(), U.copy(), t.copy()
    for _ in range(max_steps):
        act = alive & ~done
        if not act.any():
            break
        Xa, Ua, ta = X[:, act], U[:, act], t[act]
        Xn, Un = rk4(M, Xa, Ua, ta, h)
        tn = ta + h
        cross = Xn[0] >= x_end
        f = np.where(cross, (x_end - Xa[0]) / np.where(Xn[0] != Xa[0], Xn[0] - Xa[0], 1.0), 1.0)
        Xc = Xa + f * (Xn - Xa); Uc = Ua + f * (Un - Ua); tc = ta + f * h
        idx = np.where(act)[0]
        X[:, idx], U[:, idx], t[idx] = Xc, Uc, tc
        if kill:
            ra = M.aperture(Xc[0])
            lost = (Xc[1] ** 2 + Xc[2] ** 2) > ra ** 2
            alive[idx[lost]] = False
        done[idx[cross]] = True
        back = Xc[0] < -3.0                       # reflected
        alive[idx[back]] = False
    return X, U, t, alive & done


def ke_keV(U):
    g = np.sqrt(1.0 + (U * U).sum(0) / C0 ** 2)
    return (g - 1.0) * MC2_KEV


# ----------------------------------------------------------------------------- parts
def setup(a):
    cav = Cavity(a.bin, a.escale)
    holes = None if a.noap else Holes(a.apfile, cav, wall=not a.nowall)
    M = Machine(cav, holes, a.xcav, wall=not a.nowall)
    return cav, holes, M


def part_A(a):
    cav, holes, M = setup(a)
    xentry = a.xcav - 1.05
    T60 = (np.pi / 3.0) / RF_OMEGA_CONST
    Wsteps = int(T60 / 1e-12)
    v0 = REL_BETA0 * C0
    if a.phi0 is None:                      # run_shot's compensation, from the phase in degrees
        Ttr = (xentry - a.xgun) / v0
        a.phi0 = np.mod(np.radians(a.pdeg) - RF_OMEGA_CONST * (Ttr + 0.5 * T60), 2 * np.pi)
    cav.phi0, cav.phi_rot = a.phi0, 0.0
    g0 = 1.0 / np.sqrt(1 - (v0 / C0) ** 2)
    xs = -(M.RH + 0.11)                      # start of the integration, before any table (x_rel)
    x_end = M.RH                              # exit plane (wall mode: b_cav + twall)
    V_tot = 2.0 * a.escale * V_GAP_IDEAL * 1e-3
    print(f"\nPart A -- [P] self-test: {Wsteps} particles, one per 1 ps from the gun at x={a.xgun} m, 50 keV,"
          f" no solenoid, no space charge | phi0={a.phi0:.6f} rad | exit plane x_rel=+{x_end:.4f} m")
    rng = np.random.default_rng(a.seed)
    for spot in ("axis", "disk"):
        if spot == "disk" and a.r0 <= 0:
            continue
        for h in (a.dt if spot == "axis" else a.dt[:1]):
            k = np.arange(Wsteps)
            t0 = k * 1e-12 + ((xs + a.xcav) - a.xgun) / v0
            if spot == "axis":
                y = np.zeros(Wsteps); z = np.zeros(Wsteps)
            else:
                rr = a.r0 * np.sqrt(rng.random(Wsteps)); th = 2 * np.pi * rng.random(Wsteps)
                y, z = rr * np.cos(th), rr * np.sin(th)
            X = np.array([np.full(Wsteps, xs), y, z]); U = np.array([np.full(Wsteps, g0 * v0), np.zeros(Wsteps), np.zeros(Wsteps)])
            t1 = time.time()
            X, U, t, ok = push_to_plane(M, X, U, t0, x_end, h * 1e-12, kill=True)
            if holes is not None and not a.nowall:
                U[0], U[1], U[2] = holes.lump(+1, t, X[1], X[2], U[0], U[1], U[2])
            E = ke_keV(U[:, ok])
            gain = E.mean() - 50.0
            print(f"  {spot:4s} dt={h:5.3f} ps: exit {ok.sum()}/{Wsteps}  E={E.mean():.2f} keV (gain {gain:.2f}, "
                  f"V_tot {V_tot:.1f} keV, TTF {gain/V_tot:.4f})  rms {E.std():.2f} keV  "
                  f"range {E.min():.1f}..{E.max():.1f}  [{time.time()-t1:.0f} s]")
    print("  compare with the [P] line of a crossing-off log (the tracker's gun spot is the 6 mm disk).")


def read_dump(fn):
    with open(fn, "rb") as f:
        n, ncol = np.frombuffer(f.read(8), dtype="<i4")
        az, trf = np.frombuffer(f.read(16), dtype="<f8")
        rows = np.frombuffer(f.read(8 * n * ncol), dtype="<f8").reshape(n, ncol)
    return rows, az, trf


def parse_passes(s):
    """'1-10', '3,5,8' or mixed '1-5,8'."""
    out = []
    for tok in s.split(","):
        if "-" in tok:
            lo, hi = (int(v) for v in tok.split("-")); out += list(range(lo, hi + 1))
        elif tok.strip():
            out.append(int(tok))
    return out


def part_B(a):
    cav, holes, M = setup(a)
    cav.phi0 = a.phi0
    x_end = M.RH
    rng = np.random.default_rng(a.seed)
    rb = np.random.default_rng(12345)                 # bootstrap only; leaves the sample draws unchanged
    h = a.dt[0] * 1e-12
    print(f"\nPart B -- centre plane to exit plane, from {a.prefix}_pNN_centre.bin; dt={a.dt[0]} ps, "
          f"{a.nsample} particles per pass, apertures as in the tracker")
    print("  Per pass, the mean second-half gain and the mean centre-to-exit time, three ways:")
    print("    tracker  <exit> over its exit records - <centre> over all its centre records, lost particles included")
    print("    paired   V1, per surviving particle (exit - centre), mean over the survivors")
    print("    trk-def  V1 with the tracker's definition: <exit> over survivors - <centre> over the whole sample,")
    print("             i.e. paired + [<centre>_survivors - <centre>_sample]")
    print("  +- one standard error (paired: from the spread; trk-def: bootstrap, 400 resamples).")
    print("  pass  N_centre  N_exit |  gain [keV]: tracker  paired          diff  | trk-def         diff  |"
          "  time [ps]: tracker  paired          diff  | trk-def         diff  | survival tracker  V1")
    for p in parse_passes(a.passes):
        fc, fe = f"{a.prefix}_p{p:02d}_centre.bin", f"{a.prefix}_p{p:02d}_exit.bin"
        if not (os.path.exists(fc) and os.path.exists(fe)):
            print(f"  {p:4d}   (missing {fc} or {fe})"); continue
        C, az, _ = read_dump(fc); E, _, _ = read_dump(fe)
        cav.phi_rot = az
        n = min(a.nsample, len(C))
        S = C[rng.choice(len(C), n, replace=False)]
        X = np.array([np.zeros(n), S[:, 1], S[:, 2]]); U = S[:, 3:6].T.copy(); t0 = S[:, 0].copy()
        kc = ke_keV(U)
        X, U, t, ok = push_to_plane(M, X, U, t0, x_end, h, kill=True)
        if holes is not None and not a.nowall:
            U[0], U[1], U[2] = holes.lump(+1, t, X[1], X[2], U[0], U[1], U[2])
        ke = ke_keV(U)
        g_tr = E[:, 0].mean() - ke_keV(C[:, 3:6].T).mean()
        tt_tr = (E[:, 5].mean() - C[:, 0].mean()) * 1e12
        dg = (ke - kc)[ok]; dt_ = (t - t0)[ok] * 1e12
        g_v1, g_se = dg.mean(), dg.std(ddof=1) / np.sqrt(ok.sum())
        tt_v1, tt_se = dt_.mean(), dt_.std(ddof=1) / np.sqrt(ok.sum())
        # the tracker's definition on V1's sample
        def trkdef(idx):
            o = ok[idx]
            return (ke[idx][o].mean() - kc[idx].mean(), (t[idx][o].mean() - t0[idx].mean()) * 1e12)
        g_T, tt_T = trkdef(np.arange(n))
        bs = np.array([trkdef(rb.integers(0, n, n)) for _ in range(400)])
        g_Tse, tt_Tse = bs[:, 0].std(ddof=1), bs[:, 1].std(ddof=1)
        print(f"  {p:4d} {len(C):8d} {len(E):7d} | {g_tr:18.2f}  {g_v1:8.2f} +- {g_se:4.2f} {g_v1-g_tr:+6.2f} |"
              f" {g_T:8.2f} +- {g_Tse:4.2f} {g_T-g_tr:+6.2f} | {tt_tr:18.2f}  {tt_v1:8.2f} +- {tt_se:4.2f} {tt_v1-tt_tr:+6.2f} |"
              f" {tt_T:8.2f} +- {tt_Tse:4.2f} {tt_T-tt_tr:+6.2f} |  {len(E)/len(C):.4f}  {ok.mean():.4f}")
    print("  passes run with space charge in the tracker (1-2 at quarter resolution) differ by its effect"
          " between the centre and the exit; the RF-only passes test the integration.")


def part_C(a):
    cav, holes, M = setup(a)
    cav.phi_rot = 0.0
    V_tot = 2.0 * a.escale * V_GAP_IDEAL * 1e-3
    xs, xe = -M.RH, M.RH
    om = cav.omega
    print(f"\nPart C -- beta -> 1: max over phase of the gain of a rigid particle (constant speed, on axis) and of an"
          f" integrated particle, staging plane to exit plane; V_tot = {V_tot:.1f} keV")
    # Every field term is a static profile times cos(omega t + phi0), so the rigid gain is
    #   W(phi0) = -Re[ exp(i phi0) I ],  I = int S(x) exp(i omega t(x)) dx,  t(x) = (x - xs)/v,
    # with S the on-axis E_x at omega t + phi0 = 0. Its maximum over phase is |I|, at phi0 = pi - arg I.
    xg = np.linspace(xs, xe, 40001)
    cav.phi0 = 0.0
    S = M.fields(xg, np.zeros_like(xg), np.zeros_like(xg), np.zeros_like(xg))[0]
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    dph = np.radians(np.arange(-6.0, 6.01, 1.0))
    rows, X0, U0, T0 = [], [], [], []
    for KE in a.energies:
        g = 1 + KE / MC2_KEV; b = np.sqrt(1 - 1 / g ** 2); v = b * C0
        I = trap(S * np.exp(1j * om * (xg - xs) / v), xg)
        best_r, phi_r = abs(I) / 1e3, np.pi - np.angle(I)
        rows.append((KE, b, best_r, phi_r))
        # integrated particles at phi_r + dph: a start time t0 = phase/omega with phi0 = 0 is the same crossing
        for d in dph:
            X0.append((xs, 0.0, 0.0)); U0.append((g * v, 0.0, 0.0)); T0.append((phi_r + d) / om)
    X = np.array(X0).T; U = np.array(U0).T; t0 = np.array(T0)
    t1 = time.time()
    Xo, Uo, to, ok = push_to_plane(M, X, U, t0, xe, a.dt[0] * 1e-12, kill=False)
    print(f"  {X.shape[1]} integrated particles, dt={a.dt[0]} ps [{time.time()-t1:.0f} s]")
    print("   KE_in [keV]    beta     rigid max [keV]  TTF     integrated max [keV]  TTF    diff [keV]   phase offset [deg]")
    gains = ke_keV(Uo).reshape(len(a.energies), len(dph)) - np.array(a.energies)[:, None]
    for (KE, b, best_r, phi_r), gi in zip(rows, gains):
        k = int(np.clip(np.argmax(gi), 1, len(dph) - 2))           # parabola through the best three
        y0, y1, y2 = gi[k - 1], gi[k], gi[k + 1]; den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        best_i = y1 - 0.25 * (y0 - y2) * off
        print(f"   {KE:10.1f}   {b:.6f}   {best_r:12.2f}   {best_r/V_tot:.4f}   {best_i:12.2f}        "
              f"{best_i/V_tot:.4f}   {best_i-best_r:+8.2f}     {np.degrees(dph[k]) + off:+6.2f}")
    print("  the rigid gain is the beta -> 1 limit; the integrated gain must approach it as beta -> 1.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["A", "B", "C"])
    ap.add_argument("--bin", required=True, help="cavity field file (the tracker's bin=)")
    ap.add_argument("--apfile", default="aperture_fields.bin", help="hole-lens tables (aplens=1)")
    ap.add_argument("--noap", action="store_true", help="no hole fields (aplens=0)")
    ap.add_argument("--nowall", action="store_true", help="old geometry (wall=0)")
    ap.add_argument("--escale", type=float, default=1.5e6, help="CAVITY_PEAK_ER x (1 + rfamp) [V/m]")
    ap.add_argument("--xcav", type=float, default=1.425)
    ap.add_argument("--xgun", type=float, default=-0.50)
    ap.add_argument("--phi0", type=float, default=None, help="phi0 [rad] from the log ('phi0 = ...')")
    ap.add_argument("--pdeg", type=float, default=248.5, help="A: phase [deg] if phi0 is not given")
    ap.add_argument("--r0", type=float, default=6.0e-3, help="A: gun spot radius [m]; 0 = axis only")
    ap.add_argument("--dt-ps", dest="dt", default=None, help="step(s) [ps], comma separated")
    ap.add_argument("--prefix", default="scbr30", help="B: dump prefix of a crossing-off run")
    ap.add_argument("--passes", default="1-10")
    ap.add_argument("--nsample", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--energies", default="956,1920,4823,9184", help="C: entry energies [keV]")
    a = ap.parse_args()
    a.dt = [float(v) for v in (a.dt or ("0.2,0.1" if a.part == "A" else "0.2")).split(",")]
    a.energies = [float(v) for v in a.energies.split(",")]
    if a.part in ("B",) and a.phi0 is None:
        sys.exit("B needs --phi0 (from the log of the run that wrote the dumps)")
    {"A": part_A, "B": part_B, "C": part_C}[a.part](a)


if __name__ == "__main__":
    main()
