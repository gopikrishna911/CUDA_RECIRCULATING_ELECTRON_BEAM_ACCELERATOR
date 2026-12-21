#!/usr/bin/env python3
"""
Independent reference for the interpass kick on real centre-plane dumps, for the three
xmode= options of recirc_tracker.cu. Follows xsrc_load() exactly: source charge
qmac = I_PEAK*T_60/(xninj*Wst), common time tau = c*(t - (j-1)*T_rf - tref) with tref the mean
over all records, rotation of each row into the cavity frame with its pass's azimuth, and
projection along its straight line to tau = 0.

  xmode=0  point charges: xnsrc sources per pass, the tracker's partial shuffle, 0.5 mm
           softening in the source rest frame, closed-form time integral (as xkick_sum).
  xmode=1  one rigid 3D Gaussian per pass: centroid, full covariance of the tau = 0 snapshot
           in the pass's rest frame (principal axes), all rows, mean velocity.
  xmode=2  rest-frame Poisson grid per pass: all rows deposited (cloud-in-cell), open
           boundaries by FFT convolution with the cell-integrated Green's function, a fine grid
           around the bunch and a coarse grid over all test paths, E' = -grad phi', boost.

Kick on a test row: the integral over its straight path (tau +- xwin/|beta|) of
(1 - bt.bs) E + bs (bt.E), in volts, times e/(c m_e), rotated back to the pass frame.
Output: dz' = du_z/|u| and dy' = du_y/|u| (|u| before the kick), as the harness does.

Usage: xref.py <prefix> <xninj> <xmode> <step> <out.npz> [nt] [nlam]
       step: test rows are i = 0, step, 2*step, ... of each pass.
"""
import sys
import numpy as np

C = 299792458.0; EPS0 = 8.8541878128e-12; QE = 1.602176634e-19; ME = 9.1093837015e-31
PI = np.pi; OMEGA = 6.749283e8; TRF = 2 * PI / OMEGA; T60 = (PI / 3) / OMEGA; DT = 1e-12
I_PEAK = 0.96; XWIN = 0.3333; XNSRC = 5000; SOFT2 = 2.5e-7
K4 = 1 / (4 * PI * EPS0)
FINE_N = (96, 100, 100); FINE_SIG = 5.0; FINE_TR = 25e-3; COARSE_N = (128, 256, 40)


# --------------------------------------------------------------------------- loading
def load(prefix, xninj):
    raw, az = {}, {}
    for j in range(1, 11):
        try:
            f = open(f"{prefix}_p{j:02d}_centre.bin", "rb")
        except FileNotFoundError:
            continue
        n, nc = np.fromfile(f, np.int32, 2); a, trf = np.fromfile(f, np.float64, 2)
        raw[j] = np.fromfile(f, np.float64, n * nc).reshape(n, nc); az[j] = a; f.close()
    tref = np.mean(np.concatenate([raw[j][:, 0] - (j - 1) * TRF for j in raw]))
    wst = int(T60 / DT)
    qmac = I_PEAK * T60 / (xninj * wst)
    P = {}
    for j in raw:
        r = raw[j]; ca, sa = np.cos(az[j]), np.sin(az[j])
        u = np.stack([r[:, 3] * ca - r[:, 4] * sa, r[:, 3] * sa + r[:, 4] * ca, r[:, 5]], 1)
        g = np.sqrt(1 + np.sum(u * u, 1) / C ** 2); b = u / (g[:, None] * C)
        tau = C * (r[:, 0] - (j - 1) * TRF - tref)
        S = np.stack([-r[:, 1] * sa, r[:, 1] * ca, r[:, 2]], 1) - b * tau[:, None]
        P[j] = dict(raw=r, az=az[j], b=b, S=S, tau=tau, n=len(r))
    return P, tref, qmac


def frame(bs):
    n1 = bs / np.linalg.norm(bs)
    e3 = np.array([0.0, 0.0, 1.0]) - n1 * n1[2]; e3 /= np.linalg.norm(e3)
    e2 = np.cross(e3, n1)
    gam = 1 / np.sqrt(1 - bs @ bs)
    return n1, e2, e3, gam


def rest(d, n1, e2, e3, gam):
    return np.stack([gam * (d @ n1), d @ e2, d @ e3], -1)


def source_model(Pj, qmac):
    S, b = Pj["S"], Pj["b"]
    rb = S.mean(0); bs = b.mean(0)
    n1, e2, e3, gam = frame(bs)
    X = rest(S - rb, n1, e2, e3, gam)
    cov = X.T @ X / len(X)
    w, V = np.linalg.eigh(cov)                       # columns of V: principal axes
    return dict(rb=rb, bs=bs, n1=n1, e2=e2, e3=e3, gam=gam, q=qmac * Pj["n"],
                R=V.T, sig=np.sqrt(w), X=X, slong=np.sqrt(cov[0, 0]))


# --------------------------------------------------------------------------- test rows
def test_rows(Pj, tref, j, step):
    r = Pj["raw"][::step]; ca, sa = np.cos(Pj["az"]), np.sin(Pj["az"])
    um = np.sqrt(np.sum(r[:, 3:6] ** 2, 1))
    g = np.sqrt(1 + um ** 2 / C ** 2); bl = r[:, 3:6] / (g[:, None] * C)
    bt = np.stack([bl[:, 0] * ca - bl[:, 1] * sa, bl[:, 0] * sa + bl[:, 1] * ca, bl[:, 2]], 1)
    tau = C * (r[:, 0] - ((j - 1) * TRF + tref))
    bm = np.linalg.norm(bt, axis=1)
    r0 = np.stack([-r[:, 1] * sa, r[:, 1] * ca, r[:, 2]], 1) - bt * tau[:, None]
    return dict(r0=r0, bt=bt, tlo=tau - XWIN / bm, thi=tau + XWIN / bm, um=um, ca=ca, sa=sa,
                idx=np.arange(0, Pj["n"], step))


def to_angles(T, F):
    k = QE / (C * ME)
    dux = k * (F[:, 0] * T["ca"] + F[:, 1] * T["sa"]); duy = k * (-F[:, 0] * T["sa"] + F[:, 1] * T["ca"])
    duz = k * F[:, 2]
    return duz / T["um"], duy / T["um"]


# --------------------------------------------------------------------------- xmode=0
def lcg_sources(Pj, qmac, nsrc, st):
    n = Pj["n"]; m = min(n, nsrc)
    idx = np.arange(n)
    M = (1 << 64) - 1
    for i in range(m):
        st = (st * 6364136223846793005 + 1442695040888963407) & M
        r = i + (st >> 33) % (n - i)
        idx[i], idx[r] = idx[r], idx[i]
    sel = idx[:m]
    return dict(S=Pj["S"][sel], b=Pj["b"][sel], qs=qmac * n / m), st


def kick_points(T, src, chunk=200):
    F = np.zeros((len(T["r0"]), 3))
    bs = src["b"]; b2 = np.sum(bs * bs, 1); om = 1 - b2; K = src["qs"] * om * K4
    for i in range(0, len(F), chunk):
        sl = slice(i, i + chunk)
        R = T["r0"][sl, None, :] - src["S"][None]
        w = T["bt"][sl, None, :] - bs[None]
        bw = np.sum(bs[None] * w, 2); bR = np.sum(bs[None] * R, 2)
        a = om[None] * np.sum(w * w, 2) + bw * bw
        sh = (om[None] * np.sum(w * R, 2) + bw * bR) / a
        Pp = R - sh[..., None] * w
        bP = np.sum(bs[None] * Pp, 2)
        cp = om[None] * (np.sum(Pp * Pp, 2) + SOFT2) + bP * bP
        uh = T["thi"][sl, None] + sh; ul = T["tlo"][sl, None] + sh
        qh = np.sqrt(a * uh * uh + cp); ql = np.sqrt(a * ul * ul + cp)
        c1 = (uh / qh - ul / ql) / cp; c2 = (1 / qh - 1 / ql) / a
        E = K[None, :, None] * (Pp * c1[..., None] - w * c2[..., None])
        bb = np.sum(T["bt"][sl, None, :] * bs[None], 2); bE = np.sum(T["bt"][sl, None, :] * E, 2)
        F[sl] = np.sum((1 - bb)[..., None] * E + bs[None] * bE[..., None], 1)
    return F


# --------------------------------------------------------------------------- path integral
def gl_nodes(nt):
    npan, k = nt // 6, 6
    xg, wg = np.polynomial.legendre.leggauss(k)
    u = ((np.arange(npan)[:, None] + (xg[None] + 1) / 2) / npan).ravel()
    return u, np.tile(wg / 2, npan) / npan


def kick_field(T, M, Erest_fn, nt, chunk=50):
    """Integral of (1 - bt.bs) E + bs (bt.E) along the test paths; E from the rest-frame field."""
    u, wu = gl_nodes(nt)
    F = np.zeros((len(T["r0"]), 3))
    bs = M["bs"]
    for i in range(0, len(F), chunk):
        sl = slice(i, i + chunk)
        L = T["thi"][sl] - T["tlo"][sl]
        tau = T["tlo"][sl, None] + L[:, None] * u[None]
        rt = T["r0"][sl, None, :] + T["bt"][sl, None, :] * tau[..., None]
        d = rt - (M["rb"] + bs * tau[..., None])
        X = rest(d, M["n1"], M["e2"], M["e3"], M["gam"])
        Er = Erest_fn(X)
        E = Er[..., 0:1] * M["n1"] + M["gam"] * (Er[..., 1:2] * M["e2"] + Er[..., 2:3] * M["e3"])
        bt = T["bt"][sl, None, :]
        bb = np.sum(bt * bs, -1); bE = np.sum(bt * E, -1)
        f = (1 - bb)[..., None] * E + bs * bE[..., None]
        F[sl] = np.sum(f * (wu[None, :, None] * L[:, None, None]), 1)
    return F


# --------------------------------------------------------------------------- xmode=1
def gauss_rest_field(M, nlam):
    R, sig, q = M["R"], M["sig"], M["q"]
    s2 = 2 * sig ** 2

    def fn(X):
        Y = X @ R.T                                   # principal-axis coordinates
        r2 = np.sum(Y * Y, -1)
        lo = np.log(s2.min() * 1e-4)
        hi = np.log(4 * (r2 + s2.max()) * 1e4)
        h = (hi - lo) / (nlam - 1)
        EY = np.zeros(Y.shape)
        for k in range(nlam):
            lam = np.exp(lo + k * h)
            den = lam[..., None] + s2
            ex = np.exp(-np.sum(Y * Y / den, -1)) * lam / np.sqrt(np.prod(den, -1))
            wk = 0.5 if k in (0, nlam - 1) else 1.0
            EY += (wk * h * ex)[..., None] * 2 * Y / den
        return (q * K4 / np.sqrt(PI)) * (EY @ R)       # back to (n1, e2, e3)
    return fn


# --------------------------------------------------------------------------- xmode=2
def _F(x, y, z):
    r = np.sqrt(x * x + y * y + z * z)

    def lg(a, b, c):
        return np.where(a > 0, np.log(a + r), np.log((b * b + c * c) / (r - a)))
    return (y * z * lg(x, y, z) + x * z * lg(y, x, z) + x * y * lg(z, x, y)
            - 0.5 * x * x * np.arctan(y * z / (x * r)) - 0.5 * y * y * np.arctan(x * z / (y * r))
            - 0.5 * z * z * np.arctan(x * y / (z * r)))


def igf(n, h):
    cs = [(np.arange(-ni, ni + 1) - 0.5) * hi for ni, hi in zip(n, h)]
    Fc = _F(cs[0][:, None, None], cs[1][None, :, None], cs[2][None, None, :])
    G = np.diff(np.diff(np.diff(Fc, axis=0), axis=1), axis=2)
    return np.fft.ifftshift(G) * K4


class Grid:
    def __init__(self, X, qmac, half, n):
        self.n = tuple(n); self.half = np.asarray(half, float)
        self.h = 2 * self.half / (np.array(n) - 1); self.x0 = -self.half
        self.held = np.all(np.abs(X) < self.half - 1.01 * self.h, 1)
        rho = np.zeros(self.n)
        uu = (X[self.held] - self.x0) / self.h
        i0 = np.floor(uu).astype(int); f = uu - i0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    wgt = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                           * (f[:, 2] if dz else 1 - f[:, 2]))
                    np.add.at(rho, (i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz), qmac * wgt)
        dens = rho / np.prod(self.h)
        pad = np.zeros(tuple(2 * k for k in self.n)); pad[:n[0], :n[1], :n[2]] = dens
        phi = np.fft.irfftn(np.fft.rfftn(pad) * np.fft.rfftn(igf(self.n, self.h)), s=pad.shape)[:n[0], :n[1], :n[2]]
        g = np.gradient(phi, *self.h)
        self.E = np.stack([-gi for gi in g], -1)

    def inside(self, P):
        return np.all(np.abs(P) < self.half - 1.01 * self.h, -1)

    def interp(self, P):
        uu = (P - self.x0) / self.h
        i0 = np.clip(np.floor(uu).astype(int), 0, np.array(self.n) - 2); f = uu - i0
        out = 0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    wgt = ((f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1])
                           * (f[..., 2] if dz else 1 - f[..., 2]))
                    out = out + wgt[..., None] * self.E[i0[..., 0] + dx, i0[..., 1] + dy, i0[..., 2] + dz]
        return out


def path_span(M, Ptest_list):
    """Largest |rest-frame coordinate| over the ends of every test path of the other passes."""
    mx = np.abs(M["X"]).max(0)
    for P in Ptest_list:
        b = P["b"]; bm = np.linalg.norm(b, axis=1)
        r0 = P["S"]
        for sgn in (-1, 1):
            tau = P["tau"] + sgn * XWIN / bm
            d = r0 + b * tau[:, None] - (M["rb"] + M["bs"] * tau[:, None])
            mx = np.maximum(mx, np.abs(rest(d, M["n1"], M["e2"], M["e3"], M["gam"])).max(0))
    return mx


def poisson_model(M, qmac, span):
    fine = Grid(M["X"], qmac, (FINE_SIG * M["slong"], FINE_TR, FINE_TR), FINE_N)
    coarse = Grid(M["X"], qmac, span, COARSE_N)
    if (~fine.held).any():                             # charges outside the fine box
        outer = Grid(M["X"][~fine.held], qmac, span, COARSE_N)
        nodes = np.stack(np.meshgrid(*[fine.x0[i] + fine.h[i] * np.arange(fine.n[i]) for i in range(3)],
                                     indexing="ij"), -1)
        fine.E = fine.E + outer.interp(nodes)
    q = M["q"]

    def fn(X):
        E = coarse.interp(X)
        inf = fine.inside(X); E[inf] = fine.interp(X[inf])
        out = ~coarse.inside(X)
        if out.any():
            Rr = X[out]; r = np.linalg.norm(Rr, axis=-1)
            E[out] = q * K4 * Rr / r[:, None] ** 3
        return E
    return fn, fine, coarse


# --------------------------------------------------------------------------- main
def main():
    prefix, xninj, xmode, step, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    nt = int(sys.argv[6]) if len(sys.argv) > 6 else 384
    nlam = int(sys.argv[7]) if len(sys.argv) > 7 else 160
    P, tref, qmac = load(prefix, xninj)
    print(f"tref {tref:.9e} s, qmac {qmac*1e15:.4f} fC, passes {sorted(P)}", flush=True)
    models = {j: source_model(P[j], qmac) for j in P}
    res = {}
    if xmode == 0:
        st = 1; srcs = {}
        for j in range(1, 11):
            if j in P:
                srcs[j], st = lcg_sources(P[j], qmac, XNSRC, st)
    fields = {}
    if xmode == 1:
        fields = {j: gauss_rest_field(models[j], nlam) for j in P}
    if xmode == 2:
        for j in P:
            span = path_span(models[j], [P[k] for k in P if k != j]) * 1.05
            span = np.maximum(span, np.array([FINE_SIG * models[j]["slong"], FINE_TR, FINE_TR]) * 1.05)
            fields[j], fine, coarse = poisson_model(models[j], qmac, span)
            print(f"  pass {j}: fine h = {fine.h[0]*1e3:.3f} x {fine.h[1]*1e3:.3f} x {fine.h[2]*1e3:.3f} mm (rest), "
                  f"held {fine.held.mean():.6f}; coarse half = {np.round(span*1e3,1)} mm", flush=True)
    for k in sorted(P):
        T = test_rows(P[k], tref, k, step)
        F = np.zeros((len(T["r0"]), 3))
        for j in sorted(P):
            if j == k:
                continue
            F += kick_points(T, srcs[j]) if xmode == 0 else kick_field(T, models[j], fields[j], nt)
        dz, dy = to_angles(T, F)
        res[f"p{k:02d}_index"] = T["idx"]; res[f"p{k:02d}_dzp"] = dz; res[f"p{k:02d}_dyp"] = dy
        print(f"pass {k}: {len(dz)} rows, rms dz' {1e3*np.sqrt(np.mean(dz**2)):.4f} mrad, dy' {1e3*np.sqrt(np.mean(dy**2)):.4f} mrad", flush=True)
    np.savez(out, **res)


if __name__ == "__main__":
    main()
