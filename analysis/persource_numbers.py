#!/usr/bin/env python3
"""persource_numbers.py -- the Sec. V B numbers from one crossing-on run, printed, no figure.
Definitions as in fig_persource.py: source charge Q_j = n_j q_mac; rms kick from source j = sqrt(<dz'^2>);
combined kick = std of the total dz'; correlation with 1 - beta_t beta_s cos(theta) per unit source charge.
Also prints the mean kicks per pass and the shares used in Sec. V B and Table gating.
Inputs: <prefix>_crossing.npz and <prefix>_pNN_centre.bin in the current folder.
Usage (in the run folder):
  python3 persource_numbers.py prodsl_xon
"""
import glob, re, sys
import numpy as np

C = 299792458.0
prefix = sys.argv[1]
NINJ, IPEAK, DT_PS = 3550, 0.96, 1.0      # production values; the correlations and shares do not depend on them


def header(fn, nsample=20000):
    with open(fn, "rb") as f:
        n, ncol = (int(x) for x in np.fromfile(f, dtype=np.int32, count=2))
        az, trf = np.fromfile(f, dtype=np.float64, count=2)
    rows = np.memmap(fn, dtype=np.float64, mode="r", offset=24, shape=(n, ncol))
    sub = np.asarray(rows[::max(1, n // nsample)])
    u2 = (sub[:, 3:6] ** 2).sum(1)
    g = np.sqrt(1 + u2 / C ** 2).mean()
    ux, uy, uz = sub[:, 3].mean(), sub[:, 4].mean(), sub[:, 5].mean()
    ca, sa = np.cos(az), np.sin(az)
    d = np.array([ux * ca - uy * sa, ux * sa + uy * ca, uz]); d /= np.linalg.norm(d)
    return n, d, float(trf), np.sqrt(1 - 1 / g ** 2)


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


Z = np.load(f"{prefix}_crossing.npz")
H = {int(re.search(r"_p(\d\d)_centre", fn).group(1)): header(fn)
     for fn in sorted(glob.glob(f"{prefix}_p[0-9][0-9]_centre.bin"))}
if not H:
    raise SystemExit(f"no {prefix}_pNN_centre.bin dumps in this folder")
trf = next(iter(H.values()))[2]
steps = int(trf / 6.0 / (DT_PS * 1e-12))
qmac = IPEAK * (trf / 6.0) / (NINJ * steps)
print(f"{prefix}: passes {sorted(H)}, {steps} steps per bunch, macroparticle charge {qmac * 1e15:.3f} fC")

print("\nmean kicks (mrad): pass, vertical dz', horizontal dy'")
for k in range(1, 11):
    if f"p{k:02d}_dzp" in Z and f"p{k:02d}_dyp" in Z:
        print(f"  {k:2d}  {Z[f'p{k:02d}_dzp'].mean() * 1e3:+.3f}  {Z[f'p{k:02d}_dyp'].mean() * 1e3:+.3f}")

for k in (1, 2):
    nk, dk, _, bk = H[k]
    J, X, Y, K, A = [], [], [], [], []
    print(f"\ntest pass {k}: source, angle (deg), 1-bt*bs*cos, Q_j (nC), rms kick (mrad), per nC")
    for j in sorted(H):
        key = f"p{k:02d}_from{j:02d}_dzp"
        if j == k or key not in Z:
            continue
        nj, dj, _, bj = H[j]
        cth = float(np.clip(dk @ dj, -1, 1))
        x = 1 - bk * bj * cth
        Q = nj * qmac * 1e9
        r = rms(Z[key]) * 1e3
        J.append(j); X.append(x); Y.append(r / Q); K.append(r); A.append(Z[key])
        print(f"  {j:3d}  {np.degrees(np.arccos(cth)):6.1f}  {x:6.3f}  {Q:7.4f}  {r:6.3f}  {r / Q:8.3f}")
    X, Y, K = map(np.array, (X, Y, K))
    S = K.sum()
    print(f"  sum {S:.2f} mrad, combined {Z[f'p{k:02d}_dzp'].std() * 1e3:.2f} mrad, quadrature "
          f"{np.sqrt((K ** 2).sum()):.2f} mrad; correlation with 1-bt*bs*cos {np.corrcoef(X, Y)[0, 1]:.2f} "
          f"per unit charge ({np.corrcoef(X, K)[0, 1]:.2f} for the kick itself)")
    print(f"  largest source: pass {J[int(K.argmax())]} ({K.max():.3f} mrad), next pass "
          f"{J[int(np.argsort(K)[-2])]} ({np.sort(K)[-2]:.3f} mrad)")
    if k != 1:
        continue
    share = lambda js: 100 * sum(K[J.index(j)] for j in js if j in J) / S
    same = len({a.shape for a in A}) == 1
    total = np.sum(A, axis=0) if same else None
    if same:
        print(f"  check: per-source kicks summed particle by particle, rms {rms(total) * 1e3:.2f} mrad")
    print(f"  pass 2: {K[J.index(2)]:.2f} mrad, {share([2]):.0f}% of the sum; passes 2, 4 and 9: {share([2, 4, 9]):.0f}%")
    for g, js in ((2, [3, 5, 7, 9]), (3, [4, 7, 10]), (5, [6])):
        extra = ""
        if same:
            kept = np.sum([A[J.index(j)] for j in js if j in J], axis=0)
            extra = f"; rms of their summed kick {100 * rms(kept) / rms(total):.0f}% of all sources summed"
        print(f"  gating k={g} (meeting pass 1: {', '.join(map(str, js))}): {share(js):.0f}% of the sum{extra}")
