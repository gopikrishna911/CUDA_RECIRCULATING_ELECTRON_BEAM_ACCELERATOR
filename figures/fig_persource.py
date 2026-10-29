#!/usr/bin/env python3
"""fig_persource.py -- Fig. persource (Sec. V B): the vertical kick on passes 1 and 2 split by source
pass, per unit source charge, against 1 - beta_t beta_s cos(theta), theta the angle between the
velocities of the test and source passes.

Inputs, from one crossing-on run with dump=<prefix>:
  <prefix>_crossing.npz      crossing_dump.py output: p<k>_from<j>_dzp, the vertical kick on each
                             sampled particle of pass k from the bunch of pass j (rad)
  <prefix>_pNN_centre.bin    the tracker's centre-plane dumps: the header gives each pass's record
                             count n_j and crossing azimuth; the direction of travel (mean velocity
                             in the global frame) and gamma come from a sample of rows
Source charge Q_j = n_j q_mac with q_mac = I_peak (T_rf/6) / (ninj * steps per bunch), as in
crossing_dump.py, so --ninj and --ipeak must be those of the dumped run. The rms kick from source j is
sqrt(<dz'^2>), as crossing_dump.py prints it.

Usage (in the run folder):
  python3 fig_persource.py --prefix prodb_xon --ninj 3550
"""
import argparse, glob, re
import numpy as np
import figlib as F
import matplotlib.pyplot as plt

C = 299792458.0


def header(fn, nsample=20000):
    with open(F.need(fn), "rb") as f:
        n, ncol = (int(x) for x in np.fromfile(f, dtype=np.int32, count=2))
        az, trf = np.fromfile(f, dtype=np.float64, count=2)
    rows = np.memmap(fn, dtype=np.float64, mode="r", offset=24, shape=(n, ncol))
    sub = np.asarray(rows[::max(1, n // nsample)])
    u2 = (sub[:, 3:6] ** 2).sum(1)
    g = np.sqrt(1 + u2 / C ** 2).mean()
    ux, uy, uz = sub[:, 3].mean(), sub[:, 4].mean(), sub[:, 5].mean()
    ca, sa = np.cos(az), np.sin(az)                       # pass frame -> global, as crossing_dump.to_global
    d = np.array([ux * ca - uy * sa, ux * sa + uy * ca, uz]); d /= np.linalg.norm(d)
    return n, d, float(trf), np.sqrt(1 - 1 / g ** 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True); ap.add_argument("--ninj", type=int, required=True)
    ap.add_argument("--ipeak", type=float, default=0.96); ap.add_argument("--dt-ps", type=float, default=1.0)
    ap.add_argument("--passes", default="1,2"); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    F.style()
    Z = np.load(F.need(f"{a.prefix}_crossing.npz"))
    H = {}
    for fn in sorted(glob.glob(f"{a.prefix}_p[0-9][0-9]_centre.bin")):
        H[int(re.search(r"_p(\d\d)_centre", fn).group(1))] = header(fn)
    if not H:
        raise SystemExit(f"no {a.prefix}_pNN_centre.bin dumps")
    trf = next(iter(H.values()))[2]
    steps = int(trf / 6.0 / (a.dt_ps * 1e-12))
    qmac = a.ipeak * (trf / 6.0) / (a.ninj * steps)
    print(f"  {a.prefix}: passes {sorted(H)}, {steps} steps per bunch, macroparticle charge {qmac * 1e15:.3f} fC")
    tests = [int(x) for x in a.passes.split(",")]
    fig, ax = plt.subplots(figsize=(F.COL1, 2.5))
    for k, col, mk in zip(tests, (F.REF, F.C4, F.C3), ("o", "s", "^")):
        nk, dk, _, bk = H[k]
        X, Y, Kr = [], [], []
        print(f"\n  test pass {k} (beta {bk:.4f}): source, angle (deg), 1-bt*bs*cos, n_j, Q_j (nC), rms kick (mrad), per nC")
        for j in sorted(H):
            key = f"p{k:02d}_from{j:02d}_dzp"
            if j == k or key not in Z:
                continue
            nj, dj, _, bj = H[j]
            cth = float(np.clip(dk @ dj, -1, 1)); th = np.degrees(np.arccos(cth))
            x = 1 - bk * bj * cth
            Q = nj * qmac * 1e9
            rms = np.sqrt(np.mean(Z[key] ** 2)) * 1e3
            X.append(x); Y.append(rms / Q); Kr.append(rms)
            print(f"   {j:3d}  {th:6.1f}  {x:6.3f}  {nj:9d}  {Q:7.4f}  {rms:6.3f}  {rms / Q:8.3f}")
        X, Y, Kr = map(np.array, (X, Y, Kr))
        js = [j for j in sorted(H) if j != k and f"p{k:02d}_from{j:02d}_dzp" in Z]
        done = []
        for j, x, y in sorted(zip(js, X, Y), key=lambda q: q[1]):
            near = any(abs(x - x0) < 0.08 and abs(y - y0) < 0.08 * Y.max() for x0, y0 in done)
            ax.annotate(str(j), (x, y), xytext=(-4, -7) if near else (3, 2), textcoords="offset points",
                        fontsize=5.5, color=col, ha="right" if near else "left")
            done.append((x, y))
        tot = Z[f"p{k:02d}_dzp"].std() * 1e3
        print(f"   sum of source kicks {Kr.sum():.2f} mrad against total {tot:.2f} mrad "
              f"(quadrature {np.sqrt((Kr ** 2).sum()):.2f}); correlation with 1-bt*bs*cos: "
              f"{np.corrcoef(X, Kr)[0, 1]:.2f} (kick), {np.corrcoef(X, Y)[0, 1]:.2f} (per unit charge)")
        ax.plot(X, Y, mk, color=col, ms=4, label=f"on pass {k}")
    ax.set_xlabel(r"$1-\beta_t\beta_s\cos\theta$")
    ax.set_ylabel("Vertical kick per source charge (mrad/nC)")
    ax.set_xlim(0, 2.05); ax.set_ylim(0, None)
    ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.3)
    F.save(fig, "fig_persource", a.out)


if __name__ == "__main__":
    main()
