# Particle-by-particle comparison of the tracker's xmode=1,2 kicks (xcheck_x<m>.txt) with the
# independent Python calculation (xref.py output, same dumps and test rows).
# Usage: compare_xcheck.py <xcheck_xM.txt> <ref.npz>
import sys
import numpy as np
h = np.loadtxt(sys.argv[1]); z = np.load(sys.argv[2])
print(" pass   rms dz' Python / tracker [mrad]   max |diff| dz' [mrad]   max rel dz'   max rel dy'")
worst = 0.0
for k in range(1, 11):
    if f"p{k:02d}_index" not in z:
        continue
    idx = z[f"p{k:02d}_index"]; sz = z[f"p{k:02d}_dzp"]; sy = z[f"p{k:02d}_dyp"]
    hk = h[h[:, 0] == k]
    assert len(hk) == len(idx) and (hk[:, 1] == idx).all(), f"pass {k}: test rows differ"
    tz, ty = hk[:, 2], hk[:, 3]
    rz = np.abs(sz - tz).max() / np.abs(sz).max(); ry = np.abs(sy - ty).max() / np.abs(sy).max()
    worst = max(worst, rz, ry)
    print(f"  {k:3d}      {1e3*np.sqrt(np.mean(sz**2)):7.4f} / {1e3*np.sqrt(np.mean(tz**2)):7.4f}"
          f"              {1e3*np.abs(sz-tz).max():.2e}          {rz:.1e}       {ry:.1e}")
print(f"largest relative difference over all passes: {worst:.1e}")
