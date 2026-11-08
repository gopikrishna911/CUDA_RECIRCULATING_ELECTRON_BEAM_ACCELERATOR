# Particle-by-particle comparison: harness_out.txt (tracker code) against syn_crossing.npz (crossing_dump.py).
import sys, numpy as np
d = sys.argv[1]
h = np.loadtxt(f"{d}/harness_out.txt"); z = np.load(f"{d}/syn_crossing.npz")
print(" pass   rms dz' script / tracker [mrad]   max |diff| dz' [mrad]   max rel dz'   rms dy' script / tracker   max rel |dy'|")
worst = 0.0
for k in range(1, 11):
    idx = z[f"p{k:02d}_index"]; sz = z[f"p{k:02d}_dzp"]; sy = z[f"p{k:02d}_dyp"]
    hk = h[h[:, 0] == k]; assert (hk[:, 1] == np.arange(len(hk))).all()
    tz = hk[idx, 2]; ty = hk[idx, 3]
    dz = np.abs(sz - tz).max() * 1e3; worst = max(worst, dz)
    print(f"  {k:3d}      {np.std(sz)*1e3:7.4f} / {np.std(tz)*1e3:7.4f}           {dz:.2e}            {np.abs(sz-tz).max()/np.abs(sz).max():.1e}"
          f"        {np.std(sy)*1e3:7.4f} / {np.std(ty)*1e3:7.4f}      {np.abs(sy-ty).max()/np.abs(sy).max():.1e}")
print(f"largest |dz' difference| over all passes: {worst:.2e} mrad")
