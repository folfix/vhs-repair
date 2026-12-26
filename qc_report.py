"""Quality control: summary of qc_scan.py results.

  python qc_report.py denoised
"""
import os, sys, json
import numpy as np
from run_repair import WORK, scene_bounds

name = sys.argv[1] if len(sys.argv) > 1 else "denoised"
z = np.load(os.path.join(WORK, "qc", f"scan_{name}.npz"))
cols = [str(c) for c in z["cols"]]
d = z["data"]
c = {k: d[:, i] for i, k in enumerate(cols)}
idx = c["idx"].astype(int)
n = len(idx)
print(f"frames {n}")
for k in ("cand", "strong"):
    s, o = c[k + "_src"], c[k + "_out"]
    print(f"{k:7s} mean share of picture: source {s.mean() * 100:6.3f}%  result {o.mean() * 100:6.3f}%   "
          f"(-{(1 - o.sum() / s.sum()) * 100:.1f}%)")
    for thr in (0.002, 0.01, 0.03, 0.10):
        print(f"        frames above {thr * 100:4.1f}%: source {int((s > thr).sum()):6d}  result {int((o > thr).sum()):6d}")
print(f"mean brightness: source {c['y_src'].mean():.1f}  result {c['y_out'].mean():.1f}")
print(f"mean change made to luma: {c['delta'].mean():.2f} levels")
dark = idx[c["y_out"] < 22]
print(f"near-black result frames: {len(dark)}  {dark[:20].tolist()}")

# worst leftovers
order = np.argsort(-c["strong_out"])[:25]
print("worst leftover streaks (frame: source% -> result%):")
print("  " + "  ".join(f"{idx[i]}: {c['strong_src'][i] * 100:.1f}->{c['strong_out'][i] * 100:.1f}" for i in order))

# temporal pops introduced by processing: frame-to-frame change much larger than in the source
cuts = {a for a, b in scene_bounds()}
td_s, td_o = c["td_src"], c["td_out"]
ok = np.isfinite(td_s) & np.isfinite(td_o) & ~np.isin(idx, list(cuts))
excess = np.where(ok, td_o - td_s, -1e9)
order = np.argsort(-excess)[:25]
print(f"frame-to-frame change: source mean {np.nanmean(td_s):.2f}  result mean {np.nanmean(td_o):.2f}")
print("largest NEW jumps between consecutive frames (frame: source -> result):")
print("  " + "  ".join(f"{idx[i]}: {td_s[i]:.1f}->{td_o[i]:.1f}" for i in order))
print(f"frames where result jumps > source + 3 levels: {int((excess > 3).sum())}")
