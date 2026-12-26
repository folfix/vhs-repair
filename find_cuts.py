"""Scene-cut detection for every frame pair: a cut is where motion compensation between
two consecutive frames fails almost everywhere, while it works before and after.

Output: analysis/cuts_mc.json  {"valid": [...per-frame share...], "cuts": [...]}
"""
import os, sys, json, time
import numpy as np
import cv2
from multiprocessing import Pool
import vhsconfig as C
import vhsfix as V

OUT = C.path("analysis")
KEEP = C.KEEP


def work(args):
    a, b = args                       # compute valid share for transitions (i-1 -> i), i in [a, b)
    lo = max(a - 1, 0)
    prev = None
    out = []
    idx = lo
    for yuv in V.read_frames(lo, b - lo):
        y = yuv[:, :, 0]
        tb = cv2.morphologyEx(y, cv2.MORPH_TOPHAT, V.K_V7)
        td = cv2.morphologyEx(y, cv2.MORPH_BLACKHAT, V.K_V7)
        cand = cv2.dilate(((tb > 30) | (td > 30)).astype(np.uint8), V.K_GROW)
        half = V.make_half(y, cand)
        if prev is not None and idx >= a:
            fl, bad = V.raw_flow(half, prev)
            # share of well-compensated pixels, plus plain similarity of the small images
            out.append((idx, 1.0 - float(bad.mean()), float(np.abs(half.astype(np.int16) - prev).mean())))
        prev = half
        idx += 1
    return out


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    for a, b in KEEP:
        for s in range(a, b, 1200):
            jobs.append((s, min(s + 1200, b)))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as pool:
        res = pool.map(work, jobs, chunksize=1)
    rows = sorted(r for part in res for r in part)
    idx = np.array([r[0] for r in rows])
    valid = np.array([r[1] for r in rows])
    diff = np.array([r[2] for r in rows])
    pos = {int(i): k for k, i in enumerate(idx)}
    cuts = []
    for k, i in enumerate(idx):
        if valid[k] < 0.30:
            # neighbours must be compensable, otherwise it is a damage burst / fast pan, not a cut
            before = [valid[pos[j]] for j in range(i - 3, i) if j in pos]
            after = [valid[pos[j]] for j in range(i + 1, i + 4) if j in pos]
            if before and after and max(before) > 0.55 and max(after) > 0.55:
                cuts.append(int(i))
    merged = []
    for c in cuts:
        if merged and c - merged[-1] < 4:
            continue
        merged.append(c)
    json.dump({"idx": idx.tolist(), "valid": valid.tolist(), "diff": diff.tolist(), "cuts": merged},
              open(os.path.join(OUT, "cuts_mc.json"), "w"))
    print(f"transitions: {len(idx)}  cuts: {len(merged)}  time {time.time() - t0:.0f}s")
    print(" ".join(f"{c}({c / V.FPS // 60:02.0f}:{c / V.FPS % 60:04.1f})" for c in merged))
    lowq = np.percentile(valid, [1, 5, 25, 50])
    print("valid share percentiles p1 p5 p25 p50:", " ".join(f"{x:.2f}" for x in lowq))
