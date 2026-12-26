"""Find frames that are lost as a whole (a single frame, or 2-4 in a row, of pure garbage in the
middle of a shot). Nothing of such a frame can be repaired; later stages replace it by the frame
before it (or, with several captures of the tape, by the same frame of another capture).

  find_lost.py [--workers N]      -> analysis/lost_frames.json

A "scene cut" that find_cuts.py saw at such a frame is no cut and is removed from analysis/cuts_mc.json.
"""
import os, sys, json, time, argparse
import numpy as np
import cv2
from multiprocessing import Pool
import vhsconfig as C
import vhsfix as V

SCAN = C.path("analysis", "source_scan.npz")


def measure(args):
    """Per frame of the capture as it is: mean change against the frame before, share of unmistakable damage."""
    a, b = args
    V.LOST = set()
    rows = []
    prev = None
    for k, yuv in enumerate(V.read_frames(a - 1, b - a + 1, raw=True)):
        i = a - 1 + k
        y = yuv[:, :, 0].astype(np.int16)
        if i >= a and prev is not None:
            strong = V.candidates(yuv)[3]
            rows.append((i, float(np.mean(np.abs(y - prev))), float((strong > 0).mean())))
        prev = y
    return rows


def small(t0, n):
    out = []
    for f in V.read_frames(t0, n, raw=True):
        y = cv2.GaussianBlur(f[:, :, 0], (0, 0), 2.0)
        out.append(cv2.resize(y, (192, 144), interpolation=cv2.INTER_AREA).astype(np.float32))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) * 2 // 3))
    a = ap.parse_args()
    os.makedirs(C.path("analysis"), exist_ok=True)
    V.LOST = set()                                # look at the capture as it is
    if os.path.exists(SCAN):
        d = np.load(SCAN)["data"]
    else:
        t0 = time.time()
        jobs = [(s, min(s + 1000, kb)) for ka, kb in C.KEEP for s in range(max(ka, 1), kb, 1000)]
        with Pool(a.workers) as pool:
            d = np.array(sorted(r for part in pool.map(measure, jobs, chunksize=1) for r in part), np.float64)
        np.savez(SCAN, data=d)
        print(f"measured {len(d)} frames in {time.time() - t0:.0f}s", flush=True)
    idx = d[:, 0].astype(int)
    td, strong = d[:, 1], d[:, 2]
    pos = {int(t): i for i, t in enumerate(idx)}

    lost = []
    med = np.nanmedian(td)
    for i, t in enumerate(idx):
        if not np.isfinite(td[i]) or td[i] < max(45.0, 2.0 * med):
            continue
        if any(t <= ka for ka, kb in C.KEEP if ka <= t < kb) or (t - 1) not in pos:
            continue
        if lost and t <= lost[-1][1]:
            continue
        fr = small(t - 1, 8)                       # t-1, t, t+1, ... t+6
        if len(fr) < 8:
            continue
        dist = [float(np.mean(np.abs(f - fr[0]))) for f in fr]   # every frame against the one before the run
        jump = dist[1]                                           # into the suspect frame
        for run in (1, 2, 3):
            if dist[run + 1] < 0.45 * jump and jump > 20:
                # the frame right after a wrecked one is often still torn: it is lost too if the next
                # frame is clearly closer to the picture from before the glitch
                # ... or if a tenth of it is unmistakable damage
                while run < 4 and ((dist[run + 1] > 1.6 * dist[run + 2] and dist[run + 1] > 20) or
                                   strong[pos.get(t + run, i)] > 0.10):
                    run += 1
                lost.append((int(t), int(t + run - 1), round(jump, 1), round(dist[run + 1], 1)))
                break
    for la, lb, jump, back in lost:
        print(f"lost {la}-{lb}: change into it {jump}, picture before vs after {back}")
    p = C.path("analysis", "lost_frames.json")
    json.dump({"lost": [[la, lb] for la, lb, _, _ in lost]}, open(p, "w"))
    print(len(lost), "runs ->", p)

    # a "cut" found at a lost frame is no cut: the picture before and after it is the same shot
    pc = C.path("analysis", "cuts_mc.json")
    if os.path.exists(pc):
        j = json.load(open(pc))
        false = [c for c in j["cuts"] if any(la <= c <= lb + 1 for la, lb, _, _ in lost)]
        if false:
            j["cuts"] = [c for c in j["cuts"] if c not in false]
            j["false_cuts"] = sorted(set(j.get("false_cuts", []) + false))
            json.dump(j, open(pc, "w"))
            print("removed false cuts:", false)
