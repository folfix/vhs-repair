"""Quality control: measure every frame of the source and of a processed folder with the same
spatial damage detector, plus brightness and frame-to-frame change, so leftovers and
newly introduced temporal pops can be found without watching the whole film.

  python qc_scan.py --out denoised --workers 12
"""
import os, sys, json, time, argparse
import numpy as np
from multiprocessing import Pool
import vhsfix as V
import vhsdenoise as DN
from run_repair import WORK

COLS = ["idx", "cand_src", "strong_src", "y_src", "td_src", "cand_out", "strong_out", "y_out", "td_out", "delta"]


def measure(yuv, prev_y):
    cb, cd, cc, strong = V.candidates(yuv)
    y = yuv[:, :, 0]
    td = float(np.mean(np.abs(y.astype(np.int16) - prev_y))) if prev_y is not None else np.nan
    return float(((cb | cd) > 0).mean()), float((strong > 0).mean()), float(y.mean()), td


def job(args):
    directory, a, b = args
    rep = DN.Repaired(directory)
    outs = {i: f for i, f in rep.read(a - 1, b)}
    rows = []
    prev_s = prev_o = None
    for k, s in enumerate(V.read_frames(a - 1, b - a + 1)):
        i = a - 1 + k
        o = outs.get(i)
        if i >= a and o is not None:
            ms = measure(s, prev_s)
            mo = measure(o, prev_o)
            delta = float(np.mean(np.abs(s[:, :, 0].astype(np.int16) - o[:, :, 0])))
            rows.append((i,) + ms + mo + (delta,))
        prev_s = s[:, :, 0].astype(np.int16)
        prev_o = o[:, :, 0].astype(np.int16) if o is not None else None
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="denoised")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    d = os.path.join(WORK, a.out)
    chunks = [(d, x, y) for x, y, _ in DN.Repaired(d).chunks]
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(job, chunks), 1):
            rows += r
            if n % 20 == 0 or n == len(chunks):
                print(f"{n}/{len(chunks)} chunks  {len(rows)} frames  {time.time() - t0:.0f}s", flush=True)
    rows.sort()
    arr = np.array(rows, np.float64)
    os.makedirs(os.path.join(WORK, "qc"), exist_ok=True)
    np.savez(os.path.join(WORK, "qc", f"scan_{a.out}.npz"), cols=np.array(COLS), data=arr)
    print("saved", arr.shape)
