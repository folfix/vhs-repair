"""Quality control: find places where processing INVENTED a fine high-contrast pattern that the
source does not have at that spot (runaway ringing of a recursive fill shows up like this).

  python qc_zebra.py --out repaired --workers 12

Per frame: share of pixels inside such patches. Saved to qc/zebra_<out>.npz.
"""
import os, sys, time, argparse
import numpy as np
import cv2
from multiprocessing import Pool
import vhsfix as V
import vhsdenoise as DN
from run_repair import WORK

TV_MIN = 30.0          # mean step between neighbouring pixels of a line (15x15 window) = violent ripple ...
TV_RATIO = 2.2         # ... that is this many times stronger than in the source at the same place


def density(y):
    """Mean luma step along the line. Tape streaks run along the line, so they add almost nothing."""
    f = y.astype(np.float32)
    d = np.zeros_like(f)
    d[:, 1:] = np.abs(f[:, 1:] - f[:, :-1])
    return cv2.blur(d, (15, 15))


def zebra_mask(src_y, out_y):
    a = density(out_y)
    z = a > TV_MIN
    if not z.any():
        return z
    return z & (a > TV_RATIO * density(src_y))


def job(args):
    directory, a, b = args
    rep = DN.Repaired(directory)
    outs = {i: f for i, f in rep.read(a, b)}
    rows = []
    for k, s in enumerate(V.read_frames(a, b - a)):
        o = outs.get(a + k)
        if o is not None:
            rows.append((a + k, float(zebra_mask(s[:, :, 0], o[:, :, 0]).mean())))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="repaired")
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
    np.savez(os.path.join(WORK, "qc", f"zebra_{a.out}.npz"), data=arr)
    z = arr[:, 1]
    print(f"frames {len(z)}  with any patch {(z > 0).sum()}  >0.1% {(z > 0.001).sum()}  >1% {(z > 0.01).sum()}  max {z.max() * 100:.2f}%")
