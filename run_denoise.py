"""Stage 2 runner: temporal denoise of every repaired chunk, in parallel, resumable.

  run_denoise.py [--workers N] [--src DIR] [--out DIR]
"""
import os, sys, json, time, subprocess, argparse
import numpy as np
from multiprocessing import Pool
import vhsfix as V
import vhsdenoise as DN
from run_repair import scene_bounds, WORK


def job(args):
    a, b, lo, hi, src_dir, out_dir = args
    base = os.path.join(out_dir, f"chunk_{a:06d}_{b:06d}")
    if os.path.exists(base + ".mkv"):
        return a, b, b - a, 0.0, True
    t0 = time.time()
    tmp = base + ".part.mkv"
    enc = V.chunk_writer(tmp)
    src = DN.Repaired(src_dir)
    n = 0
    for t, out, sup in DN.denoise_range(src, a, b, lo, hi):
        enc.stdin.write(np.ascontiguousarray(out.transpose(2, 0, 1)).tobytes())
        n += 1
    enc.stdin.close()
    rc = enc.wait()
    if rc != 0 or n != b - a:
        raise RuntimeError(f"chunk {a}-{b}: encoder rc={rc}, frames {n} of {b - a}")
    os.replace(tmp, base + ".mkv")
    return a, b, n, time.time() - t0, False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=13)
    ap.add_argument("--src", default=os.path.join(WORK, "repaired"))
    ap.add_argument("--out", default=os.path.join(WORK, "denoised"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    scenes = scene_bounds()
    jobs = []
    for ca, cb, _ in DN.Repaired(a.src).chunks:
        sc = [s for s in scenes if s[0] <= ca and cb <= s[1]]
        lo, hi = sc[0] if sc else (ca, cb)
        jobs.append((ca, cb, lo, hi, a.src, a.out))
    total = sum(j[1] - j[0] for j in jobs)
    print(f"{len(jobs)} chunks, {total} frames, {a.workers} workers", flush=True)
    t0 = time.time()
    done = 0
    with Pool(a.workers) as pool:
        for ca, cb, n, el, skipped in pool.imap_unordered(job, jobs, chunksize=1):
            done += n
            rate = done / max(time.time() - t0, 1e-6)
            print(f"chunk {ca:6d}-{cb:6d} {'skip' if skipped else f'{el:6.0f}s'}  {done:6d}/{total} "
                  f"({done / total * 100:5.1f}%)  {rate:5.1f} fps  ETA {(total - done) / max(rate, 1e-6) / 60:5.1f} min", flush=True)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
