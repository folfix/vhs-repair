"""Repair the kept parts of the film in parallel chunks.

Each chunk is written losslessly (FFV1, YUV 4:4:4) to <out>/chunk_AAAAAA_BBBBBB.mkv together with
per-frame statistics. Finished chunks are skipped, so the run can be resumed.

  run_repair.py [--workers N] [--out DIR] [--ranges a-b,c-d]
"""
import os, sys, json, time, subprocess, argparse
import numpy as np
from multiprocessing import Pool
import vhsconfig as C
import vhsfix as V

WORK = C.WORK
KEEP = C.KEEP                              # frames kept from the capture: [a, b)
CHUNK = 250
KEYS = ["dmg", "chroma", "unres", "noref", "cand", "zone", "sigma", "dots", "relaxed", "spatial", "carried", "age"]


def scene_bounds():
    cuts = json.load(open(os.path.join(WORK, "analysis", "cuts_mc.json")))["cuts"]
    out = []
    for a, b in KEEP:
        pts = [a] + [c for c in sorted(set(cuts)) if a < c < b] + [b]
        out += list(zip(pts[:-1], pts[1:]))
    return out


def make_jobs(ranges, out_dir):
    scenes = scene_bounds()
    jobs = []
    for lo, hi in scenes:
        for ra, rb in ranges:
            a0, b0 = max(lo, ra), min(hi, rb)
            if a0 >= b0:
                continue
            n = max(1, round((b0 - a0) / CHUNK))
            edges = [a0 + round(i * (b0 - a0) / n) for i in range(n + 1)]
            for a, b in zip(edges[:-1], edges[1:]):
                jobs.append((a, b, lo, hi, out_dir))
    return jobs


def job(args):
    a, b, lo, hi, out_dir = args
    base = os.path.join(out_dir, f"chunk_{a:06d}_{b:06d}")
    if os.path.exists(base + ".mkv") and os.path.exists(base + ".json"):
        return a, b, b - a, 0.0, True
    t0 = time.time()
    tmp = base + ".part.mkv"
    enc = V.chunk_writer(tmp)
    rows = []
    for t, out, st in V.repair_range(a, b, lo, hi):
        enc.stdin.write(np.ascontiguousarray(out.transpose(2, 0, 1)).tobytes())
        rows.append([t] + [round(st[k], 5) for k in KEYS])
    enc.stdin.close()
    rc = enc.wait()
    if rc != 0 or len(rows) != b - a:
        raise RuntimeError(f"chunk {a}-{b}: encoder rc={rc}, frames {len(rows)} of {b - a}")
    os.replace(tmp, base + ".mkv")
    json.dump({"keys": ["frame"] + KEYS, "rows": rows}, open(base + ".json", "w"))
    return a, b, len(rows), time.time() - t0, False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=13)
    ap.add_argument("--out", default=os.path.join(WORK, "repaired"))
    ap.add_argument("--ranges", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ranges = [tuple(int(x) for x in r.split("-")) for r in a.ranges.split(",")] if a.ranges else KEEP
    jobs = make_jobs(ranges, a.out)
    total = sum(j[1] - j[0] for j in jobs)
    print(f"{len(jobs)} chunks, {total} frames, {a.workers} workers", flush=True)
    t0 = time.time()
    done = 0
    # longest-first keeps the tail of the run short
    with Pool(a.workers) as pool:
        for ca, cb, n, el, skipped in pool.imap_unordered(job, jobs, chunksize=1):
            done += n
            rate = done / max(time.time() - t0, 1e-6)
            eta = (total - done) / max(rate, 1e-6)
            print(f"chunk {ca:6d}-{cb:6d} {'skip' if skipped else f'{el:6.0f}s'}  "
                  f"{done:6d}/{total} ({done / total * 100:5.1f}%)  {rate:5.1f} fps  ETA {eta / 60:5.1f} min", flush=True)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
