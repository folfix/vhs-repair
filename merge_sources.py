"""Stage 0, part 2: merge the extra captures into the main one (see vhsmerge).

  merge_sources.py [--sync sync.json] [--out DIR] [--workers N] [--ranges a-b,c-d]

Writes lossless chunks (FFV1, YUV 4:4:4) with the main capture's frame numbers for every stretch
that at least one extra capture covers, plus per-frame statistics. Finished chunks are skipped.
In the statistics "lost" marks a frame taken as a whole from another capture and "stand_in" says
which one (1 = the first extra capture).
"""
import os, sys, json, time, subprocess, argparse
import numpy as np
from multiprocessing import Pool
import vhsconfig as C
import vhsfix as V
import vhssync as SY
import vhsmerge as MG

CHUNK = 250
WORK = C.WORK


def spans(covered, ranges, bridge=50):
    """Stretches [a, b) of the main timeline to merge: covered frames inside the wanted ranges."""
    out = []
    for ra, rb in ranges:
        idx = np.nonzero(covered[ra:rb])[0] + ra
        if not idx.size:
            continue
        s = p = int(idx[0])
        for t in idx[1:]:
            t = int(t)
            if t - p > bridge:
                out.append((s, p + 1))
                s = t
            p = t
        out.append((s, p + 1))
    return out


def make_jobs(sp, out_dir, sync_file):
    jobs = []
    for a0, b0 in sp:
        n = max(1, round((b0 - a0) / CHUNK))
        edges = [a0 + round(i * (b0 - a0) / n) for i in range(n + 1)]
        jobs += [(a, b, out_dir, sync_file) for a, b in zip(edges[:-1], edges[1:])]
    return jobs


def job(args):
    a, b, out_dir, sync_file = args
    base = os.path.join(out_dir, f"chunk_{a:06d}_{b:06d}")
    if os.path.exists(base + ".mkv") and os.path.exists(base + ".json"):
        return a, b, b - a, 0.0, True
    main_path, extras = SY.load(sync_file)
    own = os.path.normcase(os.path.abspath(main_path)) == os.path.normcase(os.path.abspath(V.SRC))
    lost = (set(V.LOST) if own else set()) | set(json.load(open(sync_file, encoding="utf-8"))["main"].get("repeats", []))
    t0 = time.time()
    tmp = base + ".part.mkv"
    enc = V.chunk_writer(tmp)
    rows = []
    for t, out, st in MG.merge_range(a, b, extras, main_src=None if own else main_path, lost=frozenset(lost),
                                     guessed=SY.load_guessed(sync_file)):
        enc.stdin.write(np.ascontiguousarray(out.transpose(2, 0, 1)).tobytes())
        rows.append([t] + [round(st[k], 5) for k in MG.KEYS])
    enc.stdin.close()
    rc = enc.wait()
    if rc != 0 or len(rows) != b - a:
        raise RuntimeError(f"chunk {a}-{b}: encoder rc={rc}, frames {len(rows)} of {b - a}")
    os.replace(tmp, base + ".mkv")
    json.dump({"keys": ["frame"] + MG.KEYS, "rows": rows}, open(base + ".json", "w"))
    return a, b, len(rows), time.time() - t0, False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", default=os.path.join(WORK, "analysis", "sync.json"))
    ap.add_argument("--out", default=os.path.join(WORK, "merged"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--ranges", default="")
    a = ap.parse_args()
    main_path, extras = SY.load(a.sync)
    if not extras:
        sys.exit("no extra captures in " + a.sync)
    covered = np.zeros(len(extras[0][1]), bool)
    for (_, mp), gs in zip(extras, SY.load_guessed(a.sync)):
        covered |= (mp >= 0) | (gs >= 0)
    own = os.path.normcase(os.path.abspath(main_path)) == os.path.normcase(os.path.abspath(V.SRC))
    ranges = [tuple(int(x) for x in r.split("-")) for r in a.ranges.split(",")] if a.ranges else \
        (C.KEEP if own else [(0, len(covered))])
    os.makedirs(a.out, exist_ok=True)
    jobs = make_jobs(spans(covered, ranges), a.out, a.sync)
    total = sum(j[1] - j[0] for j in jobs)
    print(f"{len(extras)} extra capture(s), {int(covered.sum())} frames covered; "
          f"{len(jobs)} chunks, {total} frames, {a.workers} workers", flush=True)
    t0 = time.time()
    done = 0
    with Pool(a.workers) as pool:
        for ca, cb, n, el, skipped in pool.imap_unordered(job, jobs, chunksize=1):
            done += n
            rate = done / max(time.time() - t0, 1e-6)
            print(f"chunk {ca:6d}-{cb:6d} {'skip' if skipped else f'{el:6.0f}s'}  "
                  f"{done:6d}/{total} ({done / total * 100:5.1f}%)  {rate:5.1f} fps  "
                  f"ETA {(total - done) / max(rate, 1e-6) / 60:5.1f} min", flush=True)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
