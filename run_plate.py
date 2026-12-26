"""Stage 1b runner: scene-plate reconstruction of heavily damaged frames, parallel and resumable.

  run_plate.py [--workers N] [--src DIR] [--out DIR] [--reach FRAMES] [--chain]

Step 1 prepares, once per shot, its key frames (and the camera-motion chain when --chain is given)
        -> keys/keys_LO_HI.npz
Step 2 processes every repaired chunk. Key frames are taken from the chunk's own shot AND from the
        other shots within --reach frames (default 7500 = 5 minutes): if the camera returns to the
        same place after a cut, those clean frames are used too. A key frame from another shot is
        used only if it registers to the current frame by image features.
"""
import os, sys, json, time, subprocess, argparse
import numpy as np
from multiprocessing import Pool
import vhsfix as V
import vhsdenoise as DN
import vhsplate as PL
from run_repair import scene_bounds, WORK

KEYDIR = os.environ.get("VHS_KEYDIR", os.path.join(WORK, "keys"))
INFO = ["plate", "restored", "keys", "zone", "mode", "bars"]
MAX_FOREIGN = 64          # key frames taken from other shots, per chunk


def key_path(lo, hi):
    return os.path.join(KEYDIR, f"keys_{lo:06d}_{hi:06d}.npz")


def prep_keys(args):
    lo, hi, src_dir, chain = args
    p = key_path(lo, hi)
    if os.path.exists(p):
        return lo, hi, -1
    src = DN.Repaired(src_dir)
    stats = {k: v for k, v in PL.load_stats(src_dir).items() if lo <= k < hi}
    keys = PL.load_keys(src, lo, hi, stats)
    d = {"idx": np.array([k.idx for k in keys], np.int32)}
    for n, k in enumerate(keys):
        d[f"rep{n}"] = k.rep
        d[f"intact{n}"] = k.intact
        d[f"half{n}"] = k.half
        d[f"kp{n}"] = k.kp
        d[f"des{n}"] = k.des if k.des is not None else np.zeros((0, 128), np.float32)
    if chain:
        C, bad = PL.chain_shot(src, lo, hi)
        loc = PL.pick_local(lo, hi, stats)
        d["C"] = C
        d["bad"] = bad
        d["local_idx"] = np.array([i for i, _ in loc], np.int32)
        d["local_dmg"] = np.array([x for _, x in loc], np.float32)
    np.savez(p + ".tmp.npz", **d)
    os.replace(p + ".tmp.npz", p)
    return lo, hi, len(keys)


def read_keys(lo, hi, only=None):
    """Key frames of a shot; `only(idx)` selects which ones to load."""
    z = np.load(key_path(lo, hi))
    keys = []
    for n, i in enumerate(z["idx"]):
        if only is not None and not only(int(i)):
            continue
        k = PL.Fr.__new__(PL.Fr)
        k.idx = int(i)
        k.orig = None
        k.rep = z[f"rep{n}"]
        k.intact = z[f"intact{n}"]
        k.half = z[f"half{n}"]
        k.kp = z[f"kp{n}"]
        des = z[f"des{n}"]
        k.des = des if len(des) else None
        k.zone = None
        k.core = None
        k.zone_area = 0.0
        keys.append(k)
    return keys, z


def job(args):
    a, b, lo, hi, src_dir, out_dir, reach, chain, scenes = args
    base = os.path.join(out_dir, f"chunk_{a:06d}_{b:06d}")
    if os.path.exists(base + ".mkv") and os.path.exists(base + ".json"):
        return a, b, b - a, 0.0, True, 0
    t0 = time.time()
    tmp = base + ".part.mkv"
    enc = V.chunk_writer(tmp)
    src = DN.Repaired(src_dir)
    keys, z = read_keys(lo, hi)
    # clean frames of the neighbouring shots within reach (nearest first, limited number)
    mid = (a + b) // 2
    foreign = []
    for slo, shi in scenes:
        if (slo, shi) == (lo, hi) or shi < a - reach or slo > b + reach or not os.path.exists(key_path(slo, shi)):
            continue
        fk, _ = read_keys(slo, shi, only=lambda i: a - reach <= i <= b + reach)
        foreign += fk
    foreign.sort(key=lambda k: abs(k.idx - mid))
    keys = keys + foreign[:MAX_FOREIGN]
    local = None
    if chain and "C" in z.files:
        local = PL.LocalKeys(src, list(zip(z["local_idx"].tolist(), z["local_dmg"].tolist())), lo, z["C"], z["bad"])
    rows = []
    heavy = 0
    for t, out, info in PL.plate_range(src, a, b, lo, hi, None, keys=keys, local=local):
        enc.stdin.write(np.ascontiguousarray(out.transpose(2, 0, 1)).tobytes())
        rows.append([t] + [round(float(info[k]), 5) for k in INFO])
        heavy += info["keys"] > 0
    enc.stdin.close()
    rc = enc.wait()
    if rc != 0 or len(rows) != b - a:
        raise RuntimeError(f"chunk {a}-{b}: encoder rc={rc}, frames {len(rows)} of {b - a}")
    os.replace(tmp, base + ".mkv")
    json.dump({"keys": ["frame"] + INFO, "rows": rows}, open(base + ".json", "w"))
    return a, b, len(rows), time.time() - t0, False, heavy


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--src", default=os.path.join(WORK, "repaired"))
    ap.add_argument("--out", default=os.path.join(WORK, "plated"))
    ap.add_argument("--reach", type=int, default=7500)
    ap.add_argument("--chain", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(KEYDIR, exist_ok=True)
    scenes = scene_bounds()
    chunks = DN.Repaired(a.src).chunks
    used = sorted({s for s in scenes for ca, cb, _ in chunks if s[0] <= ca and cb <= s[1]})
    t0 = time.time()
    with Pool(a.workers) as pool:
        print(f"step 1: key frames for {len(used)} shots", flush=True)
        for lo, hi, n in pool.imap_unordered(prep_keys, [(lo, hi, a.src, a.chain) for lo, hi in used], chunksize=1):
            print(f"  shot {lo:6d}-{hi:6d}: {'cached' if n < 0 else str(n) + ' key frames'}", flush=True)
        print(f"step 1 done in {(time.time() - t0) / 60:.1f} min", flush=True)
        jobs = []
        for ca, cb, _ in chunks:
            sc = [s for s in scenes if s[0] <= ca and cb <= s[1]]
            if not sc:
                raise RuntimeError(f"chunk {ca}-{cb} belongs to no shot")
            jobs.append((ca, cb, sc[0][0], sc[0][1], a.src, a.out, a.reach, a.chain, used))
        total = sum(j[1] - j[0] for j in jobs)
        print(f"step 2: {len(jobs)} chunks, {total} frames, {a.workers} workers, reach {a.reach} frames, "
              f"chain {'on' if a.chain else 'off'}", flush=True)
        t1 = time.time()
        done = 0
        for ca, cb, n, el, skipped, heavy in pool.imap_unordered(job, jobs, chunksize=1):
            done += n
            rate = done / max(time.time() - t1, 1e-6)
            print(f"chunk {ca:6d}-{cb:6d} {'skip' if skipped else f'{el:6.0f}s'} heavy {heavy:4d}  {done:6d}/{total} "
                  f"({done / total * 100:5.1f}%)  {rate:5.1f} fps  ETA {(total - done) / max(rate, 1e-6) / 60:5.1f} min", flush=True)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
