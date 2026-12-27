"""After the source of some frames has changed (a capture was added and merged, or the merge was
redone), delete only the intermediate results that depend on those frames, so that run_all.py
recomputes just that part of the film.

  invalidate.py [--range A-B[,C-D...]] [--reach 7500] [--dry]

Without --range the frames covered by the merged chunks (stage 0) are taken. Several ranges are
handled one by one: what lies between them stays.
  repaired/  chunks touching the range (a chunk depends only on frames close to it)
  keys/      key frames of the shots touching the range
  plated/    chunks of all shots within --reach frames of the range (the scene plate may have
             used key frames from there)
  denoised/  the same chunks
"""
import os, re, glob, argparse
import vhsconfig as C
import vhsfix as V
from run_repair import scene_bounds

ap = argparse.ArgumentParser()
ap.add_argument("--range", default="")
ap.add_argument("--reach", type=int, default=7500)
ap.add_argument("--dry", action="store_true", help="only list what would be deleted")
a = ap.parse_args()

if a.range:
    spans = [tuple(int(x) for x in r.split("-")) for r in a.range.split(",")]
else:
    spans = [(x, y) for x, y, _ in V.merged_chunks()]
if not spans:
    raise SystemExit("nothing to invalidate: no --range and no merged chunks")
shots = scene_bounds()
touch = lambda x, y, p, q: x < q and p < y                 # [x, y) overlaps [p, q)
hit = lambda x, y, m: any(touch(x, y, p - m, q + m) for p, q in spans)     # ... one of the ranges, widened by m
near = [(s, e) for s, e in shots if hit(s, e, a.reach)]
own = [(s, e) for s, e in shots if hit(s, e, 0)]


def chunks(folder, pattern=r"chunk_(\d+)_(\d+)\."):
    for p in sorted(glob.glob(C.path(folder, "*"))):
        m = re.search(pattern, os.path.basename(p))
        if m:
            yield int(m.group(1)), int(m.group(2)), p


gone = []
for x, y, p in chunks("repaired"):
    if hit(x, y, 60):
        gone.append(p)
for x, y, p in chunks("keys", r"keys_(\d+)_(\d+)\."):
    if any(touch(x, y, s, e) for s, e in own):
        gone.append(p)
for folder in ("plated", "denoised"):
    for x, y, p in chunks(folder):
        if any(touch(x, y, s, e) for s, e in near):
            gone.append(p)
    if os.path.exists(C.path(folder, "concat.txt")):
        gone.append(C.path(folder, "concat.txt"))
size = sum(os.path.getsize(p) for p in gone)
print(f"changed frames in {len(spans)} range(s), {min(s[0] for s in spans)}-{max(s[1] for s in spans)}: "
      f"{len(own)} shot(s) touched, {len(near)} within reach; "
      f"{len(gone)} files, {size / 1e9:.1f} GB {'would be ' if a.dry else ''}deleted")
if not a.dry:
    for p in gone:
        os.remove(p)
