"""Why did a pixel of the main capture stay damaged? Dumps the decision masks of the merge for one frame.

  debug_merge.py SYNC.json FRAME OUT.jpg [x,y,w,h]
"""
import sys, os
import numpy as np
import cv2
import vhsfix as V
import vhssync as SY
import vhsmerge as MG

main_path, extras = SY.load(sys.argv[1])
t = int(sys.argv[2])
box = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0, 0, V.W, V.H]
own = os.path.normcase(os.path.abspath(main_path)) == os.path.normcase(os.path.abspath(V.SRC))
fa = V.F(t, next(V.read_frames(t, 1, src=None if own else main_path, raw=True)))
tiles = [("main", V.bgr(fa.yuv))]
al = []
for path, mp in extras:
    j = int(mp[t])
    if j < 0:
        print("no frame in", path)
        continue
    fb = V.F(j, next(V.read_frames(j, 1, src=path)))
    fl, bad = V.raw_flow(fa.half, fb.half)
    print(f"{os.path.basename(path)} frame {j}: flow directly usable {100 - bad.mean() * 100:.1f}%")
    r = MG.register(fa, fb)
    if r is None:
        print("  does not connect")
        continue
    bw, usable, info = r
    print(f"  shift {info['shift'][0]:+.2f},{info['shift'][1]:+.2f}  levels {['%.3f' % v for v in info['levels']]}  usable {usable.mean() * 100:.1f}%")
    al.append((bw, usable))
    tiles.append((os.path.basename(path) + " aligned", V.bgr(bw)))
    tiles.append(("usable", cv2.cvtColor(usable.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)))
if al:
    wit = []
    for u in (t - 1, t + 1):
        fr = next(V.read_frames(u, 1, src=None if own else main_path, raw=True), None) if u >= 0 else None
        wit.append(MG.witness(fa, V.F(u, fr)) if fr is not None else None)
    out, st = MG.merge_frame(fa, al, wit[0], wit[1])
    print({k: round(v, 4) for k, v in st.items()})
    tiles.append(("merged", V.bgr(out)))
    ch = (out != fa.yuv).any(2)
    tiles.append(("replaced", cv2.cvtColor(ch.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)))
    tiles.append(("candidates of main", cv2.cvtColor(((fa.cb | fa.cd | fa.cc) > 0).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)))
x, y, w, h = box
row = []
for name, im in tiles:
    im = np.ascontiguousarray(im[y:y + h, x:x + w])
    cv2.putText(im, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    row.append(im)
n = (len(row) + 1) // 2
while len(row) < 2 * n:
    row.append(np.zeros_like(row[0]))
cv2.imwrite(sys.argv[3], np.vstack([np.hstack(row[:n]), np.hstack(row[n:])]), [cv2.IMWRITE_JPEG_QUALITY, 90])
