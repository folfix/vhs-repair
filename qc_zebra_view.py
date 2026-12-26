"""Show where qc_zebra flags a frame: source | first folder | second folder, flagged patches outlined.

  qc_zebra_view.py FRAME[,FRAME...] DIR1,DIR2 [OUTDIR]
"""
import os, sys
import numpy as np
import cv2
import vhsfix as V
import vhsdenoise as DN
from run_repair import WORK
from qc_zebra import zebra_mask

frames = [int(x) for x in sys.argv[1].split(",")]
dirs = sys.argv[2].split(",")
out_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(WORK, "qc")
for t in frames:
    src = next(V.read_frames(t, 1))
    tiles = [V.bgr(src)]
    box = None
    for d in dirs:
        fr = next(DN.Repaired(os.path.join(WORK, d)).read(t, t + 1))[1]
        m = zebra_mask(src[:, :, 0], fr[:, :, 0])
        im = V.bgr(fr)
        cs, _ = cv2.findContours(cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cs, -1, (0, 255, 255), 1)
        cv2.putText(im, f"{d} {m.mean() * 100:.2f}%", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
        if m.any():
            ys, xs = np.nonzero(m)
            box = (int(xs.mean()), int(ys.mean()))
    row = np.hstack(tiles)
    if box:                                              # enlarged detail around the flagged place
        x0 = int(np.clip(box[0] - 96, 0, V.W - 192)); y0 = int(np.clip(box[1] - 72, 0, V.H - 144))
        det = np.hstack([cv2.resize(tl[y0:y0 + 144, x0:x0 + 192], (768, 576), interpolation=cv2.INTER_NEAREST) for tl in tiles])
        row = np.vstack([row, det])
    cv2.imwrite(os.path.join(out_dir, f"zebra_{t:06d}.jpg"), row, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("written", t)
