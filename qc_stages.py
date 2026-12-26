"""Quality control: the same region of one frame after every stage (source, repaired, plated,
denoised), so an artefact can be traced to the stage that introduced it.

  python qc_stages.py 53600 342,214,402,318      (frame, x,y,w,h in source pixels)
"""
import os, sys
import numpy as np
import cv2
import vhsfix as V
import vhsdenoise as DN
from run_repair import WORK

STAGES = ["repaired", "plated", "denoised"]


if __name__ == "__main__":
    t = int(sys.argv[1])
    x, y, w, h = [int(v) for v in sys.argv[2].split(",")]
    if len(sys.argv) > 3:                      # optional: folders to compare instead of the stages
        STAGES = sys.argv[3].split(",")
    tiles = [("source", next(V.read_frames(t, 1)))]
    for s in STAGES:
        d = os.path.join(WORK, s)
        got = [f for i, f in DN.Repaired(d).read(t, t + 1)] if os.path.isdir(d) else []
        if got:
            tiles.append((s, got[0]))
    out = []
    for name, f in tiles:
        c = V.bgr(f)[y:y + h, x:x + w]
        c = cv2.resize(c, (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
        cv2.putText(c, name, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        out.append(c)
        yy = f[y:y + h, x:x + w, 0]
        print(f"{name:9s} Y min {yy.min():3d} max {yy.max():3d} mean {yy.mean():6.1f}   =0: {(yy == 0).mean() * 100:5.2f}%  =255: {(yy == 255).mean() * 100:5.2f}%")
    rows = [np.hstack(out[i:i + 2]) for i in range(0, len(out), 2)]
    if len(rows) > 1 and rows[-1].shape[1] != rows[0].shape[1]:
        rows[-1] = np.hstack([rows[-1], np.zeros_like(rows[-1])])
    p = os.path.join(WORK, "qc", f"stages_{t:06d}_{x}_{y}.jpg")
    cv2.imwrite(p, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(p)
