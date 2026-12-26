"""Quality control: before/after pictures taken from the source capture and the FINISHED film.

  python qc_view.py 3905 7651 28010        (numbers = frame numbers of the source capture)

Left: source (cropped and enlarged the same way, nothing else). Right: finished film.
"""
import os, sys, subprocess
import numpy as np
import cv2
import vhsconfig as C
import vhsfix as V
from run_repair import WORK, KEEP

FINAL = C.OUTPUT
OW, OH = C.OUT_SIZE


def out_index(s):
    n = 0
    for a, b in KEEP:
        if a <= s < b:
            return n + s - a
        n += b - a
    return None


def grab(path, idx, vf):
    ss = max(idx / V.FPS - 0.01, 0.0)
    cmd = [V.FF, "-hide_banner", "-loglevel", "error", "-ss", f"{ss:.4f}", "-i", path, "-frames:v", "1", "-an",
           "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    buf = subprocess.run(cmd, stdout=subprocess.PIPE).stdout
    if len(buf) < OW * OH * 3:
        return None
    return np.frombuffer(buf, np.uint8).reshape(OH, OW, 3)


if __name__ == "__main__":
    out_dir = os.path.join(WORK, "qc")
    os.makedirs(out_dir, exist_ok=True)
    crop = None
    args = sys.argv[1:]
    if "--crop" in args:                       # --crop x,y,w,h in pixels of the finished film
        k = args.index("--crop")
        crop = [int(v) for v in args[k + 1].split(",")]
        del args[k:k + 2]
    for s in [int(x) for x in args]:
        n = out_index(s)
        if n is None:
            print(s, "is outside the kept ranges")
            continue
        src = grab(V.SRC, s, f"crop={V.W - C.CROP[0] - C.CROP[2]}:{V.H - C.CROP[1] - C.CROP[3]}:{C.CROP[0]}:{C.CROP[1]},scale={OW}:{OH}:flags=bicubic")
        fin = grab(FINAL, n, "null")
        if src is None or fin is None:
            print(s, "could not be read")
            continue
        if crop:
            x, y, w, h = crop
            img = np.hstack([src[y:y + h, x:x + w], fin[y:y + h, x:x + w]])
            p = os.path.join(out_dir, f"crop_{s:06d}_{x}_{y}.jpg")
        else:
            img = np.hstack([src, fin])
            img = cv2.resize(img, (OW * 2 * 2 // 3, OH * 2 // 3), interpolation=cv2.INTER_AREA)
            cv2.putText(img, f"source {s}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.putText(img, f"result {n}  ({n / V.FPS:.1f}s)", (OW * 2 // 3 + 16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            p = os.path.join(out_dir, f"cmp_{s:06d}.jpg")
        cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(p)
