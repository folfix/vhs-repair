"""Test of the multi-capture stage (vhssync + vhsmerge) on synthetic captures with a known truth.

A clean stretch of an already processed film is turned into three "captures" of the same tape:
each gets its own noise, its own dropouts, its own picture shift, line jitter and levels; the
extra captures also start at another frame and one of them loses a frame on the way. The stage
must find the frame correspondence and bring the damaged pixels of the main capture back.

  test_merge_synth.py --base DIR --from 5500 --count 240 --out DIR
"""
import os, sys, json, argparse, subprocess
import numpy as np
import cv2
import vhsfix as V
import vhsdenoise as DN
import vhssync as SY
import vhsmerge as MG

W, H = V.W, V.H


def damage(rng, yuv, heavy):
    out = yuv.copy()
    mask = np.zeros((H, W), bool)

    def streak(y0, th, x0, x1, val):
        y1 = min(H - 3, y0 + th)
        n = rng.normal(0, 4, (y1 - y0, x1 - x0))
        out[y0:y1, x0:x1, 0] = np.clip(val + n, 0, 255)
        out[y0:y1, x0:x1, 1:] = 128
        mask[y0:y1, x0:x1] = True

    for _ in range(rng.poisson(7)):
        x0 = int(rng.integers(0, W - 40))
        streak(int(rng.integers(4, H - 8)), int(rng.choice([1, 1, 2, 2, 3, 5])), x0,
               min(W, x0 + int(rng.integers(20, 400))), 235 if rng.random() < 0.75 else 20)
    if heavy == "band":                                   # a band of dense streaks (tracking trouble)
        top = int(rng.integers(20, H - 80))
        for y in range(top, top + 45):
            if rng.random() < 0.55:
                x0 = int(rng.integers(0, W - 60))
                streak(y, 1, x0, min(W, x0 + int(rng.integers(60, 500))), 235 if rng.random() < 0.7 else 20)
    if heavy == "bar":                                    # one thick burnt-out bar
        y0, x0 = int(rng.integers(40, H - 60)), int(rng.integers(0, W - 260))
        streak(y0, int(rng.integers(14, 22)), x0, x0 + int(rng.integers(150, 260)), 238)
    return out, mask


def capture(rng, base, dx, dy, gain, off):
    """What one playback of the base frame would look like."""
    jit = cv2.GaussianBlur(rng.normal(0, 0.6, (H, 1)).astype(np.float32), (1, 7), 0.01, sigmaY=1.0)
    mx = np.tile(np.arange(W, dtype=np.float32), (H, 1)) - dx - jit
    my = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W)) - dy
    f = cv2.remap(base, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    f[:, :, 0] = gain * f[:, :, 0] + off + rng.normal(0, 5.0, (H, W))
    f[:, :, 1:] += rng.normal(0, 2.0, (H, W, 2))
    r = rng.random()
    out, mask = damage(rng, np.clip(np.rint(f), 0, 255).astype(np.uint8), "band" if r < 0.12 else "bar" if r < 0.2 else None)
    return out, mask


def writer(path):
    return subprocess.Popen(
        [V.FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv444p", "-s", f"{W}x{H}",
         "-r", V.FPS_STR, "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-g", "12",
         "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)


def put(enc, yuv):
    enc.stdin.write(np.ascontiguousarray(yuv.transpose(2, 0, 1)).tobytes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--from", dest="first", type=int, default=5500)
    ap.add_argument("--count", type=int, default=240)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jpg", type=int, default=3, help="comparison pictures to save")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = [f for _, f in DN.Repaired(a.base).read(a.first, a.first + a.count)]
    n = len(base)
    print(f"{n} base frames", flush=True)

    # --- three synthetic captures -------------------------------------------------------------
    rng = np.random.default_rng(7)
    spec = dict(A=dict(dx=0.0, dy=0.0, gain=1.0, off=0.0, lead=0, drop=None, first=0),
                B=dict(dx=2.3, dy=-0.8, gain=1.06, off=-4.0, lead=30, drop=100, first=0),
                C=dict(dx=-1.4, dy=0.6, gain=0.95, off=3.0, lead=0, drop=None, first=10))
    paths, masks, expect = {}, {}, {}
    for name, s in spec.items():
        paths[name] = os.path.join(a.out, f"{name}.mp4")
        enc = writer(paths[name])
        for _ in range(s["lead"]):                       # something else before the common part
            put(enc, np.dstack([rng.integers(16, 40, (H, W), dtype=np.uint8), np.full((H, W, 2), 128, np.uint8)]))
        mp = np.full(n, -1, np.int64)
        j = s["lead"]
        ms = {}
        for t in range(s["first"], n):
            if t == s["drop"]:
                continue
            fr, m = capture(rng, base[t], s["dx"], s["dy"], s["gain"], s["off"])
            put(enc, fr)
            mp[t] = j
            if name == "A":
                ms[t] = m
            j += 1
        enc.stdin.close()
        enc.wait()
        masks[name], expect[name] = ms, mp

    # --- time alignment -----------------------------------------------------------------------
    ok = True
    extras = []
    for name in ("B", "C"):
        mp, rep = SY.align(paths["A"], paths[name], a.out)
        wrong = int((mp != expect[name]).sum())
        print(f"sync {name}: offset {rep['offset']:+d}  score {rep['score']:.3f} (elsewhere {rep['runner_up']:.3f})  "
              f"runs {rep['runs']}  frames mapped differently than the truth: {wrong}", flush=True)
        ok &= wrong <= 4
        extras.append((paths[name], mp))

    # --- merging --------------------------------------------------------------------------------
    srcs = list(V.read_frames(0, n, src=paths["A"]))
    def score(label, ex):
        e_dmg_before, e_dmg_after, e_ok_before, e_ok_after, fixed, total, taken = [], [], [], [], 0, 0, []
        shots = {}
        for t, out, st in MG.merge_range(0, n, ex, main_src=paths["A"]):
            src = srcs[t]
            m = masks["A"][t]
            tr = base[t][:, :, 0].astype(np.float32)
            eb = np.abs(src[:, :, 0].astype(np.float32) - tr)
            ea = np.abs(out[:, :, 0].astype(np.float32) - tr)
            if m.any():
                e_dmg_before.append(eb[m].mean()); e_dmg_after.append(ea[m].mean())
                fixed += int((ea[m] < 20).sum()); total += int(m.sum())
            e_ok_before.append(eb[~m].mean()); e_ok_after.append(ea[~m].mean())
            taken.append(st["taken"])
            if t in (40, 100, 101, 170)[:a.jpg + 1]:
                shots[t] = (src, out)
        print(f"{label}: damaged pixels of the main capture - error {np.mean(e_dmg_before):.1f} -> {np.mean(e_dmg_after):.1f} levels, "
              f"{fixed / max(total, 1) * 100:.1f}% back within 20 levels of the truth; "
              f"undamaged pixels - error {np.mean(e_ok_before):.2f} -> {np.mean(e_ok_after):.2f}; "
              f"mean share replaced {np.mean(taken) * 100:.2f}% (damaged share {total / (n * W * H) * 100:.2f}%)", flush=True)
        for t, (src, out) in shots.items():
            row = np.hstack([src, out, base[t]])
            cv2.imwrite(os.path.join(a.out, f"cmp_{label}_{t:03d}.jpg"), V.bgr(row), [cv2.IMWRITE_JPEG_QUALITY, 90])
        return fixed / max(total, 1), np.mean(e_ok_after) - np.mean(e_ok_before)

    r1, d1 = score("A+B", extras[:1])
    r2, d2 = score("A+B+C", extras)
    ok &= r1 > 0.6 and r2 > 0.8 and d1 < 0.3 and d2 < 0.3
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
