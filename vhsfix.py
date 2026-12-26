"""VHS dropout repair engine (v3).

For every frame:
  1. find *candidate* damage (thin and thick horizontal bright/dark streaks, chroma streaks),
  2. motion-compensate the neighbouring frames (t-3..t+3) onto the current one,
  3. confirm damage where the current pixel disagrees with clean neighbours,
  4. rebuild confirmed pixels from the nearest clean motion-compensated neighbours:
       pass 1: references = raw neighbours, candidate pixels excluded,
       pass 2: references = pass-1 repaired neighbours, motion re-estimated on repaired frames,
       pass 3: past references = already finished frames (recursive), future = pass-2 frames;
               inside heavily damaged zones the motion field is extended from the intact
               surroundings, so the picture underneath can be carried over from other frames,
  5. inside heavy zones every pixel that disagrees with the references is rebuilt,
  6. whatever still has no temporal source is filled from the lines above/below.
"""
import os
import re
import glob
import json
import subprocess
import numpy as np
import cv2
import vhsconfig as C

FF = C.FFMPEG
SRC = C.SOURCE
# frames lost as a whole (written by find_lost.py); read_frames() replaces them by their predecessor
_LOST_FILE = C.path("analysis", "lost_frames.json")
try:
    LOST = {t for a, b in json.load(open(_LOST_FILE))["lost"] for t in range(a, b + 1)}
except (OSError, ValueError, KeyError):
    LOST = set()
W, H, FPS, FPS_STR, NFRAMES = C.W, C.H, C.FPS, C.FPS_STR, C.NFRAMES
# Colour properties of the source, declared for raw frames piped into ffmpeg. They must be INPUT
# options. Given as output options they make ffmpeg convert the pixel values to match them:
# untagged raw SD frames are taken for BT.601 and silently re-matrixed to BT.709, so a "lossless"
# file is no longer a copy of what was computed.
COLOR_ARGS = [x for k, opt in (("range", "-color_range"), ("space", "-colorspace"),
                               ("primaries", "-color_primaries"), ("trc", "-color_trc"))
              if C.COLOR.get(k) for x in (opt, C.COLOR[k])]
HW, HH = W // 2, H // 2
R = 3                                   # temporal radius
OFFS = [-1, 1, -2, 2, -3, 3]

P = dict(
    th_cand=22,        # top-hat threshold for thin streak candidates (luma levels)
    run_cand=7,        # min horizontal run of a thin candidate (px)
    th_thick=42,       # top-hat threshold for thick (up to 14 rows) bars
    run_thick=15,      # min horizontal run of a thick bar
    th_dev=20,         # deviation from both temporal references to confirm a candidate
    th_dev1=30,        # ... when only one temporal side is available
    th_imp=36,         # deviation for shape-free impulse detection
    th_agree=14,       # max disagreement between the two references for impulse detection
    valid_k=2.3,       # MC residual may be this many times the frame's noise floor
    valid_min=13.0,    # ... but never demand less than this
    valid_s=7.0,       # max blurred *signed* residual (structural mismatch)
    th_chroma=14,      # chroma streak candidate threshold
    th_cdev=12,        # chroma deviation from references
    th_strong=70,      # spatial-only streak strength when no temporal reference exists
    th_soft=8,         # deviation needed inside the grown neighbourhood of confirmed damage
    zone_density=0.16, # confirmed-damage density that makes a "heavy zone"
    th_dstreak=24,     # min streak strength in the difference-to-reference image
    th_dstreak_zone=18,# ... inside heavy zones
    k_dstreak=2.8,     # ... and in units of the frame's noise sigma
    k_dstreak_zone=2.1,
    k_soft=0.9,        # soft-grow threshold in noise sigmas
    th_dot=34, k_dot=3.6,            # small spots: min strength / noise sigmas
    th_dot_zone=24, k_dot_zone=2.6,  # ... inside heavy zones
    th_relax=40,       # relaxed temporal fill must be this close to the spatial estimate
    ext_support=0.06,  # min share of reliable motion vectors nearby to extend motion into a zone
    anchor_keep=48,    # finished frames kept as origins for content carried forward (frames)
    gen_max=8,         # how many times carried content may be re-based on a newer frame
)

cv2.setNumThreads(1)
K_V7 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7))
K_V11 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11))
K_V15 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
K_33 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
K_55 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
K_H5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
K_H7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))
K_H13 = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 1))
K_GROW = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3))
K_CGROW = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 5))
K_ZONE = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9))

_GX, _GY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
_GXh, _GYh = np.meshgrid(np.arange(HW, dtype=np.float32), np.arange(HH, dtype=np.float32))


_MERGED = None


def merged_chunks():
    """Chunks written by merge_sources.py (stage 0): the main capture with damage replaced from
    other captures of the same tape. Where they exist they ARE the source for every later stage."""
    global _MERGED
    if _MERGED is None:
        _MERGED = []
        for p in glob.glob(os.path.join(os.environ.get("VHS_MERGED") or C.path("merged"), "chunk_*.mkv")):
            m = re.search(r"chunk_(\d+)_(\d+)\.mkv$", p)
            if m and ".part" not in p:
                _MERGED.append((int(m.group(1)), int(m.group(2)), p))
        _MERGED.sort()
    return _MERGED


def _read_chunk(path, skip, count):
    """Frames [skip, skip + count) of a lossless chunk file."""
    n = W * H * 3
    cmd = [FF, "-hide_banner", "-loglevel", "error", "-ss", f"{max(skip / FPS - 0.01, 0.0):.4f}", "-i", path,
           "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "yuv444p", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=n * 4)
    try:
        for _ in range(count):
            buf = p.stdout.read(n)
            if len(buf) < n:
                raise RuntimeError(f"short read in {path}")
            yield np.ascontiguousarray(np.frombuffer(buf, np.uint8).reshape(3, H, W).transpose(1, 2, 0))
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def chunk_writer(path):
    """ffmpeg process that takes raw YUV 4:4:4 frames on stdin and writes a lossless chunk file."""
    return subprocess.Popen(
        [FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv444p",
         "-s", f"{W}x{H}", "-r", FPS_STR] + COLOR_ARGS +
        ["-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "4", path], stdin=subprocess.PIPE)


def check_lossless(folder):
    """Write a frame of every possible value through chunk_writer and read it back; raises if a
    single value changed (an ffmpeg build that converts on the way would spoil every stage)."""
    rng = np.random.default_rng(0)
    fr = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    path = os.path.join(folder, "lossless_check.mkv")
    enc = chunk_writer(path)
    enc.stdin.write(np.ascontiguousarray(fr.transpose(2, 0, 1)).tobytes())
    enc.stdin.close()
    rc = enc.wait()
    try:
        back = next(_read_chunk(path, 0, 1)) if rc == 0 else None
    finally:
        if os.path.exists(path):
            os.remove(path)
    if back is None or not np.array_equal(back, fr):
        raise RuntimeError("the intermediate chunk format is not lossless with this ffmpeg - stopping")


def read_frames(start, count, src=None, raw=False):
    """Yield (H, W, 3) uint8 YUV444 frames [start, start+count) of the source.

    The source is the main capture, except where stage 0 has merged it with other captures
    (raw=True: always the main capture itself; src=PATH: another file altogether).
    Frames of the main capture listed as lost (pure garbage, see find_lost.py) are replaced by
    the frame before them, so every later stage sees a normal frame there."""
    chunks = merged_chunks() if src is None and not raw else ()
    pos, end = start, start + count
    for a, b, path in chunks:
        if b <= pos or a >= end:
            continue
        if a > pos:
            got = 0
            for fr in _read_file(pos, a - pos, None):
                got += 1
                yield fr
            if got < a - pos:
                return
            pos = a
        e = min(b, end)
        yield from _read_chunk(path, pos - a, e - pos)
        pos = e
    if pos < end:
        yield from _read_file(pos, end - pos, src)


_MATRIX = {"bt709": "709", "bt470bg": "470bg", "smpte170m": "170m"}


def _like_main(src):
    """ffmpeg options that bring the frames of another capture to the main capture's size and
    colour coding (a capture made another way may be wider, or store BT.709 where the main one
    stores BT.601). Nothing for the main capture itself or a capture that already matches."""
    info = C.EXTRA_INFO.get(os.path.normcase(os.path.abspath(src))) if src else None
    if not info:
        return []
    mine, theirs = _MATRIX.get(C.COLOR.get("space")), _MATRIX.get(info.get("space"))
    recode = bool(mine and theirs and {mine, theirs} != {"470bg", "170m"} and mine != theirs)
    if (int(info.get("width", W)), int(info.get("height", H))) == (W, H) and not recode:
        return []
    f = f"zscale=w={W}:h={H}:filter=bicubic"
    if recode:
        f += f":matrixin={theirs}:matrix={mine}:rangein=limited:range=limited"
    return ["-vf", f + ",format=yuv444p"]


def _read_file(start, count, src):
    first = start
    if src is None:
        while first in LOST and first > 0:
            first -= 1
    skip = start - first
    ss = max(first / FPS - 0.01, 0.0)
    cmd = [FF, "-hide_banner", "-loglevel", "error", "-ss", f"{ss:.4f}", "-i", src or SRC,
           "-frames:v", str(count + skip), "-an"] + _like_main(src) + [
           "-sws_flags", "bicubic+accurate_rnd+full_chroma_int", "-f", "rawvideo", "-pix_fmt", "yuv444p", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 3 * 4)
    n = W * H * 3
    prev = None
    try:
        for i in range(count + skip):
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            fr = np.ascontiguousarray(np.frombuffer(buf, np.uint8).reshape(3, H, W).transpose(1, 2, 0))
            if src is None and (first + i) in LOST and prev is not None:
                fr = prev.copy()
            else:
                prev = fr
            if i >= skip:
                yield fr
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def bgr(yuv):
    """YUV 4:4:4 frame -> BGR picture for viewing or saving."""
    return cv2.cvtColor(np.ascontiguousarray(yuv[:, :, [0, 2, 1]]), cv2.COLOR_YCrCb2BGR)


def run_open(mask_u8, kernel):
    return cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)


def candidates(yuv):
    """Spatial damage candidates. Returns (bright, dark, chroma, strong) uint8 masks."""
    y = yuv[:, :, 0]
    k_run = cv2.getStructuringElement(cv2.MORPH_RECT, (P["run_cand"], 1))
    k_runt = cv2.getStructuringElement(cv2.MORPH_RECT, (P["run_thick"], 1))
    tb = cv2.morphologyEx(y, cv2.MORPH_TOPHAT, K_V7)
    td = cv2.morphologyEx(y, cv2.MORPH_BLACKHAT, K_V7)
    cb = run_open((tb > P["th_cand"]).astype(np.uint8), k_run)
    cd = run_open((td > P["th_cand"]).astype(np.uint8), k_run)
    # thick bars (several adjacent damaged lines)
    tb2 = cv2.morphologyEx(y, cv2.MORPH_TOPHAT, K_V15)
    td2 = cv2.morphologyEx(y, cv2.MORPH_BLACKHAT, K_V15)
    cb |= run_open((tb2 > P["th_thick"]).astype(np.uint8), k_runt)
    cd |= run_open((td2 > P["th_thick"]).astype(np.uint8), k_runt)
    u, v = yuv[:, :, 1], yuv[:, :, 2]
    um = cv2.morphologyEx(u, cv2.MORPH_TOPHAT, K_V7).astype(np.int16) + cv2.morphologyEx(u, cv2.MORPH_BLACKHAT, K_V7)
    vm = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, K_V7).astype(np.int16) + cv2.morphologyEx(v, cv2.MORPH_BLACKHAT, K_V7)
    cc = run_open(((um + vm) > P["th_chroma"]).astype(np.uint8), K_H13)
    strong = run_open(((tb > P["th_strong"]) | (td > P["th_strong"])).astype(np.uint8), k_run)
    strong |= run_open(((tb2 > P["th_strong"]) | (td2 > P["th_strong"])).astype(np.uint8), k_runt)
    return cb, cd, cc, strong


def vfill(img, mask_u8):
    """Fill masked pixels from the unmasked lines above/below (normalised convolution)."""
    keep = (mask_u8 == 0).astype(np.float32)
    src = img.astype(np.float32)
    out = src.copy()
    todo = mask_u8 > 0
    for kh in (5, 9, 17, 41):
        if not todo.any():
            break
        if src.ndim == 3:
            num = cv2.blur(src * keep[:, :, None], (3, kh))
        else:
            num = cv2.blur(src * keep, (3, kh))
        den = cv2.blur(keep, (3, kh))
        ok = todo & (den > 0.2)
        if src.ndim == 3:
            out[ok] = num[ok] / den[ok][:, None]
        else:
            out[ok] = num[ok] / den[ok]
        todo = todo & ~ok
    return out


def make_half(y, mask_u8):
    """Half-resolution, de-streaked, lightly blurred luma used for motion estimation."""
    pre = vfill(y, mask_u8) if mask_u8.any() else y.astype(np.float32)
    pre = cv2.GaussianBlur(pre, (0, 0), 1.4)
    return np.clip(cv2.resize(pre, (HW, HH), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)


class F:
    """One decoded frame with its spatial analysis and intermediate results."""
    __slots__ = ("idx", "yuv", "cb", "cd", "cc", "strong", "cand", "half", "flows", "valid",
                 "half1", "raw2", "flows2", "valid2", "r1", "u1", "r2", "u2", "m2", "fin",
                 "ot", "ox", "oy", "og")

    def __init__(self, idx, yuv):
        self.idx = idx
        self.yuv = yuv
        self.cb, self.cd, self.cc, self.strong = candidates(yuv)
        self.cand = cv2.dilate(self.cb | self.cd, K_GROW)
        self.half = make_half(yuv[:, :, 0], self.cand)
        self.flows = {}
        self.valid = {}
        self.raw2 = {}
        self.flows2 = {}
        self.valid2 = {}
        self.half1 = None
        self.r1 = self.u1 = self.r2 = self.u2 = self.m2 = self.fin = None
        # origin of every finished pixel: frame, x, y it was taken from, and its generation
        self.ot = self.ox = self.oy = self.og = None


_dis = None


def raw_flow(cur_half, nbr_half):
    """Half-res dense flow cur->nbr and the mask of badly compensated pixels."""
    global _dis
    if _dis is None:
        _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fl = _dis.calc(cur_half, nbr_half, None)
    return fl, flow_bad(cur_half, nbr_half, fl)


def flow_bad(cur_half, nbr_half, fl):
    mx = _GXh + fl[:, :, 0]
    my = _GYh + fl[:, :, 1]
    wh = cv2.remap(nbr_half, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    d = cur_half.astype(np.float32) - wh
    res = cv2.blur(np.abs(d), (7, 7))                 # noise + mismatch
    sres = np.abs(cv2.blur(d, (9, 9)))                # zero-mean noise cancels, structural mismatch stays
    floor = float(np.median(res))                     # noise floor of this frame pair
    bad = (res > max(P["valid_k"] * floor, P["valid_min"])) | (sres > P["valid_s"])
    bad |= ~((mx >= 0) & (mx <= HW - 1) & (my >= 0) & (my <= HH - 1))
    return bad


def to_full(fl, bad):
    """Half-res flow + bad mask -> full-res remap maps + validity."""
    valid = cv2.resize(bad.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) < 0.25
    flf = cv2.resize(fl, (W, H), interpolation=cv2.INTER_LINEAR) * 2.0
    return (_GX + flf[:, :, 0], _GY + flf[:, :, 1]), valid


def extend_flow(fl, bad, zone_half):
    """Inside heavy zones replace the (meaningless) local motion by motion carried in from the
    reliable surroundings; such pixels become usable where enough reliable support exists."""
    rel = (~bad).astype(np.float32)
    out = fl.copy()
    newbad = bad.copy()
    todo = zone_half & bad
    for k in (31, 71, 141):
        if not todo.any():
            break
        den = cv2.blur(rel, (k, k))
        num = cv2.blur(fl * rel[:, :, None], (k, k))
        ok = todo & (den > P["ext_support"])
        if ok.any():
            out[ok] = num[ok] / den[ok][:, None]
            newbad[ok] = False
            todo &= ~ok
    mx = _GXh + out[:, :, 0]
    my = _GYh + out[:, :, 1]
    newbad |= ~((mx >= 0) & (mx <= HW - 1) & (my >= 0) & (my <= HH - 1))
    return out, newbad


def warp(img, maps, nearest=False):
    return cv2.remap(img, maps[0], maps[1], cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def side_ref(cur, frames, sign, mode, flows, valids):
    """Nearest usable motion-compensated sample on one temporal side.

    mode: 'raw' (original neighbours minus their candidates), 'r1', 'r2', 'fin'.
    """
    val = np.zeros((H, W, 3), np.uint8)
    ok = np.zeros((H, W), bool)
    dist = np.zeros((H, W), np.float32)
    for k in (1, 2, 3):
        nb = frames.get(cur.idx + sign * k)
        if nb is None or (sign * k) not in flows:
            continue
        m = mode
        if m == "fin" and nb.fin is None:
            m = "r2"
        if m == "r2" and nb.r2 is None:
            m = "r1"
        if m == "r1" and nb.r1 is None:
            m = "raw"
        maps = flows[sign * k]
        usable = valids[sign * k] & ~ok
        if m == "raw":
            src, bad = nb.yuv, cv2.dilate(nb.cb | nb.cd | nb.cc, K_GROW)
        elif m == "r1":
            src, bad = nb.r1, nb.u1
        elif m == "r2":
            src, bad = nb.r2, nb.u2
        else:
            src, bad = nb.fin, None
        if bad is not None and bad.any():
            usable &= ~(warp(bad, maps, nearest=True) > 0)
        if usable.any():
            cv2.copyTo(cv2.remap(src, maps[0], maps[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
                       usable.view(np.uint8), val)
            dist[usable] = k
            ok |= usable
        if ok.all():
            break
    return val, ok, dist


def fetch_origin(nb, maps, want, anch):
    """Sample the finished past frame `nb` at `maps` for the pixels `want` without stacking one
    resampling on top of another.

    A finished frame may itself contain pixels carried over from an earlier frame. Resampling
    such a frame again and again (once per frame, for as long as the damage lasts) makes every
    interpolation error grow: cubic interpolation amplifies fine detail a few per cent per step,
    which after a hundred steps turns film grain into a black-and-white ripple. So every finished
    pixel remembers where its content really comes from (frame, x, y) and that origin is
    resampled exactly once, however long the chain of frames in between is.

    Returns (values, got mask, origin frame, origin x, origin y, generation)."""
    # origin of the pixel nearest to the sampling position, plus the sub-pixel remainder
    qx = np.clip(np.rint(maps[0]), 0, W - 1)
    qy = np.clip(np.rint(maps[1]), 0, H - 1)
    t0 = cv2.remap(nb.ot, qx, qy, cv2.INTER_NEAREST)
    x0 = cv2.remap(nb.ox, qx, qy, cv2.INTER_NEAREST) + (maps[0] - qx)
    y0 = cv2.remap(nb.oy, qx, qy, cv2.INTER_NEAREST) + (maps[1] - qy)
    g0 = cv2.remap(nb.og, qx, qy, cv2.INTER_NEAREST)
    # the origin is no longer kept in memory: re-base on the neighbour itself (one generation more)
    gone = want & (t0 < anch.oldest)
    if gone.any():
        t0 = np.where(gone, np.float32(nb.idx), t0)
        x0 = np.where(gone, maps[0], x0)
        y0 = np.where(gone, maps[1], y0)
        g0 = np.where(gone, g0 + 1, g0)
    got = want & (g0 <= P["gen_max"]) & (x0 >= 0) & (x0 <= W - 1) & (y0 >= 0) & (y0 <= H - 1)
    val = np.zeros((H, W, 3), np.uint8)
    own = got & (t0 == nb.idx)                       # the neighbour's own pixels: one plain resampling
    if own.any():
        cv2.copyTo(cv2.remap(nb.fin, maps[0], maps[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
                   own.view(np.uint8), val)
    far = got & ~own                                 # carried pixels: fetched from their origins
    if far.any():
        ys, xs = np.nonzero(far)
        val[ys, xs] = anch.sample(t0[ys, xs], x0[ys, xs], y0[ys, xs])
    return val, got, t0, x0, y0, g0


class Anchors:
    """The last finished frames, kept as origins of content that is carried forward."""

    def __init__(self, keep):
        self.n = keep + 1
        self.buf = np.zeros((self.n, H, W, 3), np.uint8)
        self.first = None
        self.oldest = 0                              # smallest frame number still stored

    def put(self, t, img):
        if self.first is None:
            self.first = t
        self.buf[t % self.n] = img
        self.oldest = max(self.first, t - self.n + 1)

    def sample(self, t, x, y):
        """Cubic interpolation (same kernel as cv2.INTER_CUBIC) of frame t[i] at (x[i], y[i])."""
        s = t.astype(np.int64) % self.n
        xf, yf = np.floor(x), np.floor(y)
        wx, wy = _cubic_w(x - xf), _cubic_w(y - yf)
        xi, yi = xf.astype(np.int64), yf.astype(np.int64)
        acc = np.zeros((len(s), 3), np.float32)
        for j in range(4):
            yy = np.clip(yi + (j - 1), 0, H - 1)
            for i in range(4):
                xx = np.clip(xi + (i - 1), 0, W - 1)
                acc += self.buf[s, yy, xx] * (wy[j] * wx[i])[:, None]
        return np.clip(acc + 0.5, 0, 255).astype(np.uint8)


def _cubic_w(f, a=-0.75):
    """The four cubic-convolution weights for the fractional position f (array)."""
    f = f.astype(np.float32)
    g = 1.0 - f
    w0 = ((a * (f + 1) - 5 * a) * (f + 1) + 8 * a) * (f + 1) - 4 * a
    w1 = ((a + 2) * f - (a + 3)) * f * f + 1
    w2 = ((a + 2) * g - (a + 3)) * g * g + 1
    return w0, w1, w2, 1.0 - w0 - w1 - w2


def fin_ref(cur, frames, flows, valids, anch):
    """Past-side reference of the final pass: the nearest usable finished frame, read through
    the origins of its pixels (see fetch_origin). Returns (values, ok, distance, origins)."""
    val = np.zeros((H, W, 3), np.uint8)
    ok = np.zeros((H, W), bool)
    dist = np.zeros((H, W), np.float32)
    pt = np.full((H, W), -1, np.float32)
    px = np.zeros((H, W), np.float32)
    py = np.zeros((H, W), np.float32)
    pg = np.zeros((H, W), np.uint8)
    for k in (1, 2, 3):
        nb = frames.get(cur.idx - k)
        if nb is None or -k not in flows:
            continue
        maps = flows[-k]
        usable = valids[-k] & ~ok
        if not usable.any():
            continue
        if nb.fin is None or nb.ot is None:
            # start of a range: nothing finished yet, take the best non-recursive version
            if nb.r2 is not None:
                src, bad = nb.r2, nb.u2
            elif nb.r1 is not None:
                src, bad = nb.r1, nb.u1
            else:
                src, bad = nb.yuv, cv2.dilate(nb.cb | nb.cd | nb.cc, K_GROW)
            if bad is not None and bad.any():
                usable = usable & ~(warp(bad, maps, nearest=True) > 0)
            if usable.any():
                cv2.copyTo(cv2.remap(src, maps[0], maps[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
                           usable.view(np.uint8), val)
        else:
            v, usable, t0, x0, y0, g0 = fetch_origin(nb, maps, usable, anch)
            if usable.any():
                cv2.copyTo(v, usable.view(np.uint8), val)
                np.copyto(pt, t0, where=usable)
                np.copyto(px, x0, where=usable)
                np.copyto(py, y0, where=usable)
                np.copyto(pg, g0, where=usable)
        if usable.any():
            dist[usable] = k
            ok |= usable
        if ok.all():
            break
    return val, ok, dist, (pt, px, py, pg)


def detect_and_fill(cur, frames, past_mode, fut_mode, flows, valids, zone_hint=None, final=False, anch=None):
    """Returns (repaired yuv, replaced-pixel mask, unresolved mask, stats, core damage mask).

    With `anch` (the finished frames kept as origins) the past side is read through pixel origins
    and the origins of the finished frame are stored on `cur`."""
    ptr = None
    if anch is not None:
        pv, pok, pd, ptr = fin_ref(cur, frames, flows, valids, anch)
    else:
        pv, pok, pd = side_ref(cur, frames, -1, past_mode, flows, valids)
    fv, fok, fd = side_ref(cur, frames, 1, fut_mode, flows, valids)
    y = cur.yuv[:, :, 0].astype(np.int16)
    py, fy = pv[:, :, 0].astype(np.int16), fv[:, :, 0].astype(np.int16)
    dp = y - py
    df = y - fy
    both = pok & fok
    one = pok ^ fok
    any_ok = pok | fok
    d1 = np.where(pok, dp, df)
    cb, cd = cur.cb > 0, cur.cd > 0
    T, T1 = P["th_dev"], P["th_dev1"]
    bright = cb & ((both & (dp > T) & (df > T)) | (one & (d1 > T1)))
    dark = cd & ((both & (dp < -T) & (df < -T)) | (one & (d1 < -T1)))
    # shape-free impulses: both references agree with each other, the current frame does not
    refs_close = np.abs(py - fy)
    agree = both & (refs_close < P["th_agree"])
    Ti = P["th_imp"]
    imp = (agree & (((dp > Ti) & (df > Ti)) | ((dp < -Ti) & (df < -Ti)))).astype(np.uint8)
    imp = run_open(imp, K_H5)
    imp = imp & (1 - run_open(imp, K_V11))          # keep only vertically thin parts
    dmg = (bright | dark).astype(np.uint8) | imp

    w_p = np.where(both, fd / np.maximum(pd + fd, 1.0), pok.astype(np.float32))
    ref = pv.astype(np.float32) * w_p[:, :, None] + fv.astype(np.float32) * (1.0 - w_p)[:, :, None]
    dev_y = np.abs(cur.yuv[:, :, 0].astype(np.float32) - ref[:, :, 0])
    cdev = (np.abs(cur.yuv[:, :, 1].astype(np.float32) - ref[:, :, 1]) +
            np.abs(cur.yuv[:, :, 2].astype(np.float32) - ref[:, :, 2]))

    # grow: comet tails and the smear onto neighbouring lines, only where it still looks wrong
    grown = cv2.dilate(dmg, K_GROW) > 0
    luma_mask = (dmg > 0)
    # heavy zones: dense confirmed damage -> rebuild everything that disagrees with the references
    zone = cv2.blur(dmg.astype(np.float32), (49, 25)) > P["zone_density"]
    if zone.any():
        zone = cv2.dilate(zone.astype(np.uint8), K_ZONE) > 0
    if zone_hint is not None:
        zone |= zone_hint
    # streaks in the *difference* to the references: scene texture cancels out there, so thin and
    # thick horizontal structures that exist only in the current frame stand out clearly
    D = np.where(any_ok, cur.yuv[:, :, 0].astype(np.float32) - ref[:, :, 0], 0.0).astype(np.float32)
    # thresholds follow the noise level of this frame (robust sigma of the difference image)
    sub = D[::3, ::3][any_ok[::3, ::3]]
    sigma = 1.4826 * float(np.median(np.abs(sub))) if sub.size > 500 else 10.0
    t_out = max(P["th_dstreak"], P["k_dstreak"] * sigma)
    t_zone = max(P["th_dstreak_zone"], P["k_dstreak_zone"] * sigma)
    soft = max(P["th_soft"], P["k_soft"] * sigma)
    Td = np.where(zone, t_zone, t_out).astype(np.float32)
    sb = run_open((cv2.morphologyEx(D, cv2.MORPH_TOPHAT, K_V15) > Td).astype(np.uint8), K_H7)
    sd = run_open((cv2.morphologyEx(D, cv2.MORPH_BLACKHAT, K_V15) > Td).astype(np.uint8), K_H7)
    # the current pixel must be off against *each* available side, in the same direction
    half_t = Td * 0.5
    sb = (sb > 0) & ((both & (dp > half_t) & (df > half_t)) | (one & (d1 > Td)))
    sd = (sd > 0) & ((both & (dp < -half_t) & (df < -half_t)) | (one & (d1 < -Td)))
    dstreak = (sb | sd).astype(np.uint8)
    if dstreak.any():
        luma_mask |= (dstreak > 0) | ((cv2.dilate(dstreak, K_GROW) > 0) & (dev_y > soft))
    luma_mask |= grown & (dev_y > soft)
    # small spots (very short dropouts) that the streak tests are too coarse for
    t_dot = np.where(zone, max(P["th_dot_zone"], P["k_dot_zone"] * sigma),
                     max(P["th_dot"], P["k_dot"] * sigma)).astype(np.float32)
    h_dot = t_dot * 0.5
    db = (cv2.morphologyEx(D, cv2.MORPH_TOPHAT, K_55) > t_dot) & \
         ((both & (dp > h_dot) & (df > h_dot)) | (one & (d1 > t_dot)))
    dd = (cv2.morphologyEx(D, cv2.MORPH_BLACKHAT, K_55) > t_dot) & \
         ((both & (dp < -h_dot) & (df < -h_dot)) | (one & (d1 < -t_dot)))
    dots = (db | dd).astype(np.uint8)
    if dots.any():
        luma_mask |= cv2.dilate(dots, K_33) > 0
    lm = luma_mask & any_ok
    cstreak = (cur.cc > 0) & any_ok & (cdev > P["th_cdev"])
    cm = (cv2.dilate(lm.astype(np.uint8) | cstreak.astype(np.uint8), K_CGROW) > 0) & (cdev > 6) & any_ok

    out = cur.yuv.copy()
    a_l = cv2.GaussianBlur(lm.astype(np.float32), (3, 3), 0)
    a_l = np.where(lm, 1.0, a_l) * any_ok
    out[:, :, 0] = np.clip(out[:, :, 0] * (1 - a_l) + ref[:, :, 0] * a_l + 0.5, 0, 255).astype(np.uint8)
    a_c = cv2.GaussianBlur(cm.astype(np.float32), (5, 3), 0)
    a_c = np.where(cm | lm, 1.0, a_c) * any_ok
    for c in (1, 2):
        out[:, :, c] = np.clip(out[:, :, c] * (1 - a_c) + ref[:, :, c] * a_c + 0.5, 0, 255).astype(np.uint8)

    # unresolved: candidate damage with no temporal source to test it against
    if final:
        unres = (cv2.dilate(cur.strong, K_GROW) > 0) & ~any_ok
    else:
        unres = (cur.cand > 0) & ~any_ok
    stats = dict(dmg=float(lm.mean()), chroma=float(cm.mean()), unres=float(unres.mean()),
                 noref=float((~any_ok).mean()), cand=float((cur.cand > 0).mean()),
                 zone=float(zone.mean()), sigma=sigma / 100.0, dots=float(dots.mean()))
    if ptr is not None:
        # pixels rebuilt from the past alone keep the origin of what they were rebuilt from;
        # everything else (untouched, or mixed with a future frame) is an origin of its own
        o_t, o_x, o_y, o_g = ptr
        inherit = (lm | cm) & pok & ~fok & (o_t >= 0)
        cur.ot = np.where(inherit, o_t, np.float32(cur.idx)).astype(np.float32)
        cur.ox = np.where(inherit, o_x, _GX)
        cur.oy = np.where(inherit, o_y, _GY)
        cur.og = np.where(inherit, o_g, 0).astype(np.uint8)
        stats["carried"] = float(inherit.mean())
        stats["age"] = float((cur.idx - o_t[inherit]).mean()) if inherit.any() else 0.0
    return out, lm.astype(np.uint8), unres.astype(np.uint8), stats, (dmg | dstreak)


def repair_range(a, b, lo, hi, want_debug=False):
    """Yield repaired frames a..b-1. Only frames lo..hi-1 (same scene) may serve as references."""
    warm = 40                                        # frames of recursion warm-up before `a`
    start = max(lo, a - warm)
    lo = max(lo, start - 3 * R)
    hi = min(hi, b + 3 * R)
    frames = {}
    anch = Anchors(P["anchor_keep"])                 # finished frames kept as origins of carried content
    reader = read_frames(lo, hi - lo)
    read_next = lo
    p1_next = lo
    p2_next = lo

    def load_until(n):
        nonlocal read_next
        while read_next <= n and read_next < hi:
            try:
                yuv = next(reader)
            except StopIteration:
                read_next = hi
                break
            frames[read_next] = F(read_next, yuv)
            read_next += 1

    def need_p1(n):
        nonlocal p1_next
        while p1_next <= n and p1_next < hi:
            load_until(p1_next + R)
            cur = frames.get(p1_next)
            if cur is None:
                break
            for o in OFFS:
                nb = frames.get(cur.idx + o)
                if nb is not None and o not in cur.flows:
                    cur.flows[o], cur.valid[o] = to_full(*raw_flow(cur.half, nb.half))
            cur.r1, _, cur.u1, _, _ = detect_and_fill(cur, frames, "raw", "raw", cur.flows, cur.valid)
            cur.half1 = make_half(cur.r1[:, :, 0], cur.u1)
            cur.flows.clear()
            cur.valid.clear()
            p1_next += 1

    def need_p2(n):
        nonlocal p2_next
        while p2_next <= n and p2_next < hi:
            need_p1(p2_next + R)
            cur = frames.get(p2_next)
            if cur is None:
                break
            # refined motion: estimated between pass-1 repaired frames
            for o in OFFS:
                nb = frames.get(cur.idx + o)
                if nb is not None and nb.half1 is not None and o not in cur.raw2:
                    cur.raw2[o] = raw_flow(cur.half1, nb.half1)
            flows, valids = {}, {}
            for o, (fl, bad) in cur.raw2.items():
                flows[o], valids[o] = to_full(fl, bad)
            cur.r2, _, cur.u2, _, cur.m2 = detect_and_fill(cur, frames, "r1", "r1", flows, valids)
            cur.half = None
            p2_next += 1

    for t in range(start, b):
        need_p2(t + R)
        cur = frames[t]
        # heavy zone estimate for this frame: dense confirmed (pass 2) or unmistakable damage
        seed = cur.m2 | cur.strong
        zone = cv2.blur(seed.astype(np.float32), (49, 25)) > P["zone_density"]
        flows, valids = {}, {}
        zone_hint = None
        if zone.mean() > 0.002:
            zone = cv2.dilate(zone.astype(np.uint8), K_ZONE) > 0
            zone_hint = zone
            zh = cv2.resize(zone.astype(np.uint8), (HW, HH), interpolation=cv2.INTER_NEAREST) > 0
            for o, (fl, bad) in cur.raw2.items():
                flows[o], valids[o] = to_full(*extend_flow(fl, bad, zh))
        else:
            for o, (fl, bad) in cur.raw2.items():
                flows[o], valids[o] = to_full(fl, bad)
        out, mask, unres, stats, _ = detect_and_fill(cur, frames, "fin", "r2", flows, valids,
                                                     zone_hint=zone_hint, final=True, anch=anch)
        stats["relaxed"] = 0.0
        stats["spatial"] = 0.0
        if unres.any():
            # last resorts, in this order:
            #  1. pixels of the nearest other frame even though the strict motion test rejected it,
            #     accepted only if they are plausible next to the lines above/below,
            #  2. interpolation from the lines above/below.
            spatial = vfill(out, unres)
            todo = unres > 0
            n_unres = float(todo.mean())
            for o in (-1, 1, -2, 2, -3, 3):
                if not todo.any():
                    break
                nb = frames.get(t + o)
                if nb is None or o not in flows:
                    continue
                mx, my = flows[o]
                ok = todo & (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
                org = None
                if o < 0 and nb.fin is not None and nb.ot is not None:
                    # finished past frame: read through pixel origins, never resample a resample
                    wv, ok, *org = fetch_origin(nb, flows[o], ok, anch)
                    bad = None
                else:
                    src, bad = nb.r2, nb.u2
                    if src is None:
                        continue
                    wv = cv2.remap(src, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                ok = ok & (np.abs(wv[:, :, 0].astype(np.float32) - spatial[:, :, 0]) < P["th_relax"])
                if bad is not None and bad.any():
                    ok &= ~(warp(bad, flows[o], nearest=True) > 0)
                if ok.any():
                    cv2.copyTo(wv, ok.view(np.uint8), out)
                    if org is not None:
                        cur.ot[ok] = org[0][ok]
                        cur.ox[ok] = org[1][ok]
                        cur.oy[ok] = org[2][ok]
                        cur.og[ok] = org[3][ok]
                    todo &= ~ok
            if todo.any():
                sp8 = np.clip(spatial + 0.5, 0, 255).astype(np.uint8)
                cv2.copyTo(sp8, todo.view(np.uint8), out)
            stats["spatial"] = float(todo.mean())
            stats["relaxed"] = n_unres - stats["spatial"]
        cur.fin = out
        anch.put(t, out)
        cur.raw2.clear()
        del flows, valids
        if t >= a:
            if want_debug:
                yield t, out, mask, unres, stats, cur.yuv
            else:
                yield t, out, stats
        for k in [k for k in frames if k < t - R]:
            del frames[k]
    reader.close()
