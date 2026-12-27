"""Stage 2: motion-compensated temporal denoise of the repaired frames.

Every pixel is averaged with its motion-compensated counterparts in the neighbouring frames,
but only where the neighbourhood really matches (difference within the noise floor). Where no
neighbour matches (fast motion, occlusion) a gentle edge-preserving spatial filter takes over.
"""
import os, re, glob, subprocess
import numpy as np
import cv2
import vhsconfig as C
import vhsfix as V

W, H, HW, HH = V.W, V.H, V.HW, V.HH

D = dict(
    radius=3,
    t1=1.25,          # full weight while the local difference is below t1 * noise floor
    t2=2.4,           # zero weight above t2 * noise floor
    tw=(1.0, 0.85, 0.7),   # weight by temporal distance 1, 2, 3
    floor_min=2.0,
    floor_max=11.0,
    keep=0.0,         # share of the un-denoised frame blended back
    spatial=0.75,     # max strength of the spatial fallback where temporal support is missing
    spot_min=16.0,    # leftover spot: min deviation from the temporal neighbours (luma levels)
    spot_k=2.6,       # ... and in noise sigmas
)

cv2.setNumThreads(1)


class Repaired:
    """Random access (by absolute frame number) to the stage-1 chunk files."""

    def __init__(self, directory):
        self.chunks = []
        for p in glob.glob(os.path.join(directory, "chunk_*.mkv")):
            m = re.search(r"chunk_(\d+)_(\d+)\.mkv$", p)
            if m and ".part" not in p:
                self.chunks.append((int(m.group(1)), int(m.group(2)), p))
        self.chunks.sort()

    def read(self, x, y):
        """Yield (idx, yuv444 uint8) for frames [x, y) that exist."""
        n = W * H * 3
        for a, b, path in self.chunks:
            s, e = max(a, x), min(b, y)
            if s >= e:
                continue
            ss = max((s - a) / V.FPS - 0.01, 0.0)
            cmd = [V.FF, "-hide_banner", "-loglevel", "error", "-ss", f"{ss:.4f}", "-i", path,
                   "-frames:v", str(e - s), "-f", "rawvideo", "-pix_fmt", "yuv444p", "-"]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=n * 4)
            try:
                for i in range(s, e):
                    buf = p.stdout.read(n)
                    if len(buf) < n:
                        raise RuntimeError(f"short read in {path} at frame {i}")
                    yield i, np.ascontiguousarray(np.frombuffer(buf, np.uint8).reshape(3, H, W).transpose(1, 2, 0))
            finally:
                p.stdout.close()
                p.kill()
                p.wait()


def film_chunks(directory, keep, check=True):
    """The chunk files of a stage folder in film order. With check=True the chunks must cover the
    kept ranges exactly, without a gap; otherwise the reason is returned as the second value."""
    chunks = Repaired(directory).chunks
    if not chunks:
        return [], "no chunks in " + directory
    if check:
        pos = keep[0][0]
        ei = 0
        for ca, cb, _ in chunks:
            if ca != pos:
                if ei + 1 < len(keep) and pos == keep[ei][1] and ca == keep[ei + 1][0]:
                    ei += 1
                else:
                    return [], f"gap in chunks: expected frame {pos}, got chunk starting at {ca}"
            pos = cb
        if pos != keep[-1][1]:
            return [], f"chunks end at {pos}, expected {keep[-1][1]}"
    return chunks, None


def concat_list(directory, chunks):
    """Write the ffmpeg concat list for the chunks and return its path."""
    lst = os.path.join(directory, "concat.txt")
    with open(lst, "w", encoding="utf-8") as f:
        f.write("ffconcat version 1.0\n")
        for ca, cb, p in chunks:
            f.write(f"file '{os.path.basename(p)}'\nduration {(cb - ca) / V.FPS:.6f}\n")
    return lst


_PAN = {"left": "pan=stereo|c0=c0|c1=c0", "right": "pan=stereo|c0=c1|c1=c1",
        "mix": "pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1"}


def channel_levels(path):
    """Mean level (dB) of every channel of the first sound stream of a file; [] without sound.
    A mono camcorder tape played into a stereo capture card often arrives in ONE channel only."""
    import re, subprocess
    out = subprocess.run([V.FF, "-hide_banner", "-nostats", "-i", path, "-vn", "-af", "astats=measure_overall=none:measure_perchannel=RMS_level",
                          "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    return [float(v) if v not in ("-inf", "nan") else -200.0 for v in re.findall(r"RMS level dB:\s*(-?inf|nan|-?[\d.]+)", out)]


def lone_channel(levels, gap=30.0):
    """"left" / "right" when a stereo track carries sound in one channel only, else ""."""
    if len(levels) != 2 or abs(levels[0] - levels[1]) < gap:
        return ""
    return "left" if levels[0] > levels[1] else "right"


def audio_graph(keep, src_index=1):
    """filter_complex text that cuts the sound of input `src_index` to the kept frame ranges
    (short fades at the cuts) and joins the pieces; the result is labelled [a].

    A tape deck that runs a little off its nominal speed makes the sound last slightly longer or
    shorter than the frames at the nominal frame rate: the sound is first resampled by
    project.json's audio_stretch (which also restores the recorded pitch) and moved by
    audio_offset, so that the frame times below hold for it. audio_channel puts a one-channel
    recording on both speakers."""
    if C.AUDIO_CHANNEL and C.AUDIO_CHANNEL not in _PAN:
        raise SystemExit(f"project.json: audio_channel must be one of {sorted(_PAN)} or empty")
    # The time stamps a capture program puts on the sound come from the computer's clock and wander
    # against the samples themselves (measured: 60 ms over 45 minutes, plus a jump at the start).
    # Picture and sound are both counted by the capture device, so the samples are the truth: the
    # sound is put on its own sample count first, and leaves with time stamps that say the same.
    ch = ["asetpts=STARTPTS+N/SR/TB"]
    if C.AUDIO_CHANNEL:
        ch.append(_PAN[C.AUDIO_CHANNEL])
    if abs(C.AUDIO_STRETCH - 1.0) > 1e-7:
        if not C.AUDIO_RATE:
            raise SystemExit("project.json has audio_stretch but no audio_rate")
        ch += [f"asetrate={C.AUDIO_RATE / C.AUDIO_STRETCH:.4f}", "aresample=48000"]
    if C.AUDIO_OFFSET > 1e-4:
        ch.append(f"adelay={C.AUDIO_OFFSET * 1000:.1f}:all=1")
    elif C.AUDIO_OFFSET < -1e-4:
        ch += [f"atrim=start={-C.AUDIO_OFFSET:.4f}", "asetpts=PTS-STARTPTS"]
    n = len(keep)
    pre = f"[{src_index}:a]" + ",".join(ch) + (f",asplit={n}" if n > 1 else "") + "".join(f"[s{i}]" for i in range(n)) + ";"
    parts = []
    for i, (s, e) in enumerate(keep):
        d = (e - s) / V.FPS
        parts.append(f"[s{i}]atrim={s / V.FPS:.3f}:{e / V.FPS:.3f},asetpts=PTS-STARTPTS,"
                     f"afade=t=in:st=0:d=0.02,afade=t=out:st={d - 0.02:.3f}:d=0.02[a{i}]")
    return pre + ";".join(parts) + ";" + "".join(f"[a{i}]" for i in range(n)) + f"concat=n={n}:v=0:a=1,asetpts=N/SR/TB[a]"


class G:
    __slots__ = ("idx", "yuv", "half", "ys")

    def __init__(self, idx, yuv):
        self.idx = idx
        self.yuv = yuv
        y = yuv[:, :, 0]
        self.ys = cv2.GaussianBlur(y, (0, 0), 1.0)
        self.half = cv2.resize(cv2.GaussianBlur(y, (0, 0), 1.4), (HW, HH), interpolation=cv2.INTER_AREA)


_dis = None


def denoise_frame(cur, nbrs):
    """nbrs: list of (temporal distance, G). Returns denoised yuv uint8 and the mean temporal support."""
    global _dis
    if _dis is None:
        _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    warped = []
    floors = []
    for dist, nb in nbrs:
        fl = _dis.calc(cur.half, nb.half, None)
        flf = cv2.resize(fl, (W, H), interpolation=cv2.INTER_LINEAR) * 2.0
        mx, my = V._GX + flf[:, :, 0], V._GY + flf[:, :, 1]
        wv = cv2.remap(nb.yuv, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        ws = cv2.remap(nb.ys, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        d = cv2.blur(cv2.absdiff(cur.ys, ws).astype(np.float32), (5, 5))
        # chroma must match too (prevents colour ghosts)
        dc = cv2.blur((cv2.absdiff(cur.yuv[:, :, 1], wv[:, :, 1]).astype(np.float32) +
                       cv2.absdiff(cur.yuv[:, :, 2], wv[:, :, 2])), (7, 7))
        inside = (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)
        warped.append((dist, wv, d, dc, inside))
        floors.append(float(np.median(d)))
    curf = cur.yuv.astype(np.float32)
    acc = np.zeros((H, W, 3), np.float32)          # neighbours only
    nw = np.zeros((H, W), np.float32)
    if warped:
        floor = min(max(min(floors), D["floor_min"]), D["floor_max"])
        cfloor = max(float(np.median(warped[0][3])), 2.0)
        lo_t, hi_t = D["t1"] * floor, D["t2"] * floor
        for dist, wv, d, dc, inside in warped:
            w = np.clip((hi_t - d) / (hi_t - lo_t), 0.0, 1.0)
            w *= np.clip((3.0 * cfloor - dc) / (1.5 * cfloor), 0.0, 1.0)
            w *= D["tw"][dist - 1]
            w[~inside] = 0.0
            acc += wv.astype(np.float32) * w[:, :, None]
            nw += w
    # small leftover spots/dashes: the current pixel stands out against BOTH its well-matched
    # temporal neighbours and its spatial surroundings -> drop it from the average
    wc = np.ones((H, W), np.float32)
    if warped:
        nb_y = acc[:, :, 0] / np.maximum(nw, 1e-3)
        dev = curf[:, :, 0] - nb_y
        okn = nw > 1.6
        sub = np.abs(dev[::3, ::3][okn[::3, ::3]])
        sig = 1.4826 * float(np.median(sub)) if sub.size > 500 else 8.0
        sdev = curf[:, :, 0] - cv2.medianBlur(cur.yuv[:, :, 0], 5).astype(np.float32)
        thr = max(D["spot_min"], D["spot_k"] * sig)
        spot = okn & (np.abs(dev) > thr) & (np.abs(sdev) > 0.6 * thr) & ((dev > 0) == (sdev > 0))
        if spot.any():
            spot = cv2.dilate(spot.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))) > 0
            wc[spot & okn] = 0.0
    wsum = wc + nw
    out = (curf * wc[:, :, None] + acc) / wsum[:, :, None]
    support = nw
    # spatial fallback where temporal support is thin
    if D["spatial"] > 0:
        lack = np.clip(1.0 - support / 2.0, 0.0, 1.0) * D["spatial"]
        if lack.max() > 0.02:
            o8 = np.clip(out + 0.5, 0, 255).astype(np.uint8)
            sp = cv2.bilateralFilter(o8, 5, 22, 3).astype(np.float32)
            out = out * (1 - lack[:, :, None]) + sp * lack[:, :, None]
    if D["keep"] > 0:
        out = out * (1 - D["keep"]) + cur.yuv.astype(np.float32) * D["keep"]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), float(support.mean())


def denoise_range(src, a, b, lo, hi):
    """Yield (idx, denoised yuv, support) for frames a..b-1 using references within [lo, hi)."""
    r = D["radius"]
    x, y = max(lo, a - r), min(hi, b + r)
    frames = {}
    it = src.read(x, y)
    nxt = x
    for t in range(a, b):
        while nxt <= min(t + r, y - 1):
            item = next(it, None)
            if item is None:            # no more frames available (end of data)
                nxt = y
                break
            i, yuv = item
            frames[i] = G(i, yuv)
            nxt = i + 1
        cur = frames[t]
        nbrs = []
        for k in range(1, r + 1):
            for s in (-1, 1):
                nb = frames.get(t + s * k)
                if nb is not None:
                    nbrs.append((k, nb))
        out, sup = denoise_frame(cur, nbrs)
        yield t, out, sup
        for k in [k for k in frames if k < t - r]:
            del frames[k]
    it.close()
