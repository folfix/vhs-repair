"""Fit the sound of the main capture to its picture, using another capture as the witness.

  audio_align.py [--ref 0] [--points 40] [--write]

A capture taken frame by frame from the device (capture_dshow.py) has every frame of the tape, but
its sound was sampled by the clock of the sound device while the frames follow the tape deck: at
the nominal frame rate the two drift apart (a tenth of a percent is typical - seconds over a tape).
A capture made with a recording program keeps sound and picture together (it drops or repeats
frames to do so). This script takes such a capture as reference (project.json: extra_sources,
aligned by sync_sources.py) and works out

    frame time = audio_stretch * sound time + audio_offset        (of the main capture)

in two steps, each using what can be measured sharply:

  1. sound against sound: where the main capture's sound lies in the reference's sound, at many
     places along the tape (cross-correlation, good to a millisecond);
  2. picture against picture only at scene cuts, where the frame is certain - in a calm scene
     neighbouring frames look alike and "the same frame" cannot be told to better than a few
     frames, which is hundreds of milliseconds of sound.

--write puts the two numbers into project.json; the final stages then resample and move the sound.
"""
import os, sys, json, hashlib, argparse, subprocess
import numpy as np
import vhsconfig as C
import vhsfix as V
import vhssync as SY

SR = 8000


_tracks = {}


def track(path, cache):
    """The whole sound of a capture as mono samples at SR, position = time by the file's stamps.

    Cut out of this, never by seeking in the file: a seek lands on a packet boundary, and with
    half-second packets of uncompressed sound that is up to half a second beside the mark."""
    if path not in _tracks:
        st = os.stat(path)
        key = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|sound{SR}".encode()).hexdigest()[:12]
        fn = os.path.join(cache, f"sound_{key}.npy")
        if not os.path.exists(fn):
            p = subprocess.run([V.FF, "-hide_banner", "-loglevel", "error", "-i", path, "-vn", "-af", "aresample=async=1:first_pts=0",
                                "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], stdout=subprocess.PIPE)
            os.makedirs(cache, exist_ok=True)
            np.save(fn, np.frombuffer(p.stdout, np.int16))
        _tracks[path] = np.load(fn, mmap_mode="r")
    return _tracks[path]


def sound(path, t0, dur, cache=None):
    x = track(path, cache or C.path("analysis"))
    a = max(int(round(t0 * SR)), 0)
    x = np.asarray(x[a:a + int(round(dur * SR))], np.float32)
    return x - (x.mean() if x.size else 0.0)


def lag_of(ref, sig):
    """Where in `sig` the shorter `ref` fits best: (sample offset, normalised correlation, clearness)."""
    n = 1 << int(np.ceil(np.log2(len(sig) + len(ref))))
    c = np.fft.irfft(np.fft.rfft(sig, n) * np.conj(np.fft.rfft(ref, n)), n)[:len(sig) - len(ref) + 1]
    e = np.cumsum(np.r_[0.0, sig.astype(np.float64) ** 2])
    norm = np.sqrt(np.maximum(e[len(ref):] - e[:-len(ref)], 1e-9)) * (np.linalg.norm(ref) + 1e-9)
    r = c / norm
    k = int(np.argmax(r))
    far = np.abs(np.arange(len(r)) - k) > SR // 20
    second = float(r[far].max()) if far.any() else 0.0
    return k, float(r[k]), float(r[k] - second)


def cuts(path, cache):
    """Frames at which the picture jumps (scene cuts and the like): the step to the frame before is
    several times the usual one and the largest around."""
    d = SY.steps(path, cache).astype(np.float64)
    usual = SY._window_median(d, 51)
    out = []
    for n in np.nonzero((d > 2.5 * usual) & (d > 1.5 * np.median(d)))[0]:
        if n > 5 and n + 6 < len(d) and d[n] == d[n - 5:n + 6].max():
            out.append(int(n))
    return np.array(out, int), d


def robust_line(x, y, floor):
    keep = np.ones(len(x), bool)
    for _ in range(5):
        s, o = np.polyfit(x[keep], y[keep], 1)
        res = y - (s * x + o)
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-6
        keep = np.abs(res) < max(3 * mad, floor)
    return float(s), float(o), res, keep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=int, default=0, help="which extra capture is the reference (0 = first)")
    ap.add_argument("--sync", default=C.path("analysis", "sync.json"))
    ap.add_argument("--points", type=int, default=40)
    ap.add_argument("--window", type=float, default=10.0, help="seconds of sound compared at each place")
    ap.add_argument("--search", type=float, default=4.0, help="seconds searched either way")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    main_path, extras = SY.load(a.sync)
    ref_path, mp = extras[a.ref]
    fps = float(V.FPS)
    cache = C.path("analysis")
    span = np.arange(C.KEEP[0][0], C.KEEP[-1][1])
    span = span[mp[span] >= 0]
    if span.size < 100:
        sys.exit("the reference capture covers too little of the film")

    # 1. sound against sound: reference sound time = alpha * main sound time + beta
    rows = []
    for t in span[np.linspace(0, span.size - 1, a.points + 2).astype(int)[1:-1]]:
        t = int(t)
        u = (t / fps - C.AUDIO_OFFSET) / C.AUDIO_STRETCH       # roughly where the main capture's sound for frame t is
        r0 = int(mp[t]) / fps                                   # roughly where the reference has that moment
        ref = sound(main_path, u, a.window)
        sig = sound(ref_path, r0 - a.search, a.window + 2 * a.search)
        if len(ref) < SR * a.window * 0.9 or len(sig) < len(ref) + SR:
            continue
        k, r, clear = lag_of(ref, sig)
        rows.append((u, max(int(round((r0 - a.search) * SR)), 0) / SR + k / SR, r, clear))
    d = np.array(rows)
    good = (d[:, 2] > 0.15) & (d[:, 3] > 0.05)
    if good.sum() < 6:
        sys.exit(f"only {int(good.sum())} places gave a clear answer - is there sound in both captures?")
    alpha, beta, res, keep = robust_line(d[good, 0], d[good, 1], 0.004)
    print(f"sound against sound: {int(keep.sum())} of {len(d)} places; reference time = {alpha:.6f} * main time {beta:+.3f} s; "
          f"residual {np.sqrt((res[keep] ** 2).mean()) * 1000:.1f} ms")

    # 2. picture against picture at the cuts
    cm, _ = cuts(main_path, cache)
    cr, _ = cuts(ref_path, cache)
    pairs = []
    for n in cm:
        if not (C.KEEP[0][0] <= n < C.KEEP[-1][1]):
            continue
        near = np.nonzero(mp[max(0, n - 60):n + 60] >= 0)[0]
        if not near.size:
            continue
        q = max(0, n - 60) + int(near[np.argmin(np.abs(near - min(60, n)))])
        guess = int(mp[q]) + (n - q)                            # where the reference should have this cut
        c = cr[np.abs(cr - guess) <= 12]
        if c.size == 1:
            pairs.append((n, int(c[0])))
    if len(pairs) < 6:
        sys.exit(f"only {len(pairs)} scene cuts found in both captures - too few to tie the sound to the picture")
    pm = np.array(pairs, float)
    tv = pm[:, 0] / fps                                         # time of the frame after the cut in the main capture
    u = (pm[:, 1] / fps - beta) / alpha                         # the main capture's sound time of the same moment
    s, o, res, keep = robust_line(u, tv, 0.06)
    rms = float(np.sqrt((res[keep] ** 2).mean()))
    print(f"picture at the cuts: {int(keep.sum())} of {len(pairs)} cuts used; frame time = {s:.6f} * sound time {o:+.4f} s; "
          f"residual {rms * 1000:.1f} ms (largest {np.abs(res[keep]).max() * 1000:.1f} ms; a frame is {1000 / fps:.0f} ms)")
    last = C.KEEP[-1][1] / fps
    print(f"left as it is, the sound would be {(last - (last - o) / s) * 1000:+.0f} ms off the picture at the end of the film")
    if a.write:
        j = json.load(open(C.FILE, encoding="utf-8"))
        if not j.get("audio_rate"):
            sys.exit("project.json has no audio_rate - run init_project.py again")
        j["audio_stretch"], j["audio_offset"] = round(s, 7), round(o, 4)
        json.dump(j, open(C.FILE, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print("written to", C.FILE)
