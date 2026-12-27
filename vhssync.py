"""Stage 0, part 1: time alignment of several captures of the same tape.

The main capture defines the timeline (its frame numbers are used by every later stage). For each
extra capture this module finds, frame by frame, which of its frames shows the same moment:

  1. every frame of every capture is reduced to a tiny thumbnail (cached),
  2. the coarse offset between two captures is the peak of the summed thumbnail correlation
     over all frame offsets (FFT),
  3. the offset is then followed frame by frame (a capture program drops or repeats a frame now
     and then, which moves the offset by one) with a shortest-path search,
  4. stretches where the two captures do not show the same picture are left unmatched,
  5. frames a capture merely repeats are not used: a capture program that has no new frame from
     the device shows the previous one again, so that frame shows the wrong moment. A repeat is
     unmistakable on tape - a new frame always differs from the one before by the tape noise,
     a repeated one by next to nothing.

The pixel-accurate part (geometry, levels) is done later, per frame, by vhsmerge.
"""
import os
import json
import hashlib
import subprocess
import numpy as np
import vhsconfig as C
import vhsfix as V

SW, SH = 32, 24
S = dict(
    flat_std=4.0,      # a thumbnail with less contrast than this says nothing (black, blank screen)
    min_overlap=250,   # frames two captures must share at an offset for it to be considered
    reach=15,          # how far the offset may wander from the coarse one (dropped / repeated frames)
    drift=0.0015,      # ... plus this many frames per frame of capture: a capture that takes every frame of
                       # the device and one made by a recording program on the computer's clock slide
                       # apart steadily (a tape deck is rarely on the nominal speed; 0.1 % was measured)
    smooth=9,          # frames over which the match cost is averaged
    switch=0.04,       # cost of changing the offset by one frame
    sim_ok=0.80,       # pairs less similar than this (median over `gate` frames) are not the same moment
    gate=25,
    repeat=0.15,       # a frame that differs from the one before by less than this share of the usual
    repeat_win=51,     # difference (median over this many frames) is a repeat
    steady=151,        # frames over which the prevailing offset is taken
    steady_tol=0.03,   # a frame is matched at the prevailing offset unless another offset fits this much better
    bridge=75,         # frames around a matched stretch for which the frame of the other capture is guessed
)


def probe(path):
    """Basic facts about the video stream of a capture."""
    out = subprocess.run([C.FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames", "-of", "json", path],
                         capture_output=True, text=True).stdout
    st = json.loads(out)["streams"][0]
    num, den = (int(x) for x in st["r_frame_rate"].split("/"))
    return dict(width=int(st["width"]), height=int(st["height"]), fps=num / den,
                cfr=st["r_frame_rate"] == st["avg_frame_rate"], frames=int(st.get("nb_frames", 0) or 0))


def thumbnails(path, cache_dir):
    """uint8 [frames, SH*SW]: a small grey thumbnail of every frame (the edges are left out)."""
    st = os.stat(path)
    key = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|{SW}x{SH}".encode()).hexdigest()[:12]
    fn = os.path.join(cache_dir, f"thumbs_{key}.npy")
    if os.path.exists(fn):
        return np.load(fn)
    vf = f"crop=iw-48:ih-32:24:16,scale={SW}:{SH}:flags=area,format=gray"
    p = subprocess.Popen([V.FF, "-hide_banner", "-loglevel", "error", "-i", path, "-an", "-vf", vf,
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    data = p.stdout.read()
    p.wait()
    th = np.frombuffer(data, np.uint8)
    th = th[:len(th) // (SW * SH) * (SW * SH)].reshape(-1, SW * SH).copy()
    os.makedirs(cache_dir, exist_ok=True)
    np.save(fn, th)
    return th


def _window_median(x, k):
    pad = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)


def steps(path, cache_dir):
    """float32 [frames]: mean absolute difference of every frame to the frame before (reduced luma)."""
    st = os.stat(path)
    key = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|steps".encode()).hexdigest()[:12]
    fn = os.path.join(cache_dir, f"steps_{key}.npy")
    if os.path.exists(fn):
        return np.load(fn)
    w, h = 352, 240
    vf = f"crop=iw-64:ih-96:32:48,scale={w}:{h}:flags=area,format=gray"
    p = subprocess.Popen([V.FF, "-hide_banner", "-loglevel", "error", "-i", path, "-an", "-vf", vf,
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE, bufsize=w * h * 8)
    d, prev = [], None
    while True:
        buf = p.stdout.read(w * h)
        if len(buf) < w * h:
            break
        f = np.frombuffer(buf, np.uint8).astype(np.int16)
        d.append(0.0 if prev is None else float(np.abs(f - prev).mean()))
        prev = f
    p.wait()
    d = np.array(d, np.float32)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(fn, d)
    return d


def repeats(path, cache_dir):
    """bool [frames]: the frame is a copy of the frame before it."""
    d = steps(path, cache_dir).astype(np.float64)
    usual = _window_median(d, S["repeat_win"])
    rep = (d < S["repeat"] * usual) & (usual > 0.5)
    rep[0] = False
    return rep


def steady(delta, sim, sa, va, sb, vb):
    """The prevailing offset of every frame of b, and whether the frame can be matched at it.

    The shortest-path offsets wander by a frame where the picture hardly moves or is damaged;
    two captures made the same way keep one offset for minutes. A frame is matched at the
    prevailing offset unless a different offset fits it clearly better (then it is left out:
    it may be a real slip, and a frame of the wrong moment would be taken for damage)."""
    k = S["steady"]
    pad = np.pad(delta, (k // 2, k - 1 - k // 2), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, k)
    lo = int(delta.min())
    cnt = np.stack([(win == v).sum(1) for v in range(lo, int(delta.max()) + 1)])
    mode = cnt.argmax(0) + lo
    j = np.arange(len(sb))
    t = j + mode
    inside = (t >= 0) & (t < len(sa))
    tc = np.clip(t, 0, len(sa) - 1)
    sim_m = np.einsum("ij,ij->i", sb, sa[tc])
    ok = inside & vb & va[tc]
    sim_m = np.where(ok, sim_m, np.nan)
    best = np.where(np.isnan(sim), -1.0, sim)
    fits = ok & ((mode == delta) | (sim_m >= best - S["steady_tol"]))
    return mode, sim_m, fits


def unit(th):
    """Zero-mean, unit-length thumbnails and the mask of thumbnails that carry a picture."""
    s = th.astype(np.float32)
    s -= s.mean(1, keepdims=True)
    n = np.linalg.norm(s, axis=1, keepdims=True)
    ok = n[:, 0] > S["flat_std"] * np.sqrt(s.shape[1])
    s /= np.maximum(n, 1e-6)
    s[~ok] = 0
    return s, ok


def coarse(sa, va, sb, vb):
    """Best constant offset d (frame j of b <-> frame j + d of a). Returns (d, score, runner-up)."""
    rng = np.random.default_rng(1)
    nproj = 48
    pr = rng.standard_normal((sa.shape[1], nproj)).astype(np.float32)
    a, b = sa @ pr, sb @ pr
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(a, n, axis=0) * np.conj(np.fft.rfft(b, n, axis=0)), n, axis=0).sum(1) / nproj
    cnt = np.fft.irfft(np.fft.rfft(va.astype(np.float32), n) * np.conj(np.fft.rfft(vb.astype(np.float32), n)), n)
    need = min(S["min_overlap"], max(10, int(min(va.sum(), vb.sum()) // 2)))
    score = np.where(cnt >= need - 0.5, c / np.maximum(cnt, 1.0), -1.0)
    # offsets that make sense: -(len(b)-1) .. len(a)-1
    idx = np.r_[np.arange(0, len(a)), np.arange(n - len(b) + 1, n)]
    best = idx[np.argmax(score[idx])]
    d = int(best if best < len(a) else best - n)
    off = np.where(idx < len(a), idx, idx - n)
    far = np.abs(off - d) > 100
    second = float(score[idx][far].max()) if far.any() else -1.0
    return d, float(score[best]), second


def follow(sa, va, sb, vb, d0):
    """Offset of every frame of b (shortest path through the match costs). Returns (offsets, similarity)."""
    r = S["reach"] + int(np.ceil(S["drift"] * max(len(sa), len(sb)) / 2))
    nb, na = len(sb), len(sa)
    offs = np.arange(d0 - r, d0 + r + 1)
    K = len(offs)
    cost = np.full((nb, K), 0.5, np.float32)
    known = np.zeros((nb, K), bool)
    for k, dd in enumerate(offs):
        j0, j1 = max(0, -dd), min(nb, na - dd)
        if j1 <= j0:
            continue
        sim = np.einsum("ij,ij->i", sb[j0:j1], sa[j0 + dd:j1 + dd])
        ok = vb[j0:j1] & va[j0 + dd:j1 + dd]
        cost[j0:j1, k] = np.where(ok, 1.0 - sim, 0.5)
        known[j0:j1, k] = ok
    w = S["smooth"]
    pad = np.pad(cost, ((w // 2, w - 1 - w // 2), (0, 0)), mode="edge")
    cs = np.cumsum(np.vstack([np.zeros((1, K), np.float32), pad]), axis=0)
    sm = (cs[w:] - cs[:-w]) / w
    pen = S["switch"] * np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]).astype(np.float32)
    acc = sm[0].copy()
    back = np.zeros((nb, K), np.int16)
    for j in range(1, nb):
        m = acc[None, :] + pen                      # m[new, old]
        back[j] = m.argmin(1)
        acc = m[np.arange(K), back[j]] + sm[j]
    path = np.zeros(nb, np.int64)
    path[-1] = int(acc.argmin())
    for j in range(nb - 1, 0, -1):
        path[j - 1] = back[j, path[j]]
    # the smoothed costs only say roughly where the offset changed: place every change exactly,
    # where the unsmoothed costs of "before" and "after" add up to the least
    chg = list(np.nonzero(np.diff(path))[0] + 1)
    for i, p in enumerate(chg):
        k1, k2 = path[p - 1], path[p]
        lo = max(chg[i - 1] if i else 0, p - 2 * w)
        hi = min(chg[i + 1] if i + 1 < len(chg) else nb, p + 2 * w)
        c1, c2 = cost[lo:hi, k1].astype(np.float64), cost[lo:hi, k2].astype(np.float64)
        tot = np.r_[0.0, np.cumsum(c1)] + (c2.sum() - np.r_[0.0, np.cumsum(c2)])
        s = int(tot.argmin())
        path[lo:lo + s], path[lo + s:hi] = k1, k2
        chg[i] = lo + s
    rows = np.arange(nb)
    sim = np.where(known[rows, path], 1.0 - cost[rows, path], np.nan)
    # how much worse the neighbouring offsets are (close to 1 = the two captures sit between frames)
    side = []
    for sh in (-1, 1):
        p2 = np.clip(path + sh, 0, K - 1)
        both = known[rows, path] & known[rows, p2]
        if both.any():
            side.append(float(cost[rows, p2][both].mean() / max(cost[rows, path][both].mean(), 1e-6)))
    return offs[path], sim, (min(side) if side else float("nan"))


def gate(sim):
    """Frames whose surroundings really show the same picture in both captures."""
    g = S["gate"]
    pad = np.pad(sim, (g // 2, g - 1 - g // 2), constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(pad, g)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(win, axis=1)
    return np.nan_to_num(med, nan=0.0) >= S["sim_ok"]


def align(main_path, extra_path, cache_dir):
    """Map of the main timeline onto an extra capture: frame number there, or -1. Plus a report."""
    ta, tb = thumbnails(main_path, cache_dir), thumbnails(extra_path, cache_dir)
    sa, va = unit(ta)
    sb, vb = unit(tb)
    d0, score, second = coarse(sa, va, sb, vb)
    delta, sim, side = follow(sa, va, sb, vb, d0)
    mode, sim_m, fits = steady(delta, sim, sa, va, sb, vb)
    rep_b = repeats(extra_path, cache_dir)[:len(sb)]
    good = gate(sim_m) & fits & ~rep_b
    mp = np.full(len(sa), -1, np.int32)
    q = np.full(len(sa), -1.0, np.float32)
    for j in np.nonzero(good)[0]:
        t = j + int(mode[j])
        s = 0.0 if np.isnan(sim_m[j]) else float(sim_m[j])
        if 0 <= t < len(mp) and s > q[t]:
            mp[t], q[t] = j, s
    used = mp >= 0
    rep = dict(path=extra_path, frames=int(len(sb)), offset=int(d0), score=round(score, 4),
               runner_up=round(second, 4), matched=int(used.sum()),
               mean_similarity=round(float(np.nanmean(sim_m[good])) if good.any() else 0.0, 4),
               neighbour_cost_ratio=round(side, 2), repeated_frames=int(rep_b.sum()),
               off_the_prevailing_offset=int((gate(sim_m) & ~fits).sum()),
               offsets=sorted({int(v) for v in mode[good]}), runs=runs(mp))
    return mp, rep


def runs(mp):
    """Compress a frame map into [first main frame, last main frame + 1, first frame of the extra capture]."""
    out = []
    t = 0
    n = len(mp)
    while t < n:
        if mp[t] < 0:
            t += 1
            continue
        s = t
        while t + 1 < n and mp[t + 1] == mp[t] + 1:
            t += 1
        out.append([int(s), int(t + 1), int(mp[s])])
        t += 1
    return out


def guess(mp, frames, repeated=None):
    """Where a frame of the main capture could not be matched: the frame the other capture should
    show at that moment, going by the offset of the nearest matched frame (at most S["bridge"]
    frames away). -> map like mp, filled only where mp is -1.

    A frame cannot be matched when it is wrecked in one of the two captures - at the seam between
    two recordings a tape deck loses the picture for a second, and each playback loses it a little
    differently. If it is the main capture that lost it, the other capture's frame of that moment
    is the only picture there is. A guess may be a frame off (the deck slips while it has no
    picture), so it is only ever used as a whole frame, never to judge single pixels."""
    n = len(mp)
    g = np.full(n, -1, np.int32)
    idx = np.nonzero(mp >= 0)[0]
    if not idx.size:
        return g
    t = np.arange(n)
    pos = np.searchsorted(idx, t)
    before, after = idx[np.clip(pos - 1, 0, len(idx) - 1)], idx[np.clip(pos, 0, len(idx) - 1)]
    far = 10 ** 9
    db, da = np.where(pos > 0, t - before, far), np.where(pos < len(idx), after - t, far)
    ref = np.where(db <= da, before, after)
    j = t - (ref - mp[ref])
    ok = (mp < 0) & (np.minimum(db, da) <= S["bridge"]) & (j >= 0) & (j < frames)
    if repeated is not None:
        ok &= ~repeated[np.clip(j, 0, len(repeated) - 1)]
    g[ok] = j[ok]
    # the captures are read front to back: no guess may point behind a frame used earlier
    hi = np.minimum.accumulate(np.where(mp >= 0, mp, np.iinfo(np.int32).max)[::-1])[::-1]
    g[(g >= 0) & (g > hi)] = -1
    last = -1
    for k in np.nonzero((g >= 0) | (mp >= 0))[0]:
        v = int(mp[k]) if mp[k] >= 0 else int(g[k])
        if v < last:
            g[k] = -1
        else:
            last = v
    return g


def _maps(j, key):
    out = []
    for e in j["extras"]:
        mp = np.full(j["main"]["frames"], -1, np.int32)
        for s, t, j0 in e.get(key, []):
            mp[s:t] = np.arange(j0, j0 + (t - s))
        out.append((e["path"], mp))
    return out


def load(sync_file):
    """-> (main path, [(extra path, map of main frame -> extra frame or -1)])."""
    j = json.load(open(sync_file, encoding="utf-8"))
    return j["main"]["path"], _maps(j, "runs")


def load_guessed(sync_file):
    """-> [map of main frame -> guessed frame of that extra capture, or -1] (see guess())."""
    return [mp for _, mp in _maps(json.load(open(sync_file, encoding="utf-8")), "guessed")]
