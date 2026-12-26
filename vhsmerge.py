"""Stage 0, part 2: merge several captures of the same tape into one cleaner source.

Every playback of a tape is damaged in slightly different places (tracking, head clogging, noise),
so a pixel that is destroyed in the main capture is often intact in another capture of the very
same moment. For every frame of the main capture:

  1. each extra capture's frame of the same moment (see vhssync) is registered to the main frame
     with dense motion estimation - the captures differ by a small shift and by line jitter -
     and resampled ONCE onto the main frame's pixel grid,
  2. its levels are matched (gain / offset of luma, offset of chroma),
  3. it is trusted only where it demonstrably shows the same picture: clean pixels around must
     agree with the main frame,
  4. a pixel of the main frame is replaced by the other capture's pixel
       - where the main capture's previous and next frame (motion-compensated) agree with each
         other, the main frame is off both of them, and the other capture fits both, in
         brightness and colour: a dropout lives in one frame of one playback, so the frame that
         carries it is the odd one out - while real detail or a difference between the captures
         (levels, sharpness, a line of offset) shows in the neighbouring frames too and changes
         nothing. Where the motion cannot be followed nothing is taken (stage 1 repairs there);
       - or, with two or more extra captures, when they agree with each other and the main frame
         is far off (damage that sits in the same place for many frames).
     Tested on real captures: rules that judge the SHAPE of the difference (streak candidates,
     dense zones) replaced more good pixels than damaged ones, because a clean capture is full of
     thin horizontal detail and two captures never match to the pixel. Agreement over time does.
  5. a frame the main capture merely repeats (see vhssync) is replaced by another capture's frame
     of that moment, like a frame lost as a whole.

Nothing is invented: every replaced pixel is a real pixel of another capture of the same moment.
The result keeps the main capture's frame numbers; the later stages treat it as the source.
"""
import numpy as np
import cv2
import vhsfix as V

W, H = V.W, V.H

M = dict(
    th_time=18.0, k_time=2.0,        # how much better (levels / noise sigmas of the pair) the other capture must
                                     # agree with the neighbouring frames than the main frame does
    th_colour=16,          # ... and how far its colour (|dU| + |dV|) may be from theirs
    run=7,                 # vote: shortest horizontal run of disagreeing pixels
    th_imp=36.0, k_imp=3.5,          # vote: disagreement with two agreeing extra captures
    th_agree=14.0,         # ... which may differ from each other by no more than this
    trust_k=1.6, trust_add=2.0,      # local mean difference allowed, relative to the frame median
    vouch=0.5,             # share of a candidate blob of another capture the main frame must confirm
    vouch_err=1.5,         # ... with a mean difference of at most this many times the trusted one
    gain_lim=(0.85, 1.18),
    lost_ok=0.5,           # share of a stand-in frame that must connect to the previous frame
)

_GX, _GY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))


def levels(a, bw, clean):
    """Gain/offset of luma and offsets of chroma that bring the warped capture bw to the levels of a."""
    m = cv2.erode(clean.view(np.uint8), V.K_55)[::4, ::4] > 0
    if int(m.sum()) < 1500:
        return None
    sm = lambda c: cv2.GaussianBlur(c, (0, 0), 2.0)[::4, ::4].astype(np.float32)[m]
    ya, yb = sm(a[:, :, 0]), sm(bw[:, :, 0])
    g, o = 1.0, float(np.median(ya - yb))
    for _ in range(3):
        r = ya - (g * yb + o)
        s = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 0.5
        k = np.abs(r) < 2.5 * s
        if int(k.sum()) < 500:
            break
        xa, xb = ya[k], yb[k]
        vx = float(xb.var())
        if vx > 25.0:
            g = float(np.clip(((xb - xb.mean()) * (xa - xa.mean())).mean() / vx, *M["gain_lim"]))
        o = float(np.median(xa - g * xb))
    du = float(np.median(sm(a[:, :, 1]) - sm(bw[:, :, 1])))
    dv = float(np.median(sm(a[:, :, 2]) - sm(bw[:, :, 2])))
    return g, o, du, dv


def apply_levels(bw, lv):
    g, o, du, dv = lv
    f = bw.astype(np.float32)
    f[:, :, 0] = g * f[:, :, 0] + o
    f[:, :, 1] += du
    f[:, :, 2] += dv
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


def suspects(bcore, blind, ad, lim=1.0):
    """Streak candidates of the other capture that stay suspect of being damage.

    A candidate is only a shape: real picture detail (the edge of a table) looks the same. Such
    a blob is cleared when the main frame shows the same picture under it - judged on the part
    of the blob that the main frame can vouch for (where it is not damaged itself), which must
    be at least `vouch` of the blob. A dropout sitting at the same place in both captures (a
    defect of the tape itself) cannot be vouched for and stays suspect."""
    n, lab = cv2.connectedComponents(bcore.view(np.uint8), connectivity=8)
    if n <= 1:
        return bcore
    flat = lab.ravel()
    seen = (~blind).ravel().astype(np.float64)
    area = np.bincount(flat, minlength=n)
    cnt = np.bincount(flat, weights=seen, minlength=n)
    err = np.bincount(flat, weights=ad.ravel() * seen, minlength=n)
    real = (cnt >= M["vouch"] * area) & (cnt >= 8) & (err <= M["vouch_err"] * lim * np.maximum(cnt, 1.0))
    real[0] = True                                   # label 0 = not a candidate at all
    return ~real[lab]


def trust_map(ad, clean, lim):
    """Where the warped capture agrees with the main frame on the clean pixels around."""
    c = clean.astype(np.float32)
    out = np.zeros(ad.shape, bool)
    todo = np.ones(ad.shape, bool)
    for win, sup in (((41, 21), 0.15), ((161, 81), 0.08)):
        den = cv2.blur(c, win)
        num = cv2.blur(ad * c, win)
        have = todo & (den > sup)
        out |= have & (num <= lim * den)
        todo &= ~have
    return out


def register(a, b):
    """The frame b of another capture brought onto the grid and levels of the main frame a.

    Returns (yuv, usable mask, info) or None when the two do not connect."""
    fl, bad = V.raw_flow(a.half, b.half)
    direct = 1.0 - float(bad.mean())
    shift = (2.0 * float(np.median(fl[:, :, 0][~bad])), 2.0 * float(np.median(fl[:, :, 1][~bad]))) if direct > 0.02 else (0.0, 0.0)
    # between two captures of one moment the displacement is smooth, so where it could not be
    # measured (damage) it is carried in from the surroundings
    fl, bad = V.extend_flow(fl, bad, np.ones(bad.shape, bool))
    maps, valid = V.to_full(fl, bad)
    bw = cv2.remap(b.yuv, maps[0], maps[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    bcore = V.warp(b.cb | b.cd | b.cc, maps, nearest=True) > 0
    admg = (a.cand > 0) | (cv2.dilate(a.cc, V.K_H13) > 0)
    clean = valid & ~admg & ~(cv2.dilate(bcore.view(np.uint8), V.K_GROW) > 0)
    lv = levels(a.yuv, bw, clean)
    if lv is None:
        return None
    bw = apply_levels(bw, lv)
    ad = cv2.absdiff(a.yuv[:, :, 0], bw[:, :, 0]).astype(np.float32)
    lim = M["trust_k"] * (float(np.median(ad[clean])) if clean.any() else 0.0) + M["trust_add"]
    adc = cv2.absdiff(a.yuv[:, :, 1], bw[:, :, 1]).astype(np.float32) + cv2.absdiff(a.yuv[:, :, 2], bw[:, :, 2])
    limc = M["trust_k"] * (float(np.median(adc[clean])) if clean.any() else 0.0) + M["trust_add"]
    # error in units of what is allowed, luma or chroma, whichever is worse
    bdmg = cv2.dilate(suspects(bcore, admg | ~valid, np.maximum(ad / lim, adc / limc)).view(np.uint8), V.K_GROW) > 0
    usable = valid & ~bdmg & trust_map(ad, clean, lim)
    return bw, usable, dict(direct=direct, shift=shift, levels=lv)


def witness(a, b):
    """A neighbouring frame b of the main capture, motion-compensated onto frame a.
    Returns (yuv, valid mask): where the motion could be followed, it shows what a should show."""
    fl, bad = V.raw_flow(a.half, b.half)
    maps, valid = V.to_full(fl, bad)
    return cv2.remap(b.yuv, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), valid


def stand_in(b, shift, lv, prev_half):
    """A whole frame of another capture for a frame the main capture lost completely."""
    maps = (_GX + shift[0], _GY + shift[1])
    bw = cv2.remap(b.yuv, maps[0], maps[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if lv is not None:
        bw = apply_levels(bw, lv)
    if float(b.strong.mean()) > 0.10:
        return None                                   # that capture lost the frame as well
    if prev_half is not None:
        half = V.make_half(bw[:, :, 0], cv2.dilate(b.cb | b.cd, V.K_GROW))
        _, bad = V.raw_flow(prev_half, half)
        if 1.0 - float(bad.mean()) < M["lost_ok"]:
            return None
    return bw


def reference(a_yuv, aligned):
    """Per pixel: the reference picture, where it exists, and (2+ extras) where the extras agree."""
    if len(aligned) == 1:
        return aligned[0][0], aligned[0][1], None
    ys = np.stack([a_yuv[:, :, 0]] + [b[:, :, 0] for b, _ in aligned]).astype(np.float32)
    us = np.stack([np.ones((H, W), bool)] + [u for _, u in aligned])
    ys[~us] = np.inf
    nok = us[1:].sum(0)
    order = np.argsort(ys, axis=0)
    # one usable extra: that extra. More: the median of all captures, the main one included.
    med = np.take_along_axis(order, (nok // 2)[None], 0)[0]
    pick = np.where(nok >= 2, med, us[1:].argmax(0) + 1)
    stack = np.stack([a_yuv] + [b for b, _ in aligned])
    ref = np.take_along_axis(stack, pick[None, :, :, None], 0)[0]
    hi = np.where(us[1:], ys[1:], -np.inf).max(0)
    lo = np.where(us[1:], ys[1:], np.inf).min(0)
    agree = (nok >= 2) & ((hi - lo) < M["th_agree"])
    return ref, nok >= 1, agree


def merge_frame(a, aligned, prev=None, nxt=None):
    """a: V.F of the main frame; aligned: [(yuv, usable)] from register(); prev / nxt: the frames
    of the main capture before and after it as (yuv, valid) from witness(), or None.
    Returns (yuv, stats)."""
    A = a.yuv
    R, ok, agree = reference(A, aligned)
    ya, yr = A[:, :, 0].astype(np.int16), R[:, :, 0].astype(np.int16)
    dy = np.abs(ya - yr)
    admg = (a.cand > 0) | (cv2.dilate(a.cc, V.K_H13) > 0)
    # noise of a pair of captures, measured against each extra separately (the difference to a
    # median reference would be zero wherever the main frame itself is the median)
    sigs = []
    for bw, us in aligned:
        quiet = (us & ~admg)[::2, ::2]
        if int(quiet.sum()) > 2000:
            sigs.append(1.4826 * float(np.median(cv2.absdiff(A[:, :, 0], bw[:, :, 0])[::2, ::2][quiet])))
    sig = float(np.clip(min(sigs), 2.0, 20.0)) if sigs else 8.0

    by_time = np.zeros((H, W), bool)
    thr = max(M["th_time"], M["k_time"] * sig)
    if prev is not None and nxt is not None:
        (P, pv), (Q, qv) = prev, nxt
        py, qy = P[:, :, 0].astype(np.int16), Q[:, :, 0].astype(np.int16)
        # the two witnesses must agree with each other (a dropout in frame a is then the only thing
        # that differs); where they do not - motion that could not be followed, damage in one of
        # them - nothing can be told this way
        still = pv & qv & (cv2.blur(np.abs(py - qy).astype(np.float32), (5, 3)) < thr)
        em = np.minimum(np.abs(ya - py), np.abs(ya - qy))          # the main frame is off both
        er = np.maximum(np.abs(yr - py), np.abs(yr - qy))          # the other capture fits both
        gain = cv2.blur((em - er).astype(np.float32), (5, 1))      # damage comes in horizontal runs
        cdif = lambda x, y: cv2.absdiff(x[:, :, 1], y[:, :, 1]).astype(np.int16) + cv2.absdiff(x[:, :, 2], y[:, :, 2])
        colour = np.maximum(cdif(R, P), cdif(R, Q)) < M["th_colour"]        # ... in colour as well
        fit = ok & still & colour
        core = fit & (gain > thr) & (dy > 0.6 * thr)
        by_time = core | ((cv2.dilate(core.view(np.uint8), V.K_GROW) > 0) & fit & (gain > 0.4 * thr))
    by_vote = np.zeros((H, W), bool)
    if agree is not None:
        # damage comes in horizontal runs; a lone pixel that differs is detail, noise or misregistration
        far = (dy > max(M["th_imp"], M["k_imp"] * sig)).astype(np.float32)
        run = cv2.dilate((cv2.blur(far, (M["run"], 1)) > 0.99).view(np.uint8), np.ones((1, M["run"]), np.uint8)) > 0
        by_vote = agree & ok & run & (far > 0) & ~by_time
    take = by_time | by_vote

    out = A.copy()
    cv2.copyTo(R, take.view(np.uint8), out)
    return out, dict(taken=float(take.mean()), by_time=float(by_time.mean()), by_vote=float(by_vote.mean()),
                     usable=float(ok.mean()), sigma=sig, cand=float(admg.mean()))


class Cursor:
    """Sequential reader of one capture (the frame map only moves forward)."""

    def __init__(self, path, first, last):
        self.it = V.read_frames(first, last - first + 1, src=path)
        self.pos = first - 1
        self.frame = None

    def get(self, j):
        if j < self.pos:
            raise RuntimeError(f"frame map goes backwards ({j} after {self.pos})")
        while self.pos < j:
            self.frame = next(self.it, None)
            self.pos += 1
        return self.frame


KEYS = ["taken", "by_time", "by_vote", "usable", "sigma", "cand", "extras", "lost", "gain", "dx", "dy"]


def merge_range(a, b, extras, main_src=None, lost=frozenset()):
    """Yield (frame number, merged yuv, stats) for main frames [a, b).

    extras: [(path, map)] where map[t] is the frame of that capture showing main frame t, or -1.
    lost:   main frames that are garbage as a whole or a mere repeat of the frame before; they are
            replaced by an extra capture's frame of that moment when one exists (otherwise they
            stay as read_frames delivers them)."""
    curs = []
    for path, mp in extras:
        js = mp[a:b]
        js = js[js >= 0]
        curs.append(Cursor(path, int(js.min()), int(js.max())) if js.size else None)
    last = [None] * len(extras)                # last good (shift, levels) per extra
    prev_half = None
    first = max(0, a - 1)
    it = V.read_frames(first, b - first + 1, src=main_src, raw=True)
    mk = lambda t, yuv: V.F(t, yuv) if yuv is not None else None
    prev = mk(a - 1, next(it)) if first < a else None
    cur = mk(a, next(it))
    for t in range(a, b):
        nxt = mk(t + 1, next(it, None))
        fa, yuv = cur, cur.yuv
        st = dict.fromkeys(KEYS, 0.0)
        out = yuv
        fb = []
        for i, (path, mp) in enumerate(extras):
            j = int(mp[t]) if curs[i] is not None else -1
            fr = curs[i].get(j) if j >= 0 else None
            fb.append(V.F(j, fr) if fr is not None else None)
        if t in lost:
            for i, f in enumerate(fb):
                if f is None or last[i] is None:
                    continue
                bw = stand_in(f, last[i][0], last[i][1], prev_half)
                if bw is not None:
                    out = bw
                    st["lost"] = 1.0
                    st["extras"] = 1.0
                    break
        else:
            aligned = []
            for i, f in enumerate(fb):
                if f is None:
                    continue
                r = register(fa, f)
                if r is None:
                    continue
                aligned.append(r[:2])
                last[i] = (r[2]["shift"], r[2]["levels"])
                st["gain"], st["dx"], st["dy"] = r[2]["levels"][0], r[2]["shift"][0], r[2]["shift"][1]
            if aligned:
                # the neighbouring frames only serve as witnesses; one that is lost itself is no witness
                wit = [witness(fa, f) if f is not None and f.idx not in lost else None for f in (prev, nxt)]
                out, ms = merge_frame(fa, aligned, wit[0], wit[1])
                st.update(ms)
                st["extras"] = float(len(aligned))
        prev_half = V.make_half(out[:, :, 0], fa.cand) if out is yuv else V.make_half(out[:, :, 0], np.zeros((H, W), np.uint8))
        yield t, out, st
        prev, cur = cur, nxt
