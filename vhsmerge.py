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
  5. a frame the main capture has no picture for is replaced AS A WHOLE by another capture's frame
     of that moment: a frame listed as lost or merely repeated (see find_lost, vhssync), a frame
     drowned in dropouts, and a frame torn apart by a loss of tracking. The last kind is typical
     of the seam between two recordings, where a deck loses the picture for a second - and loses
     it a little differently on every playback, so one capture often still has what another
     lost. Such a frame matches nothing, which is why vhssync cannot align it; the other
     captures' frames for it are guessed from the offset around the gap (vhssync.guess). It is
     recognised by being on its own: it does not continue the picture shown before, and no other
     capture confirms it (at a scene cut the captures confirm each other). The stand-in must in
     turn continue the picture shown before clearly better than the main frame does - or, after
     a stretch that nothing could read, be confirmed by a second capture.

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
    lost_ok=0.5,           # share of a frame that must connect to the frame before for it to continue the picture
    lost_floor=0.35,       # a stand-in must connect at least this much to the frame shown before, and
    lost_margin=0.15,      # this much better than the main frame does
    lost_res=16,           # ... with no more than this difference left (levels, half-size picture)
    lost_same=0.55,        # share of the main frame another capture must confirm for it to count as a picture
    lost_torn=0.70,        # ... and next to a lost frame, where frames are often half gone
    edge_dark=24.0,        # mean level below which a line at the top or bottom edge carries no picture
    edge_smear=8,          # blank edge lines of a stand-in: up to this many are filled from the next line,
    edge_max=40,           # more (up to this many) from the frame shown before
    lost_strong=0.10,      # a frame with this share of unmistakable damage is no picture any more
    lost_step=10.0,        # mean change against the previous frame below which a frame is not examined
    lost_stay=0.05,        # a run of stand-ins stays with one capture unless another connects this much better
    lost_gap=0.20,         # ... and prefers a capture that also has the next frame (two captures taking turns flicker)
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


def connect(half_a, half_b):
    """Share of frame a that frame b shows as well, once its motion is followed.

    V.raw_flow judges the match against the noise of the pair itself, which lets two frames that
    differ everywhere (a blank frame and a picture) pass; so the difference left must be small
    in absolute terms too."""
    fl, bad = V.raw_flow(half_a, half_b)
    wh = cv2.remap(half_b, V._GXh + fl[:, :, 0], V._GYh + fl[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return float((~bad & (cv2.blur(cv2.absdiff(half_a, wh), (7, 7)) < M["lost_res"])).mean())


def stand_in(b, shift, lv):
    """A whole frame of another capture, brought to the main capture's position and levels, for a
    frame the main capture lost. Returns (yuv, its half-size picture for motion estimation), or
    None when that capture has no picture there either."""
    if float(b.strong.mean()) > M["lost_strong"]:
        return None
    maps = (_GX + shift[0], _GY + shift[1])
    bw = cv2.remap(b.yuv, maps[0], maps[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if lv is not None:
        bw = apply_levels(bw, lv)
    return bw, V.make_half(bw[:, :, 0], cv2.dilate(b.cb | b.cd, V.K_GROW))


def mend_edges(bw, prev_out):
    """A capture made another way may end a few lines earlier at the top or bottom than the main
    one, which shows as a dark line flashing at the edge while its frames stand in. Such blank
    lines are filled from the nearest line with picture; a wide band (the picture slipped
    vertically at that moment) from the frame shown before."""
    rows = bw[:, :, 0].mean(1)
    for edge in (0, 1):
        n = 0
        while n < M["edge_max"] and rows[H - 1 - n if edge else n] < M["edge_dark"]:
            n += 1
        if n < 2 or n >= M["edge_max"]:
            continue                                  # the main capture's own blank line, or a dark scene
        blank = slice(H - n, H - 1) if edge else slice(1, n)        # the outermost line stays as it is
        if n > M["edge_smear"] and prev_out is not None:
            bw[blank] = prev_out[blank]
        else:
            bw[blank] = bw[H - n - 1] if edge else bw[n]
    return bw


def choose(cands, prev_half, stay, goes_on, c_main, prior, pair):
    """The stand-in to show, out of [(capture, yuv, half)], or None.

    A frame of another capture is believed when it continues the picture shown before clearly
    better than the main frame does (c_main) - or simply well, if there is a reason to distrust
    the main frame anyway (prior: it is listed as lost, drowned in dropouts or next to a lost
    one). pair: the main frame continues nothing at all, so the picture before may be gone as
    well (a stretch no capture could read); then two captures showing the same picture at that
    moment are believed too. -> (score, yuv, capture)"""
    need = max(M["lost_floor"], c_main + M["lost_margin"])
    if prior:
        need = min(need, M["lost_ok"])
    pick = None
    for i, bw, h in cands:
        c = connect(prev_half, h) if prev_half is not None else 0.0
        if c < need:
            if not pair:
                continue
            c = max([connect(h, h2) for k, _, h2 in cands if k != i], default=0.0)
            if c < M["lost_ok"]:
                continue
        score = c + (M["lost_stay"] if i == stay else 0.0) - (0.0 if goes_on[i] else M["lost_gap"])
        if pick is None or score > pick[0]:
            pick = (score, bw, i)
    return pick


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


KEYS = ["taken", "by_time", "by_vote", "usable", "sigma", "cand", "extras", "lost", "gain", "dx", "dy", "stand_in"]


def merge_range(a, b, extras, main_src=None, lost=frozenset(), guessed=None):
    """Yield (frame number, merged yuv, stats) for main frames [a, b).

    extras:  [(path, map)] where map[t] is the frame of that capture showing main frame t, or -1.
    lost:    main frames that are garbage as a whole or a mere repeat of the frame before.
    guessed: per extra capture a map like the one in extras for frames that could not be matched
             (vhssync.guess), or None.

    A frame of the main capture is replaced as a whole by another capture's frame of that moment
    when it is listed as lost, when it is drowned in dropouts, or when it does not continue the
    picture shown before AND shows something else than every other capture does at that moment
    (at a scene cut the captures agree with each other; a frame torn apart by a loss of tracking
    is on its own). The frames right next to a lost one are held to a stricter comparison. See
    choose() for which capture is believed. When none is, a lost frame stays as read_frames
    delivers it and any other frame is merged pixel by pixel like every frame."""
    curs = []
    for i, (path, mp) in enumerate(extras):
        js = mp[a:b] if guessed is None else np.concatenate([mp[a:b], guessed[i][a:b]])
        js = js[js >= 0]
        curs.append(Cursor(path, int(js.min()), int(js.max())) if js.size else None)
    last = [None] * len(extras)                # last good (shift, levels) per extra
    stay = -1                                  # the capture the previous stand-in came from
    first = max(0, a - 1)
    it = V.read_frames(first, b - first + 1, src=main_src, raw=True)
    mk = lambda t, yuv: V.F(t, yuv) if yuv is not None else None
    prev = mk(a - 1, next(it)) if first < a else None
    cur = mk(a, next(it))
    prev_half, prev_out = (prev.half, prev.yuv) if prev is not None else (None, None)

    def at(i, u):
        """Frame of extra capture i for main frame u: the matched one, else the guessed one, else -1."""
        mp = extras[i][1]
        if curs[i] is None or u >= len(mp):
            return -1
        return int(mp[u]) if mp[u] >= 0 or guessed is None else int(guessed[i][u])

    for t in range(a, b):
        nxt = mk(t + 1, next(it, None))
        fa, yuv = cur, cur.yuv
        st = dict.fromkeys(KEYS, 0.0)
        out = yuv
        fb, sure, goes_on = [], [], []
        for i, (path, mp) in enumerate(extras):
            j = at(i, t)
            sure.append(j >= 0 and mp[t] >= 0)
            goes_on.append(at(i, t + 1) >= 0)
            fr = curs[i].get(j) if j >= 0 else None
            fb.append((j, fr) if fr is not None else None)
        have = [i for i, f in enumerate(fb) if f is not None]
        listed = t in lost
        torn = (t - 1) in lost or (t + 1) in lost         # the frames around a wrecked one are often half gone
        heavy = float(fa.strong.mean()) > M["lost_strong"]
        alone = bool(have) and (listed or heavy)
        look, c_main = alone, 0.0
        if have and not listed and prev_half is not None and (
                alone or torn or float(cv2.absdiff(prev_half, fa.half).mean()) >= M["lost_step"]):
            c_main = connect(prev_half, fa.half)          # does the main frame continue the picture shown before?
            look = alone or torn or c_main < M["lost_ok"]
        pick, reg = None, {}
        if look:
            for i in have:
                fb[i] = V.F(*fb[i])
            if not alone:
                # does any other capture show the picture of the main frame at this moment? (the
                # share of it that the pixel-by-pixel merge would trust; measured between captures,
                # where connect() falls short because their noise and sharpness differ)
                for i in have:
                    reg[i] = register(fa, fb[i])
                alone = max([float(r[1].mean()) for r in reg.values() if r is not None], default=0.0) < (
                    M["lost_torn"] if torn else M["lost_same"])
            if alone:
                cands = []
                for i in have:
                    if last[i] is None and prev_out is not None:
                        # this capture has not been seen next to the main one yet: take its shift
                        # and levels against the frame shown before
                        r = register(V.F(t - 1, prev_out), fb[i])
                        if r is not None and float(r[1].mean()) >= M["lost_same"]:
                            last[i] = (r[2]["shift"], r[2]["levels"])
                    s = stand_in(fb[i], last[i][0], last[i][1]) if last[i] is not None else None
                    if s is not None:
                        cands.append((i, s[0], s[1]))
                pick = choose(cands, prev_half, stay, goes_on, c_main, listed or torn or heavy,
                              not listed and c_main < M["lost_floor"])
        if pick is not None:
            out, stay = mend_edges(pick[1], prev_out), pick[2]
            st["lost"] = st["extras"] = 1.0
            st["stand_in"] = float(stay + 1)
        else:
            stay = -1
        if pick is None and not listed:
            aligned = []
            for i in have:
                if not sure[i]:
                    continue
                f = fb[i] if isinstance(fb[i], V.F) else V.F(*fb[i])
                r = reg[i] if i in reg else register(fa, f)
                if r is None:
                    continue
                aligned.append(r[:2])
                if float(r[1].mean()) >= M["lost_same"]:          # a fit on a blank or wrecked frame says nothing
                    last[i] = (r[2]["shift"], r[2]["levels"])
                st["gain"], st["dx"], st["dy"] = r[2]["levels"][0], r[2]["shift"][0], r[2]["shift"][1]
            if aligned:
                # the neighbouring frames only serve as witnesses; one that is lost itself is no witness
                wit = [witness(fa, f) if f is not None and f.idx not in lost else None for f in (prev, nxt)]
                out, ms = merge_frame(fa, aligned, wit[0], wit[1])
                st.update(ms)
                st["extras"] = float(len(aligned))
        prev_half = V.make_half(out[:, :, 0], fa.cand) if out is yuv else V.make_half(out[:, :, 0], np.zeros((H, W), np.uint8))
        prev_out = out
        yield t, out, st
        prev, cur = cur, nxt
