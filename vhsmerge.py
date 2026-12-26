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
  4. pixels of the main frame are replaced where the main frame is damaged and the reference is
     not: spatial streak candidates confirmed by the reference, streaks that show up only in the
     difference of the captures, everything that disagrees inside heavily damaged zones, and -
     with two or more extra captures - whatever the main capture alone disagrees about (vote).

Nothing is invented: every replaced pixel is a real pixel of another capture of the same moment.
The result keeps the main capture's frame numbers; the later stages treat it as the source.
"""
import numpy as np
import cv2
import vhsfix as V

W, H = V.W, V.H

M = dict(
    run=7,                 # shortest streak (px)
    th_conf=10.0,          # a streak candidate is confirmed when its run-averaged difference to the
    k_conf=1.2,            # reference exceeds this many levels / noise sigmas of the pair
    th_cconf=10.0, k_cconf=2.0,      # the same for chroma streaks
    th_dstreak=24.0, k_dstreak=2.8,  # streak visible only in the difference of the captures
    streak_margin=8,       # ... the main frame must look this much more streak-like than the reference
    white=222, black=28,   # ... or be burnt out / blacked out where the reference is not
    zone_density=0.16,     # confirmed-damage density that makes a heavy zone
    th_soft=6.0, k_soft=0.9,         # disagreement needed inside a heavy zone
    th_imp=36.0, k_imp=3.5,          # vote: disagreement with two agreeing extra captures
    th_agree=14.0,         # ... which may differ from each other by no more than this
    trust_k=1.6, trust_add=2.0,      # local mean difference allowed, relative to the frame median
    vouch=0.5,             # share of a candidate blob of another capture the main frame must confirm
    vouch_err=1.5,         # ... with a mean difference of at most this many times the trusted one
    gain_lim=(0.85, 1.18),
    lost_ok=0.5,           # share of a stand-in frame that must connect to the previous frame
)

K_RUN = cv2.getStructuringElement(cv2.MORPH_RECT, (M["run"], 1))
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


def merge_frame(a, aligned):
    """a: V.F of the main frame; aligned: [(yuv, usable)] from register(). Returns (yuv, stats)."""
    A = a.yuv
    R, ok, agree = reference(A, aligned)
    ya, yr = A[:, :, 0], R[:, :, 0]
    dy = ya.astype(np.float32) - yr.astype(np.float32)
    dc = cv2.absdiff(A[:, :, 1], R[:, :, 1]).astype(np.float32) + cv2.absdiff(A[:, :, 2], R[:, :, 2])
    admg = (a.cand > 0) | (cv2.dilate(a.cc, V.K_H13) > 0)
    # noise of a pair of captures, measured against each extra separately (the difference to a
    # median reference would be zero wherever the main frame itself is the median)
    sigs, sigcs = [], []
    for bw, us in aligned:
        quiet = (us & ~admg)[::2, ::2]
        if int(quiet.sum()) > 2000:
            sigs.append(1.4826 * float(np.median(cv2.absdiff(ya, bw[:, :, 0])[::2, ::2][quiet])))
            c = cv2.absdiff(A[:, :, 1], bw[:, :, 1])[::2, ::2].astype(np.float32) + cv2.absdiff(A[:, :, 2], bw[:, :, 2])[::2, ::2]
            sigcs.append(1.4826 * float(np.median(c[quiet])))
    sig = float(np.clip(min(sigs), 2.0, 20.0)) if sigs else 8.0
    sigc = float(np.clip(min(sigcs), 2.0, 14.0)) if sigcs else 5.0

    dh = cv2.blur(dy, (M["run"], 1))
    th = max(M["th_conf"], M["k_conf"] * sig)
    conf = ((a.cb > 0) & (dh > th)) | ((a.cd > 0) & (dh < -th))
    conf |= (a.cc > 0) & (cv2.blur(dc, (13, 1)) > max(M["th_cconf"], M["k_cconf"] * sigc))

    # streaks seen only in the difference: the main frame must be the one that carries them
    ths = max(M["th_dstreak"], M["k_dstreak"] * sig)
    ds = V.run_open((dy > ths).view(np.uint8), K_RUN) | V.run_open((dy < -ths).view(np.uint8), K_RUN)
    if ds.any():
        hat = lambda y: cv2.max(cv2.morphologyEx(y, cv2.MORPH_TOPHAT, V.K_V7), cv2.morphologyEx(y, cv2.MORPH_BLACKHAT, V.K_V7))
        streaky = hat(ya).astype(np.int16) > hat(yr).astype(np.int16) + M["streak_margin"]
        burnt = ((ya >= M["white"]) & (yr < M["white"])) | ((ya <= M["black"]) & (yr > M["black"]))
        conf |= (ds > 0) & (streaky | burnt)
    conf &= ok

    take = cv2.dilate(conf.view(np.uint8), V.K_GROW) > 0
    dens = cv2.blur(conf.astype(np.float32), (25, 9))
    zone = cv2.dilate((dens > M["zone_density"]).view(np.uint8), V.K_ZONE) > 0
    take |= zone & ((np.abs(dy) > max(M["th_soft"], M["k_soft"] * sig)) | (dc > max(M["th_soft"], 2.0 * sigc)))
    if agree is not None:
        take |= agree & (np.abs(dy) > max(M["th_imp"], M["k_imp"] * sig))
    take &= ok

    out = A.copy()
    cv2.copyTo(R, take.view(np.uint8), out)
    return out, dict(taken=float(take.mean()), confirmed=float(conf.mean()), usable=float(ok.mean()),
                     zone=float(zone.mean()), sigma=sig, cand=float(admg.mean()))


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


KEYS = ["taken", "confirmed", "usable", "zone", "sigma", "cand", "extras", "lost", "gain", "dx", "dy"]


def merge_range(a, b, extras, main_src=None, lost=frozenset()):
    """Yield (frame number, merged yuv, stats) for main frames [a, b).

    extras: [(path, map)] where map[t] is the frame of that capture showing main frame t, or -1.
    lost:   main frames that are garbage as a whole; they are replaced by an extra capture's frame
            when one exists (otherwise they stay as read_frames delivers them)."""
    curs = []
    for path, mp in extras:
        js = mp[a:b]
        js = js[js >= 0]
        curs.append(Cursor(path, int(js.min()), int(js.max())) if js.size else None)
    last = [None] * len(extras)                # last good (shift, levels) per extra
    prev_half = None
    for k, yuv in enumerate(V.read_frames(a, b - a, src=main_src, raw=True)):
        t = a + k
        fa = V.F(t, yuv)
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
                out, ms = merge_frame(fa, aligned)
                st.update(ms)
                st["extras"] = float(len(aligned))
        prev_half = V.make_half(out[:, :, 0], fa.cand) if out is yuv else V.make_half(out[:, :, 0], np.zeros((H, W), np.uint8))
        yield t, out, st
