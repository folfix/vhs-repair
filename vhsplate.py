"""Stage 1b: scene model ("plate") built from the clean frames of the whole shot.

Where a frame has large destroyed areas, the neighbouring frames are destroyed in the same
places, so stage 1 had nothing clean to copy from. Other moments of the same shot often show the
same part of the scene intact. For every heavily damaged frame:

  1. clean key frames are picked across the whole shot (least damaged frame of each time slot),
  2. the damaged frame is registered to them using only its undamaged part (SIFT features ->
     affine transform, small dense refinement) - they may be many seconds away,
  3. per pixel, the median over the registered key frames is taken, using only pixels that were
     untouched in their own frame; the spread (MAD) tells whether the place is static,
  4. inside the heavily damaged area the ORIGINAL frame is compared with this plate:
       * original pixels that agree with the plate are real and are kept as they are,
       * where the surroundings show the static scene, the pixels that disagree are damage and
         are taken from the plate,
       * where the surviving pixels show something else than the plate (people, anything that
         moves), nothing is taken from another moment - the stage-1 result, built from the
         adjacent frames, stays.
"""
import os, glob, json, warnings
import numpy as np
import cv2
import vhsfix as V

W, H, HW, HH = V.W, V.H, V.HW, V.HH

Q = dict(
    n_keys=64,           # key frames per shot
    key_dmg_max=0.14,    # a key frame may have at most this share of repaired pixels ...
    key_dmg_rel=2.2,     # ... and at most this many times the shot's typical value
    top_k=11,            # registered key frames used per target frame
    min_inliers=28,
    max_refine=4.0,      # dense refinement after the affine fit must stay below this (half-res px)
    max_refine_chain=10.0,  # ... after a motion-chain registration (it drifts more)
    chain_reach=400,     # motion chain: look for clean frames up to this many frames away (16 s)
    change_thr=12,       # a pixel counts as "really damaged" if stage 1 changed its luma by more
    zone_density=0.30,   # share of really damaged pixels (49x25 window) that makes an area heavy
    min_zone=0.06,       # frames with less heavy area are passed through untouched
    key_zone_density=0.18,  # parts of a key frame damaged more densely than this are not used
    core_density=0.50,   # share of really damaged pixels that marks the core of a destroyed area
    min_clean=4,         # min untouched samples for the truth median
    mad_k=2.2,           # static & well registered: MAD below mad_k * typical MAD ...
    mad_min=6.0,         # ... but at least this
    k_agree=2.0,         # an original pixel agrees with the plate within k_agree noise sigmas
    agree_lo=14.0,
    agree_hi=26.0,
    k_chroma=3.0,        # ... and within k_chroma times the typical colour difference
    frac_static=0.30,    # share of agreeing original pixels (31x15) that proves the static scene
    frac_sure=0.55,      # ... and the share above which every disagreeing pixel is taken as damage
    lowpass_max=12.0,    # otherwise: mean deviation of the non-streak pixels must stay below this
    min_support=0.06,    # ... measured on at least this share of the neighbourhood
    bar_white=222,       # thick dropout bars: clipped white in the original ...
    bar_chroma=26.0,     # ... colourless (|U-128| + |V-128| below this) ...
    bar_dev=45.0,        # ... and at least this much brighter than the plate
    bar_run=25,          # ... at least this long along the line
    bar_rows=31,         # ... but fewer than this many lines high (taller = an object, not a dropout)
    carry_reach=75,      # a frame that cannot be matched may take over the registration of a frame
                         # matched at most this many frames earlier ...
    carry_min_area=0.08, # ... if both still share this much undamaged picture ...
    carry_cc=0.85,       # ... on which the camera motion between them is measured this reliably
    bar_fill=0.35,       # ... filling at least this share of its bounding box
    bar_ok=0.70,         # ... with the plate confident under at least this share of it
    bar_ring=0.30,       # ... and surrounded by this share of pixels that agree with the plate
)

cv2.setNumThreads(1)
K_ZD = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9))
K_55 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
K_BAR_CORE = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
K_BAR_RIM = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
K_BAR_RING = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
BAR_DEBUG = None            # set to a list to collect one line per white blob that was judged
_dis = None
_sift = None
_bf = None


def tools():
    global _dis, _sift, _bf
    if _dis is None:
        _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        _sift = cv2.SIFT_create(nfeatures=800, contrastThreshold=0.02)
        _bf = cv2.BFMatcher(cv2.NORM_L2)
    return _dis, _sift, _bf


def load_stats(rep_dir):
    """frame -> share of repaired pixels (stage-1 statistics)."""
    out = {}
    for p in glob.glob(os.path.join(rep_dir, "chunk_*.json")):
        j = json.load(open(p))
        k = j["keys"].index("dmg")
        for r in j["rows"]:
            out[int(r[0])] = float(r[k])
    return out


def pick_keys(lo, hi, stats):
    """Least damaged frame of each time slot of the shot [lo, hi)."""
    n = min(Q["n_keys"], max(1, (hi - lo) // 6))
    edges = np.linspace(lo, hi, n + 1).astype(int)
    picks = []
    for a, b in zip(edges[:-1], edges[1:]):
        cand = [(stats[i], i) for i in range(a, b) if i in stats]
        if cand:
            picks.append(min(cand))
    if not picks:
        return []
    typ = float(np.median([d for d, _ in picks]))
    lim = min(Q["key_dmg_max"], max(Q["key_dmg_rel"] * typ, 0.03))
    return [i for d, i in picks if d <= lim]


class Fr:
    """A frame: original, stage-1 output, mask of pixels untouched by stage 1, analysis images."""
    __slots__ = ("idx", "orig", "rep", "intact", "half", "kp", "des", "zone", "zone_area", "core")

    def __init__(self, idx, orig, rep, key=False, feats=True):
        self.idx = idx
        self.orig = None if key else orig
        self.rep = rep
        self.intact = (orig == rep).all(axis=2).astype(np.uint8)
        y = rep[:, :, 0]
        self.half = cv2.resize(cv2.GaussianBlur(y, (0, 0), 1.4), (HW, HH), interpolation=cv2.INTER_AREA)
        self.kp = self.des = None
        self.zone = None
        self.core = None
        self.zone_area = 0.0
        changed = (cv2.absdiff(orig[:, :, 0], y) > Q["change_thr"]).astype(np.float32)
        dens = cv2.blur(changed, (49, 25))
        if key:
            if feats:
                self.features(None)
            # in a key frame everything is usable as "truth" except its own heavily damaged spots
            # (isolated repairs there were made from adjacent frames and are reliable)
            self.intact = 1 - cv2.dilate((dens > Q["key_zone_density"]).astype(np.uint8), K_ZD)
        else:
            z = (dens > Q["zone_density"]).astype(np.uint8)
            self.zone_area = float(z.mean())
            if self.zone_area >= Q["min_zone"]:
                self.zone = cv2.dilate(z, K_ZD)
                self.core = dens > Q["core_density"]

    def features(self, mask):
        _, sift, _ = tools()
        g = cv2.GaussianBlur(self.rep[:, :, 0], (0, 0), 1.6)
        kp, des = sift.detectAndCompute(g, mask)
        self.kp = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
        self.des = des


def register(cur, key):
    """Affine transform current -> key frame from feature matches, and the inlier count."""
    _, _, bf = tools()
    if cur.des is None or key.des is None or len(cur.kp) < 12 or len(key.kp) < 12:
        return None
    m = bf.knnMatch(cur.des, key.des, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < Q["min_inliers"]:
        return None
    p1 = cur.kp[[g.queryIdx for g in good]]
    p2 = key.kp[[g.trainIdx for g in good]]
    A, inl = cv2.estimateAffine2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if A is None or int(inl.sum()) < Q["min_inliers"]:
        return None
    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    if not (0.6 < det < 1.6):
        return None
    return A.astype(np.float32), int(inl.sum())


def extend_zone(fl, bad, zone_half):
    """Inside the destroyed area the current frame cannot guide the registration at all:
    there the motion is carried in from the reliable surroundings only."""
    rel = (~bad & ~zone_half).astype(np.float32)
    out = fl.copy()
    newbad = bad.copy()
    newbad[zone_half] = True
    todo = zone_half.copy()
    for k in (41, 91, 181):
        if not todo.any():
            break
        den = cv2.blur(rel, (k, k))
        num = cv2.blur(fl * rel[:, :, None], (k, k))
        ok = todo & (den > 0.05)
        if ok.any():
            out[ok] = num[ok] / den[ok][:, None]
            newbad[ok] = False
            todo &= ~ok
    if todo.any():
        # deep inside a large destroyed area: rely on the feature-based registration alone,
        # corrected by the typical residual motion of the reliable part
        r = rel > 0
        g = np.array([np.median(fl[:, :, 0][r]), np.median(fl[:, :, 1][r])], np.float32) if r.sum() > 200 \
            else np.zeros(2, np.float32)
        out[todo] = g
        newbad[todo] = False
    return out, newbad


def carry(cur, last, zone_half):
    """Registration for a frame that is too damaged to be matched on its own: the registration of
    the last frame that was matched (`last`), combined with the camera motion between the two,
    measured directly on the parts both frames still have. Returns [] if that cannot be trusted."""
    both = ~zone_half & ~last["zone_half"]
    if both.mean() < Q["carry_min_area"]:
        return []
    M = np.eye(2, 3, dtype=np.float32)
    try:
        cc, M = cv2.findTransformECC(cur.half, last["half"], M, cv2.MOTION_EUCLIDEAN,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5),
                                     (both * 255).astype(np.uint8), 5)
    except cv2.error:
        return []
    if cc < Q["carry_cc"] or abs(M[0, 2]) > 10 or abs(M[1, 2]) > 10 or abs(M[0, 1]) > 0.03:
        return []
    M3 = np.vstack([M, [0, 0, 1]]).astype(np.float64)
    M3[:2, 2] *= 2.0                                   # half-res -> full-res pixels
    out = []
    for inl, k, A in last["regs"]:
        A3 = np.vstack([A, [0, 0, 1]]).astype(np.float64)
        out.append((inl, k, (A3 @ M3)[:2].astype(np.float32)))      # current -> last -> key
    return out


def refine(cur, key, A, zone_half, max_refine, ecc=False):
    """Small dense refinement after the affine registration. Returns full-res maps into `key` + validity."""
    dis, _, _ = tools()
    Ah = A.copy()
    Ah[:, 2] *= 0.5                                    # same transform in half-res coordinates
    if ecc:
        # the motion chain drifts over seconds: polish the global alignment directly on the
        # pictures (undamaged part only) before the dense refinement
        try:
            _, Ah2 = cv2.findTransformECC(cur.half, key.half, Ah.copy(), cv2.MOTION_AFFINE,
                                          (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4),
                                          ((~zone_half) * 255).astype(np.uint8), 5)
            d = Ah2 - Ah
            if abs(d[0, 2]) < 25 and abs(d[1, 2]) < 25 and np.abs(d[:, :2]).max() < 0.08:
                Ah = Ah2
                A = Ah.copy()
                A[:, 2] *= 2.0
        except cv2.error:
            pass
    wh = cv2.warpAffine(key.half, Ah, (HW, HH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REPLICATE)
    # exposure drifts between distant moments: equalise brightness before judging the match
    nz = ~zone_half
    off = float(np.median((cur.half.astype(np.int16) - wh)[nz][::5])) if nz.sum() > 500 else 0.0
    wh = np.clip(wh.astype(np.float32) + off, 0, 255).astype(np.uint8)
    fl = dis.calc(cur.half, wh, None)
    bad = V.flow_bad(cur.half, wh, fl)
    bad |= (np.abs(fl[:, :, 0]) > max_refine) | (np.abs(fl[:, :, 1]) > max_refine)
    fl, bad = extend_zone(fl, bad, zone_half)
    (mx, my), valid = V.to_full(fl, bad)
    fx = A[0, 0] * mx + A[0, 1] * my + A[0, 2]
    fy = A[1, 0] * mx + A[1, 1] * my + A[1, 2]
    valid &= (fx >= 1) & (fx <= W - 2) & (fy >= 1) & (fy <= H - 2)
    return fx, fy, valid


def nanmed(stack):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(stack, axis=0)


def chain_shot(src, lo, hi):
    """Camera motion of a shot, frame by frame: C[i] maps coordinates of frame `lo` to frame lo+i
    (similarity transforms fitted to the dense flow of consecutive repaired frames).
    bad[i] marks an unreliable link (i-1 -> i)."""
    n = hi - lo
    C = np.zeros((n, 3, 3), np.float64)
    C[:] = np.eye(3)
    bad = np.zeros(n, bool)
    gy, gx = np.mgrid[4:HH:8, 4:HW:8]
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)
    prev = None
    for i, rep in src.read(lo, hi):
        half = cv2.resize(cv2.GaussianBlur(rep[:, :, 0], (0, 0), 1.4), (HW, HH), interpolation=cv2.INTER_AREA)
        k = i - lo
        if prev is not None and k < n:
            fl, b = V.raw_flow(prev, half)
            ok = ~b[gy, gx].ravel()
            M = None
            if ok.sum() >= 150:
                p = pts[ok]
                q = p + fl[gy, gx].reshape(-1, 2)[ok]
                A, inl = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if A is not None and inl.sum() >= 0.4 * len(p):
                    M = np.array([[A[0, 0], A[0, 1], 2 * A[0, 2]], [A[1, 0], A[1, 1], 2 * A[1, 2]], [0, 0, 1]])
            if M is None:
                bad[k] = True
                M = np.eye(3)
            C[k] = M @ C[k - 1]
        prev = half
    return C, bad


def pick_local(lo, hi, stats, slot=25):
    """Least damaged frame of every second of the shot (for the motion-chain fallback)."""
    out = []
    for a in range(lo, hi, slot):
        cand = [(stats[i], i) for i in range(a, min(a + slot, hi)) if i in stats]
        if cand:
            out.append(min(cand))
    return [(i, d) for d, i in out]


class LocalKeys:
    """Clean-ish frames near the current one, loaded on demand."""

    def __init__(self, src, local, lo, C, bad):
        self.src = src
        self.idx = [i for i, _ in local]
        self.dmg = {i: d for i, d in local}
        self.lo = lo
        self.C = C
        self.badcum = np.cumsum(bad)
        self.cache = {}

    def get(self, i):
        if i not in self.cache:
            rep = next(self.src.read(i, i + 1), None)
            orig = next(V.read_frames(i, 1), None)
            if rep is None or orig is None:
                return None
            if len(self.cache) >= 48:
                far = max(self.cache, key=lambda j: abs(j - i))
                del self.cache[far]
            self.cache[i] = Fr(i, orig, rep[1], key=True, feats=False)
        return self.cache[i]

    def regs(self, cur):
        """Registrations of the cleanest frames within reach, through the motion chain."""
        t = cur.idx - self.lo
        if t < 0 or t >= len(self.C):
            return []
        cand = [i for i in self.idx if 3 <= abs(i - cur.idx) <= Q["chain_reach"]]
        cand.sort(key=lambda i: (round(self.dmg[i] / 0.02), abs(i - cur.idx)))   # cleanest first, then nearest
        Ct_inv = np.linalg.inv(self.C[t])
        out = []
        for i in cand:
            k = i - self.lo
            a, b = min(t, k), max(t, k)
            if self.badcum[b] - self.badcum[a] > 0:      # an unreliable link in between
                continue
            M = self.C[k] @ Ct_inv
            det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
            if not (0.5 < det < 2.0):
                continue
            key = self.get(i)
            if key is None:
                continue
            out.append((-abs(i - cur.idx), key, M[:2].astype(np.float32)))
            if len(out) >= Q["top_k"]:
                break
        return out


def plate_frame(cur, keys, want_debug=False, state=None, local=None):
    """Returns (output yuv, info dict). info["mode"]: 1 = feature registration to key frames of the
    whole shot, 2 = camera-motion chain to clean frames up to ~16 s away."""
    info = dict(plate=0.0, restored=0.0, keys=0, zone=cur.zone_area, mode=0, bars=0.0)
    if cur.zone is None or (not keys and local is None):
        return cur.rep, info
    zone_half = cv2.resize(cur.zone, (HW, HH), interpolation=cv2.INTER_NEAREST) > 0
    last = state.get("last") if state is not None else None
    can_carry = last is not None and 0 < cur.idx - last["idx"] <= Q["carry_reach"]
    if cur.zone_area > 0.8 and not can_carry:    # nothing undamaged left to register with
        return cur.rep, info
    recent = state is not None and cur.idx - state["full_at"] < 12
    if recent and state.get("mode") == "none" and state.get("fails", 0) >= 3 and not can_carry:
        return cur.rep, info                     # repeated searches a moment ago found nothing to register with
    rows = np.nonzero(cur.zone.any(axis=1))[0]
    r0, r1 = max(int(rows[0]) - 8, 0), min(int(rows[-1]) + 9, H)

    def match(cands):
        found = []
        for k in cands:
            if abs(k.idx - cur.idx) < 3:
                continue
            r = register(cur, k)
            if r is not None:
                found.append((r[1], k, r[0]))
        return found

    regs = []
    mode = "sift"
    skip_search = recent and state.get("mode") == "none" and state.get("fails", 0) >= 3
    if not (recent and state.get("mode") == "chain") and keys and cur.zone_area <= 0.8 and not skip_search:
        # features only from the undamaged part of the frame
        cur.features(((cur.zone == 0) * 255).astype(np.uint8))
        # consecutive frames see the same part of the scene: try the key frames that worked for the
        # previous frame first, and search the whole shot again only when needed (or every 12 frames)
        regs = None
        if recent and state.get("keys") and cur.idx - state["idx"] <= 3:
            regs = match(state["keys"])
            if len(regs) < max(Q["min_clean"] + 2, Q["top_k"] - 3):
                regs = None
        if regs is None:
            regs = match(keys)
            if state is not None:
                state["full_at"] = cur.idx
                state["fails"] = 0 if len(regs) >= Q["min_clean"] else state.get("fails", 0) + 1
        regs.sort(key=lambda x: -x[0])
        regs = regs[:Q["top_k"]]
    if len(regs) >= Q["min_clean"] and state is not None:
        state["last"] = dict(idx=cur.idx, half=cur.half, zone_half=zone_half, regs=regs)
    carried = False
    if len(regs) < Q["min_clean"] and can_carry:
        # too little of this frame is left to match it on its own, but a frame a moment ago was
        # matched: take over its registration, corrected by the camera motion since then
        regs = carry(cur, last, zone_half)
        carried = len(regs) >= Q["min_clean"]
    if len(regs) < Q["min_clean"] and local is not None:
        # no key frame of the shot matches by features (hand-held camera, featureless ground...):
        # follow the camera motion frame by frame to the cleanest frames within reach
        regs = local.regs(cur)
        mode = "chain"
    if state is not None:
        state["idx"] = cur.idx
        state["keys"] = [k for _, k, _ in regs] if mode == "sift" and not carried else state.get("keys", []) if carried else []
        state["mode"] = mode if len(regs) >= Q["min_clean"] else "none"
    info["keys"] = len(regs)
    if len(regs) < Q["min_clean"]:
        return cur.rep, info
    info["mode"] = 3 if carried else (1 if mode == "sift" else 2)
    max_ref = Q["max_refine"] if mode == "sift" else Q["max_refine_chain"]

    O = cur.orig[r0:r1].astype(np.float32)
    cint = cur.intact[r0:r1] > 0
    samples, clean = [], []
    for inl, k, A in regs:
        fx, fy, valid = refine(cur, k, A, zone_half, max_ref, ecc=(mode == "chain"))
        fx, fy, valid = fx[r0:r1], fy[r0:r1], valid[r0:r1]
        wv = cv2.remap(k.rep, fx, fy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        wi = cv2.remap(k.intact, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ok = valid & (wi > 0.99)                       # untouched in its own frame
        # exposure drift between distant moments: match brightness on surviving pixels
        both = ok & cint
        if both.sum() > 2000:
            wv[:, :, 0] += float(np.median((O[:, :, 0] - wv[:, :, 0])[both][::7]))
        samples.append(wv)
        clean.append(ok)
    st = np.stack(samples)                             # (n, h, W, 3) float32
    cl = np.stack(clean)
    n_clean = cl.sum(axis=0)
    st[~cl] = np.nan
    plate = nanmed(st)
    mad = nanmed(np.abs(st[:, :, :, 0] - plate[None, :, :, 0]))
    del st
    have = (n_clean >= Q["min_clean"]) & ~np.isnan(plate[:, :, 0])
    if have.sum() < 1000:
        return cur.rep, info
    plate = np.nan_to_num(plate, nan=0.0)
    mad = np.nan_to_num(mad, nan=1e3)
    conf = have & (mad < max(Q["mad_min"], Q["mad_k"] * float(np.median(mad[have]))))
    if conf.sum() < 1000:
        return cur.rep, info

    # --- compare the ORIGINAL frame with the plate ---
    Dy = O[:, :, 0] - plate[:, :, 0]
    Dc = np.abs(O[:, :, 1] - plate[:, :, 1]) + np.abs(O[:, :, 2] - plate[:, :, 2])
    zone = cur.zone[r0:r1] > 0
    ref = conf & ~zone if (conf & ~zone).sum() > 2000 else conf      # noise level from outside the damage
    sigma = 1.4826 * float(np.median(np.abs(Dy[ref])[::5]))
    t_y = min(max(Q["k_agree"] * sigma, Q["agree_lo"]), Q["agree_hi"])
    t_c = min(max(Q["k_chroma"] * float(np.median(Dc[ref][::5])), 18.0), 40.0)
    agree_px = conf & (np.abs(Dy) < t_y) & (Dc < t_c)
    cf = conf.astype(np.float32)
    frac = cv2.blur(agree_px.astype(np.float32), (31, 15)) / np.maximum(cv2.blur(cf, (31, 15)), 1e-3)
    # low-pass deviation measured on pixels that are not streak-shaped in the original
    cb, cd, cc, strong = V.candidates(cur.orig)
    cand = cv2.dilate(cb | cd, V.K_GROW)[r0:r1] > 0
    wn = (conf & ~cand).astype(np.float32)
    wsup = cv2.blur(wn, (31, 15))
    low = cv2.blur(Dy * wn, (31, 15)) / np.maximum(wsup, 1e-3)
    static = (frac > Q["frac_static"]) | ((wsup > Q["min_support"]) & (np.abs(low) < Q["lowpass_max"]))
    static &= conf & zone
    static = cv2.morphologyEx(static.astype(np.uint8), cv2.MORPH_OPEN, K_55) > 0
    if not static.any():
        return cur.rep, info
    # Inside the static area:
    #   agreeing original pixels are real -> kept;
    #   disagreeing pixels shaped like tape damage (horizontal streaks, bars, dots) -> plate;
    #   other disagreeing pixels -> plate only where the static scene is beyond doubt, otherwise
    #   they may be a detail of something that moves and the stage-1 result stays.
    sb = V.run_open((cv2.morphologyEx(Dy, cv2.MORPH_TOPHAT, V.K_V15) > 0.8 * t_y).astype(np.uint8), V.K_H7)
    sd = V.run_open((cv2.morphologyEx(Dy, cv2.MORPH_BLACKHAT, V.K_V15) > 0.8 * t_y).astype(np.uint8), V.K_H7)
    shape = cand | (cv2.dilate(sb | sd, V.K_GROW) > 0) | (cv2.dilate(cc, V.K_CGROW)[r0:r1] > 0)
    take_orig = static & agree_px
    # Only pixels that the local analysis (stage 1) ALSO judged damaged may come from the plate.
    # Pixels stage 1 left alone but which differ from the plate are something that moves: kept.
    # Blob-shaped disagreement is accepted as damage only in the core of the destruction and
    # only where the static scene around it is beyond doubt.
    core = cur.core[r0:r1]
    take_plate = static & ~agree_px & ~cint & (shape | (core & (frac > Q["frac_sure"])))
    # Thick dropout bars (many lines high): too big to count as "streak-shaped", too big for the
    # neighbourhood test above, and stage 1 could not confirm them because the frames next to this
    # one are damaged at the same place. They have a signature of their own: clipped, colourless
    # white, long along the line, only a limited number of lines high, far brighter than the scene.
    white = (O[:, :, 0] >= Q["bar_white"]) & \
            ((np.abs(O[:, :, 1] - 128.0) + np.abs(O[:, :, 2] - 128.0)) < Q["bar_chroma"])
    # thin streaks (handled above) are opened away, so that they do not tie separate bars to
    # each other or to a really white object; each remaining white blob is then judged as a whole
    thick = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN, K_BAR_CORE)
    bar = np.zeros(zone.shape, bool)
    if thick.any():
        n_cc, lab, cst, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
        okc = conf & zone & (Dy > Q["bar_dev"])
        # what surrounds a blob must be settled background: pixels that agree with the plate
        settled = (take_orig | take_plate | agree_px).astype(np.uint8)
        for c in range(1, n_cc):
            bx, by, bw, bh, area = cst[c]
            if area < 40:
                continue
            m = lab[by:by + bh, bx:bx + bw] == c
            okf = float(okc[by:by + bh, bx:bx + bw][m].mean())
            # ring of 6 px around the blob
            y0, y1, x0, x1 = max(0, by - 6), min(zone.shape[0], by + bh + 6), max(0, bx - 6), min(W, bx + bw + 6)
            mm = np.zeros((y1 - y0, x1 - x0), np.uint8)
            mm[by - y0:by - y0 + bh, bx - x0:bx - x0 + bw] = m
            ring = (cv2.dilate(mm, K_BAR_RING) > 0) & (mm == 0) & ~(white[y0:y1, x0:x1])
            ringf = float(settled[y0:y1, x0:x1][ring].mean()) if ring.sum() >= 20 else 0.0
            good = (bh < Q["bar_rows"] and bw >= Q["bar_run"] and area >= Q["bar_fill"] * bw * bh
                    and okf >= Q["bar_ok"] and ringf >= Q["bar_ring"])
            if BAR_DEBUG is not None:
                BAR_DEBUG.append((int(bx), int(by + r0), int(bw), int(bh), int(area), round(okf, 2), round(ringf, 2), bool(good)))
            if good:
                bar[by:by + bh, bx:bx + bw] |= m
        if bar.any():
            # with their soft rim, as far as it is still brighter than the plate
            bar = (cv2.dilate(bar.astype(np.uint8), K_BAR_RIM) > 0) & conf & zone & ~agree_px & (Dy > 0)
            take_plate |= bar
    sel = static | bar
    base = cur.rep[r0:r1].astype(np.float32)
    comp = np.where(take_orig[:, :, None], O, np.where(take_plate[:, :, None], plate, base))
    alpha = cv2.GaussianBlur(sel.astype(np.float32), (7, 7), 0)
    alpha = np.where(sel, 1.0, alpha) * (conf & zone)
    out = cur.rep.copy()
    out[r0:r1] = np.clip(base * (1 - alpha[:, :, None]) + comp * alpha[:, :, None] + 0.5, 0, 255).astype(np.uint8)
    info["plate"] = float(take_plate.sum()) / (W * H)
    info["restored"] = float((take_orig & ~cint).sum()) / (W * H)
    info["bars"] = float(bar.sum()) / (W * H)
    if want_debug:
        full = np.zeros((H, W, 3), np.uint8)
        full[r0:r1] = np.clip(plate + 0.5, 0, 255).astype(np.uint8)
        full[r0:r1][~have] = (16, 128, 128)
        cls = np.zeros((H, W), np.uint8)                 # 1 plate, 2 original kept, 3 zone but not static
        sub = cls[r0:r1]
        sub[zone] = 3
        sub[take_plate] = 1
        sub[take_orig] = 2
        return out, info, full, cls
    return out, info


def load_keys(src, lo, hi, stats):
    """Read the key frames of shot [lo, hi) (stage-1 output + original, for the untouched mask)."""
    keys = []
    for i in pick_keys(lo, hi, stats):
        rep = next(src.read(i, i + 1), None)
        orig = next(V.read_frames(i, 1), None)
        if rep is None or orig is None:
            continue
        keys.append(Fr(i, orig, rep[1], key=True))
    return keys


def plate_range(src, a, b, lo, hi, stats, keys=None, local=None):
    """Yield (idx, yuv, info) for frames a..b-1."""
    if keys is None:
        keys = load_keys(src, lo, hi, stats)
    orig_it = V.read_frames(a, b - a)
    rep_it = src.read(a, b)
    state = {"idx": -100, "keys": [], "full_at": -100, "mode": "sift"}
    for t in range(a, b):
        item = next(rep_it, None)
        o = next(orig_it, None)
        if item is None or o is None or item[0] != t:
            raise RuntimeError(f"missing frame {t}")
        cur = Fr(t, o, item[1])
        out, info = plate_frame(cur, keys, state=state, local=local)
        yield t, out, info
    orig_it.close()
    rep_it.close()
