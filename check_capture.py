"""Look a fresh capture over before hours of processing are spent on it.

  check_capture.py            (in a project: VHS_WORK or the current folder, see init_project.py)

Reports
  * frames the capture merely repeats (the capture program had no new frame from the device);
    a few at a damaged spot of the tape are normal, thousands mean the capture is not usable
    as the main one,
  * gaps in the device's time stamps, when capture_dshow.py left them next to the capture,
  * how loud the sound is - a capture without sound looks fine until someone plays it,
  * the stretches that hold a picture (what find_content.py would propose as "keep"),
  * blank lines and columns at the edges (a proposal for "crop").

Exit code 1 when something looks wrong enough to capture again.
"""
import os, sys, re, subprocess
import numpy as np
import vhsconfig as C
import vhsfix as V
import vhssync as SY

if __name__ == "__main__":
    cache = C.path("analysis")
    fps = float(V.FPS)
    bad = False
    th = SY.thumbnails(C.SOURCE, cache)
    _, pic = SY.unit(th)
    rep = SY.repeats(C.SOURCE, cache)[:len(pic)]
    n = len(th)
    print(f"{os.path.basename(C.SOURCE)}: {n} frames = {n / fps / 60:.1f} min, {C.W}x{C.H}, colour {C.COLOR.get('space', 'untagged')}")

    r = np.nonzero(rep & pic)[0]
    share = len(r) / max(1, int(pic.sum()))
    groups = []
    for t in r:
        if groups and t - groups[-1][1] <= 3:
            groups[-1][1] = int(t)
        else:
            groups.append([int(t), int(t)])
    print(f"repeated frames where there is a picture: {len(r)} ({share * 100:.2f} %) in {len(groups)} place(s)"
          + (": " + ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in groups[:10]) + (" ..." if len(groups) > 10 else "") if groups else ""))
    if share > 0.005:
        print("  ! too many: the capture program repeats frames (and loses the real ones) - capture again another way")
        bad = True

    times = os.path.splitext(C.SOURCE)[0] + ".times.txt"
    if os.path.exists(times):
        ts = np.loadtxt(times)
        gaps = np.diff(ts)
        late = int((gaps > 1.6 / fps).sum())
        print(f"device time stamps: {len(ts)} frames, gaps longer than 1.6 frame periods: {late}")
        if late:
            print("  ! frames were lost while capturing (computer busy, USB trouble)")
            bad = bad or late > 5

    p = subprocess.run([V.FF, "-hide_banner", "-nostats", "-i", C.SOURCE, "-vn", "-af", "volumedetect", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    mean = re.search(r"mean_volume:\s*(-?[\d.]+) dB", p.stderr)
    peak = re.search(r"max_volume:\s*(-?[\d.]+) dB", p.stderr)
    if mean:
        print(f"sound: mean {mean.group(1)} dB, peak {peak.group(1) if peak else '?'} dB")
        if float(mean.group(1)) < -55:
            print("  ! next to silent - wrong sound input, a muted source or a loose cable")
            bad = True
        import vhsdenoise as DN
        lv = DN.channel_levels(C.SOURCE)
        if len(lv) == 2:
            print(f"       channels: left {lv[0]:.1f} dB, right {lv[1]:.1f} dB")
            one = DN.lone_channel(lv)
            if one and C.AUDIO_CHANNEL != one:
                print(f'  ! the sound is in the {one} channel only: set "audio_channel": "{one}" in project.json, '
                      f"or the film plays from one speaker")
    else:
        print("sound: none in the file")
        bad = True

    idx = np.nonzero(pic)[0]
    if not idx.size:
        sys.exit("no picture in the capture at all")
    runs, s, q = [], int(idx[0]), int(idx[0])
    for t in idx[1:]:
        t = int(t)
        if t - q > 2 * fps:
            runs.append((s, q + 1))
            s = t
        q = t
    runs.append((s, q + 1))
    runs = [x for x in runs if x[1] - x[0] >= 2 * fps]
    tm = lambda k: f"{int(k / fps // 60)}:{k / fps % 60:04.1f}"
    print("picture in:")
    for s, e in runs:
        print(f"  frames {s:7d} - {e:7d}   {tm(s)} - {tm(e)}   ({(e - s) / fps / 60:.1f} min)")

    longest = max(runs, key=lambda x: x[1] - x[0])
    ys = []
    for t in np.linspace(longest[0] + 50, longest[1] - 50, 12).astype(int):
        f = next(V.read_frames(int(t), 1, raw=True), None)
        if f is not None:
            ys.append(f[:, :, 0].astype(np.float32))
    if ys:
        y = np.mean(ys, 0)
        inner = float(y[40:-40, 40:-40].mean())
        blank = lambda v: v < 0.55 * inner
        def count(vals):
            k = 0
            for v in vals:
                if not blank(v):
                    break
                k += 1
            return k
        l, r_ = count(y[40:-40].mean(0)), count(y[40:-40].mean(0)[::-1])
        t_, b = count(y[:, 40:-40].mean(1)), count(y[:, 40:-40].mean(1)[::-1])
        even = lambda v: v + (v & 1)
        print(f"blank at the edges: left {l}, top {t_}, right {r_}, bottom {b} -> crop {[max(2, even(l)), max(2, even(t_)), max(2, even(r_)), max(2, even(b))]}"
              f"  (project.json has {list(C.CROP)})")
    sys.exit(1 if bad else 0)
