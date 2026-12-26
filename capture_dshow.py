"""Capture a tape straight from a DirectShow device (Windows): every frame the device delivers is written
exactly once, lossless, with the sound next to it.

  capture_dshow.py --list
  capture_dshow.py --video "USB Video" --audio "Microphone (USB Audio)" --out tape.mkv [--minutes 50]
                   [--size 720x576] [--fps 25] [--pixel-format yuyv422]

Why not record with a streaming / screen-recording program: it draws the device's picture on its own
clock. Whenever the two clocks sit close to each other it shows one device frame twice and skips the
next - seen on a real capture as 8 seconds out of every 40 in which every other frame was a repeat
(10 % of the tape's frames lost), and any deinterlacing filter it applies to an already progressive
picture only softens it. ffmpeg takes the frames as the device hands them over.

The capture is written as FFV1 (lossless, the device's own pixel format, no scaling, no colour
conversion) with uncompressed sound. Afterwards the frames are numbered evenly (frame n at n / fps)
without re-encoding, because the later stages address frames by number; the time stamps the device
gave are kept in <out>.times.txt so irregularities can be looked up.

The recording ends after --minutes (by the clock on the wall, so picture and sound cover exactly the
same stretch of time), or as soon as a file <out>.stop appears, or with the key q in the window.

A tape deck rarely runs at exactly the nominal speed: over the same time the device may deliver a
little more or fewer frames than fps * seconds. Played at the nominal frame rate the picture then
lasts slightly longer or shorter than the sound. The ratio is measured and written to
<out>.capture.json ("audio_stretch"); init_project.py picks it up and the final stages resample
the sound by it, which also puts back the pitch the tape was recorded with.

About 15-20 GB per hour for PAL.
"""
import os, sys, json, time, argparse, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--list", action="store_true", help="list the capture devices and exit")
ap.add_argument("--video")
ap.add_argument("--audio")
ap.add_argument("--out")
ap.add_argument("--minutes", type=float, default=0, help="stop by itself after this long (0 = until q is pressed)")
ap.add_argument("--size", default="720x576")
ap.add_argument("--fps", default="25")
ap.add_argument("--pixel-format", default="yuyv422")
ap.add_argument("--ffmpeg", default="ffmpeg")
a = ap.parse_args()

if a.list:
    r = subprocess.run([a.ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in r.stderr.splitlines():
        if '"' in line and "Alternative name" not in line:
            print(line.split("]", 1)[-1].strip())
    sys.exit(0)
if not (a.video and a.out):
    ap.error("--video and --out are needed (see --list for the device names)")

raw = os.path.splitext(a.out)[0] + ".device-times.mkv"
dev = f"video={a.video}" + (f":audio={a.audio}" if a.audio else "")
cmd = [a.ffmpeg, "-hide_banner", "-y", "-f", "dshow", "-rtbufsize", "512M", "-video_size", a.size,
       "-framerate", a.fps, "-pixel_format", a.pixel_format, "-i", dev]
# passthrough: no frame is repeated or dropped to fit a clock
cmd += ["-fps_mode", "passthrough", "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "4"]
if a.audio:
    cmd += ["-c:a", "pcm_s16le"]
cmd += [raw]
stop_file = a.out + ".stop"
if os.path.exists(stop_file):
    os.remove(stop_file)
print(f"capturing - ends after {a.minutes:g} min" if a.minutes > 0 else "capturing", f"or when the file {stop_file} appears\n", flush=True)
# the capture must never wait for the processor: run it above everything else that is going on
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, creationflags=getattr(subprocess, "HIGH_PRIORITY_CLASS", 0))
t0 = time.time()
while proc.poll() is None:
    time.sleep(0.5)
    if os.path.exists(stop_file) or (a.minutes > 0 and time.time() - t0 >= a.minutes * 60):
        try:
            proc.stdin.write(b"q")
            proc.stdin.flush()
        except OSError:
            pass
        break
rc = proc.wait()
if os.path.exists(stop_file):
    os.remove(stop_file)
if rc != 0 or not os.path.exists(raw):
    sys.exit(f"capture failed (ffmpeg exit code {rc}); is the device in use by another program?")

# what the device's time stamps looked like
probe = os.path.join(os.path.dirname(a.ffmpeg), "ffprobe") if os.path.dirname(a.ffmpeg) else "ffprobe"
r = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", raw],
                   capture_output=True, text=True)
ts = [float(x) for x in r.stdout.split() if x.strip()]
with open(os.path.splitext(a.out)[0] + ".times.txt", "w") as f:
    f.write("\n".join(f"{t:.4f}" for t in ts))
fps = float(a.fps)
if len(ts) > 2:
    gaps = [b - c for b, c in zip(ts[1:], ts[:-1])]
    late = sum(1 for g in gaps if g > 1.6 / fps)
    print(f"\n{len(ts)} frames in {ts[-1] - ts[0]:.1f} s ({(len(ts) - 1) / max(ts[-1] - ts[0], 1e-9):.4f} per second); "
          f"gaps longer than 1.6 frame periods: {late}" + (" - the device or the computer lost frames there" if late else ""))

# how long the sound is, compared with the picture at the nominal frame rate
info = dict(frames=len(ts), fps=a.fps)
if a.audio:
    r = subprocess.run([probe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate:packet=pts_time,duration_time",
                        "-of", "json", raw], capture_output=True, text=True)
    j = json.loads(r.stdout)
    pk = [p for p in j.get("packets", []) if "pts_time" in p]
    if pk and len(ts) > 1:
        audio = float(pk[-1]["pts_time"]) + float(pk[-1].get("duration_time", 0)) - float(pk[0]["pts_time"])
        video = len(ts) / fps
        info.update(audio_seconds=round(audio, 4), video_seconds=round(video, 4), audio_stretch=round(video / audio, 6),
                    audio_rate=int(j["streams"][0]["sample_rate"]), audio_first=round(float(pk[0]["pts_time"]) - ts[0], 4))
        print(f"sound {audio:.2f} s, picture {video:.2f} s at {a.fps} fps -> the sound has to be stretched by {video / audio:.6f}")
with open(a.out + ".capture.json", "w") as f:
    json.dump(info, f, indent=1)

# number the frames evenly, without re-encoding
num, den = (a.fps.split("/") + ["1"])[:2] if "/" in a.fps else (a.fps, "1")
setts = f"setts=ts=N*{den}/({num}*TB)"
cmd = [a.ffmpeg, "-hide_banner", "-loglevel", "warning", "-y", "-i", raw, "-map", "0", "-c", "copy", "-bsf:v", setts, a.out]
rc = subprocess.call(cmd)
if rc == 0:
    os.remove(raw)
    print("written", a.out)
else:
    print(f"could not renumber the frames (ffmpeg exit code {rc}); the capture itself is in {raw}")
sys.exit(rc)
