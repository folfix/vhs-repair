"""Stage 3: crop the blanking lines, upscale (1440x1080 unless project.json says otherwise), light sharpening,
encode H.264 and add the original sound cut to the same frame ranges.

  finalize.py --src DIR --out FILE [--no-audio] [--sharpen cas=0.35] [--crf 16] [--preset slow]
"""
import os, sys, argparse, subprocess
import vhsconfig as C
import vhsfix as V
import vhsdenoise as DN
from run_repair import KEEP, WORK

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=os.path.join(WORK, "denoised"))
ap.add_argument("--out", default=C.OUTPUT)
ap.add_argument("--no-audio", action="store_true")
ap.add_argument("--force", action="store_true", help="skip the completeness check (tests)")
ap.add_argument("--sharpen", default="cas=0.35")
ap.add_argument("--crf", default="16")
ap.add_argument("--preset", default="slow")
a = ap.parse_args()

chunks, why = DN.film_chunks(a.src, KEEP, check=not a.no_audio and not a.force)
if why:
    sys.exit(why)
lst = DN.concat_list(a.src, chunks)

total = sum(cb - ca for ca, cb, _ in chunks)
cl, ct, cr, cb_ = C.CROP
# An HD-sized film is taken for BT.709 by players, whatever its tags say. A capture that stores
# SD colour (BT.601) is therefore converted while it is enlarged; one that already is BT.709 is
# only resized, its values untouched.
space = C.COLOR.get("space")
sd = space in ("bt470bg", "smpte170m")
hd = C.OUT_SIZE[1] >= 720
m_in = {"bt470bg": "470bg", "smpte170m": "170m"}.get(space, "709")
m_out = "709" if (sd and hd) or not sd else m_in
vf = (f"crop={V.W - cl - cr}:{V.H - ct - cb_}:{cl}:{ct},format=yuv444p16le,"
      f"zscale=w={C.OUT_SIZE[0]}:h={C.OUT_SIZE[1]}:filter=spline36:matrixin={m_in}:matrix={m_out}:rangein=limited:range=limited,"
      + (a.sharpen + "," if a.sharpen and a.sharpen != "none" else "") +
      "zscale=dither=error_diffusion,format=yuv420p,setsar=1")
# zscale hands on "unspecified", so the tags are set on the frames here and must match the output
# options below (a mismatch would make ffmpeg convert the values once more).
if sd and hd:
    tag = {"range": "tv", "colorspace": "bt709", "color_primaries": "bt709", "color_trc": "bt709"}
else:
    tag = {"range": C.COLOR.get("range", "tv"), "colorspace": C.COLOR.get("space"),
           "color_primaries": C.COLOR.get("primaries"), "color_trc": C.COLOR.get("trc")}
tag = {k: v for k, v in tag.items() if v}
vf += ",setparams=" + ":".join(f"{k}={v}" for k, v in tag.items())
out_color = [x for k, opt in (("range", "-color_range"), ("colorspace", "-colorspace"), ("color_primaries", "-color_primaries"),
                              ("color_trc", "-color_trc")) if k in tag for x in (opt, tag[k])]
cmd = [V.FF, "-hide_banner", "-loglevel", "warning", "-stats", "-y", "-f", "concat", "-safe", "0", "-r", V.FPS_STR, "-i", lst]
if not a.no_audio:
    cmd += ["-i", V.SRC]
    fc = f"[0:v]{vf}[v];" + DN.audio_graph(KEEP)
    cmd += ["-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-c:a", "aac", "-b:a", "256k"]
else:
    cmd += ["-vf", vf, "-an"]
cmd += ["-c:v", "libx264", "-preset", a.preset, "-crf", a.crf, "-profile:v", "high", "-g", str(2 * round(V.FPS))] + out_color + [
        "-movflags", "+faststart", "-frames:v", str(total), a.out]
print(f"{len(chunks)} chunks, {total} frames -> {a.out}", flush=True)
rc = subprocess.call(cmd)
print("ffmpeg exit code", rc, flush=True)
sys.exit(rc)
