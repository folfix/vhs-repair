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

chunks = DN.Repaired(a.src).chunks
if not chunks:
    sys.exit("no chunks in " + a.src)
if not a.no_audio and not a.force:
    # the full film must be contiguous over the kept ranges
    exp = [k for k in KEEP]
    pos = exp[0][0]
    ei = 0
    for ca, cb, _ in chunks:
        if ca != pos:
            if ei + 1 < len(exp) and pos == exp[ei][1] and ca == exp[ei + 1][0]:
                ei += 1
            else:
                sys.exit(f"gap in chunks: expected frame {pos}, got chunk starting at {ca}")
        pos = cb
    if pos != exp[-1][1]:
        sys.exit(f"chunks end at {pos}, expected {exp[-1][1]}")

lst = os.path.join(a.src, "concat.txt")
with open(lst, "w", encoding="utf-8") as f:
    f.write("ffconcat version 1.0\n")
    for ca, cb, p in chunks:
        f.write(f"file '{os.path.basename(p)}'\nduration {(cb - ca) / V.FPS:.6f}\n")

total = sum(cb - ca for ca, cb, _ in chunks)
cl, ct, cr, cb_ = C.CROP
vf = (f"crop={V.W - cl - cr}:{V.H - ct - cb_}:{cl}:{ct},format=yuv444p16le,"
      f"zscale=w={C.OUT_SIZE[0]}:h={C.OUT_SIZE[1]}:filter=spline36:matrixin=709:matrix=709:rangein=limited:range=limited,"
      + (a.sharpen + "," if a.sharpen and a.sharpen != "none" else "") +
      "zscale=dither=error_diffusion,format=yuv420p,setsar=1")
# The pixel values are only resized, never re-matrixed (matrixin = matrix above). The film is
# tagged like the source; zscale hands on "unspecified", so the tags are set on the frames here
# and must match the output options below (a mismatch would make ffmpeg convert the values).
tag = {"range": C.COLOR.get("range", "tv"), "colorspace": C.COLOR.get("space"),
       "color_primaries": C.COLOR.get("primaries"), "color_trc": C.COLOR.get("trc")}
vf += ",setparams=" + ":".join(f"{k}={v}" for k, v in tag.items() if v)
cmd = [V.FF, "-hide_banner", "-loglevel", "warning", "-stats", "-y", "-f", "concat", "-safe", "0", "-r", V.FPS_STR, "-i", lst]
if not a.no_audio:
    cmd += ["-i", V.SRC]
    parts = []
    for i, (s, e) in enumerate(KEEP):
        d = (e - s) / V.FPS
        parts.append(f"[1:a]atrim={s / V.FPS:.3f}:{e / V.FPS:.3f},asetpts=PTS-STARTPTS,"
                     f"afade=t=in:st=0:d=0.02,afade=t=out:st={d - 0.02:.3f}:d=0.02[a{i}]")
    fc = f"[0:v]{vf}[v];" + ";".join(parts) + ";" + "".join(f"[a{i}]" for i in range(len(KEEP))) + \
         f"concat=n={len(KEEP)}:v=0:a=1[a]"
    cmd += ["-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-c:a", "aac", "-b:a", "256k"]
else:
    cmd += ["-vf", vf, "-an"]
cmd += ["-c:v", "libx264", "-preset", a.preset, "-crf", a.crf, "-profile:v", "high", "-g", str(2 * round(V.FPS))] + V.COLOR_ARGS + [
        "-movflags", "+faststart", "-frames:v", str(total), a.out]
print(f"{len(chunks)} chunks, {total} frames -> {a.out}", flush=True)
rc = subprocess.call(cmd)
print("ffmpeg exit code", rc, flush=True)
sys.exit(rc)
