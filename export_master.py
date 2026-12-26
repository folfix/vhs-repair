"""Hand the repaired film over to another tool (an editor, VapourBox, Hybrid, ...) without losing anything.

  export_master.py [--stage denoised|plated|repaired] [--out FILE.mkv] [--no-audio]

The chunks of the chosen stage are joined WITHOUT re-encoding: lossless FFV1, YUV 4:4:4, the size,
frame rate and colour tags of the capture, no crop, no scaling, no sharpening. The original sound is
cut to the kept frame ranges and stored losslessly (FLAC). Use this instead of the finished H.264 film
when more processing follows, so the picture is not denoised, sharpened and compressed twice.

  --stage plated     repaired only (stage 1 + scene plate); let the other tool do the denoising
  --stage denoised   repaired and denoised (default); switch the other tool's noise reduction off
"""
import os, sys, argparse, subprocess
import vhsconfig as C
import vhsfix as V
import vhsdenoise as DN

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="denoised", help="stage folder of the project: denoised, plated or repaired")
ap.add_argument("--src", help="folder with the chunks (overrides --stage)")
ap.add_argument("--out", help="output file (.mkv); default: next to the film, '<name> - master <stage>.mkv'")
ap.add_argument("--no-audio", action="store_true")
ap.add_argument("--force", action="store_true", help="skip the completeness check (tests)")
a = ap.parse_args()

src = a.src or C.path(a.stage)
out = a.out or os.path.splitext(C.OUTPUT)[0] + f" - master {os.path.basename(os.path.normpath(src))}.mkv"
chunks, why = DN.film_chunks(src, C.KEEP, check=not a.force)
if why:
    sys.exit(why)
lst = DN.concat_list(src, chunks)
total = sum(cb - ca for ca, cb, _ in chunks)

# The video packets are copied as they are; the chunk files already carry the colour tags of the
# capture (see vhsfix.chunk_writer), and a stream copy hands them on unchanged.
cmd = [V.FF, "-hide_banner", "-loglevel", "warning", "-stats", "-y", "-f", "concat", "-safe", "0", "-i", lst]
if not a.no_audio:
    cmd += ["-i", V.SRC, "-filter_complex", DN.audio_graph(C.KEEP), "-map", "0:v", "-map", "[a]", "-c:a", "flac"]
else:
    cmd += ["-map", "0:v", "-an"]
cmd += ["-c:v", "copy", out]
print(f"{len(chunks)} chunks, {total} frames -> {out}", flush=True)
rc = subprocess.call(cmd)
print("ffmpeg exit code", rc, flush=True)
sys.exit(rc)
