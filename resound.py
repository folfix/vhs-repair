"""Give the finished film a new soundtrack from the capture without encoding the picture again -
after audio_offset, audio_stretch or audio_channel in project.json have changed (lip sync a few
frames off, a mono tape that plays from one speaker).

  resound.py [--film FILE]

The picture stream is copied as it is; only the sound is cut, fitted and encoded anew.
"""
import os, sys, argparse, subprocess
import vhsconfig as C
import vhsfix as V
import vhsdenoise as DN

ap = argparse.ArgumentParser()
ap.add_argument("--film", default=C.OUTPUT)
a = ap.parse_args()
if not os.path.exists(a.film):
    sys.exit("no such film: " + a.film)
root, ext = os.path.splitext(a.film)
tmp = root + ".resound" + ext
cmd = [V.FF, "-hide_banner", "-loglevel", "warning", "-y", "-i", a.film, "-i", V.SRC,
       "-filter_complex", DN.audio_graph(C.KEEP), "-map", "0:v:0", "-map", "[a]", "-c:v", "copy",
       "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", tmp]
rc = subprocess.call(cmd)
if rc != 0:
    if os.path.exists(tmp):
        os.remove(tmp)
    sys.exit(rc)
os.replace(tmp, a.film)
print("new soundtrack in", a.film)
