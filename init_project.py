"""Create a project: a working folder with project.json for one tape capture.

  init_project.py --work DIR --source CAPTURE.mp4 [--extra OTHER.mp4 ...] [--keep 77-392,757-68288]
                  [--output FILE] [--ffmpeg PATH] [--crop L,T,R,B] [--size 1440x1080]

The capture is only measured here (size, frame rate, length); nothing is processed yet.
Edit project.json afterwards if you want to change anything - above all "keep", the frame
ranges [first, last + 1) of the capture that should end up in the film.
"""
import os, sys, json, shutil, argparse, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True, help="project folder (created if missing)")
ap.add_argument("--source", required=True, help="the main capture")
ap.add_argument("--extra", nargs="*", default=[], help="further captures of the same tape")
ap.add_argument("--keep", default="", help="frame ranges to keep, e.g. 77-392,757-68288 (default: all)")
ap.add_argument("--output", default="")
ap.add_argument("--ffmpeg", default="ffmpeg")
ap.add_argument("--crop", default="3,2,3,2", help="blanking to cut off: left,top,right,bottom")
ap.add_argument("--size", default="1440x1080", help="size of the final film")
a = ap.parse_args()

ff = shutil.which(a.ffmpeg) or (a.ffmpeg if os.path.exists(a.ffmpeg) else None)
if not ff:
    sys.exit("ffmpeg not found - pass --ffmpeg PATH")
probe = os.path.join(os.path.dirname(ff), "ffprobe" + os.path.splitext(ff)[1])
probe = probe if os.path.exists(probe) else shutil.which("ffprobe")
if not probe:
    sys.exit("ffprobe not found next to ffmpeg")
if not os.path.exists(a.source):
    sys.exit("no such file: " + a.source)
out = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                      "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_packets,field_order,color_range,color_space,"
                      "color_transfer,color_primaries", "-of", "json",
                      a.source], capture_output=True, text=True).stdout
st = json.loads(out)["streams"][0]
num, den = (int(x) for x in st["r_frame_rate"].split("/"))
frames = int(st["nb_read_packets"])
if st["r_frame_rate"] != st["avg_frame_rate"]:
    print(f"! frame rate is not constant ({st['r_frame_rate']} vs {st['avg_frame_rate']}): frame numbers may be unreliable")
if st.get("field_order", "progressive") not in ("progressive", "unknown"):
    print(f"! the capture is interlaced ({st['field_order']}): deinterlace it first, the stages expect whole frames")

known = lambda v: v if v and v not in ("unknown", "unspecified") else None
color = {k: known(st.get(f)) for k, f in (("range", "color_range"), ("space", "color_space"),
                                          ("primaries", "color_primaries"), ("trc", "color_transfer"))}
color = {k: v for k, v in color.items() if v}
keep = [[int(x) for x in r.split("-")] for r in a.keep.split(",")] if a.keep else [[0, frames]]
cfg = dict(source=os.path.abspath(a.source), extra_sources=[os.path.abspath(e) for e in a.extra], keep=keep,
           output=os.path.abspath(a.output) if a.output else os.path.splitext(os.path.abspath(a.source))[0] + " - repaired.mp4",
           ffmpeg=ff, crop=[int(x) for x in a.crop.split(",")], output_size=[int(x) for x in a.size.lower().split("x")],
           width=int(st["width"]), height=int(st["height"]), fps=[num, den], frames=frames, color=color)
os.makedirs(a.work, exist_ok=True)
p = os.path.join(a.work, "project.json")
with open(p, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
print(f"{cfg['width']}x{cfg['height']}, {num}/{den} fps, {frames} frames ({frames * den / num / 60:.1f} min)")
print("written", p)
print(f"next:  set VHS_WORK={os.path.abspath(a.work)}  and run  run_all.py")
