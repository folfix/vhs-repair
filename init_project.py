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

# what the extra captures are like: one made another way may differ in size or colour coding
info = []
for e in cfg["extra_sources"]:
    if not os.path.exists(e):
        sys.exit("no such file: " + e)
    o = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,color_space", "-of", "json", e],
                       capture_output=True, text=True).stdout
    es = json.loads(o)["streams"][0]
    info.append(dict(path=e, width=int(es["width"]), height=int(es["height"]), space=known(es.get("color_space"))))
    if (info[-1]["width"], info[-1]["height"], info[-1]["space"]) != (cfg["width"], cfg["height"], color.get("space")):
        print(f"  {os.path.basename(e)}: {es['width']}x{es['height']} {info[-1]['space']} - will be brought to the main capture's size and colour coding")
if info:
    cfg["extra_info"] = info

# the sound: its sample rate, and how much it has to be stretched to fit the frames (capture_dshow.py measures that)
o = subprocess.run([probe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate", "-of", "json", a.source],
                   capture_output=True, text=True).stdout
au = json.loads(o or "{}").get("streams") or []
if au:
    cfg["audio_rate"] = int(au[0]["sample_rate"])
    # a mono tape played into a stereo capture card often arrives in one channel only
    import re
    o = subprocess.run([ff, "-hide_banner", "-nostats", "-i", a.source, "-vn", "-af",
                        "astats=measure_overall=none:measure_perchannel=RMS_level", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
    lv = [float(v) if v not in ("-inf", "nan") else -200.0 for v in re.findall(r"RMS level dB:\s*(-?inf|nan|-?[\d.]+)", o)]
    if len(lv) == 2 and abs(lv[0] - lv[1]) >= 30:
        cfg["audio_channel"] = "left" if lv[0] > lv[1] else "right"
        print(f"  sound is in the {cfg['audio_channel']} channel only ({lv[0]:.0f} / {lv[1]:.0f} dB): it will be put on both speakers")
side = a.source + ".capture.json"
if os.path.exists(side):
    cap = json.load(open(side))
    if cap.get("audio_stretch"):
        cfg["audio_stretch"] = cap["audio_stretch"]
        print(f"  sound will be stretched by {cap['audio_stretch']} (measured at capture; audio_align.py can refine it)")
os.makedirs(a.work, exist_ok=True)
p = os.path.join(a.work, "project.json")
with open(p, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
print(f"{cfg['width']}x{cfg['height']}, {num}/{den} fps, {frames} frames ({frames * den / num / 60:.1f} min)")
print("written", p)
print(f"next:  set VHS_WORK={os.path.abspath(a.work)}  and run  run_all.py")
