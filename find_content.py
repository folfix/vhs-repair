"""Where on the capture is there a picture at all? Proposes the frame ranges to keep.

  find_content.py [--write] [--min-seconds 2] [--bridge-seconds 2]

A capture starts before the tape plays and runs on after it has ended: black, a blank blue screen
or plain noise bars. Those frames carry no picture detail, which a tiny thumbnail of every frame
shows (the same cached thumbnails the alignment of several captures uses). Stretches with a
picture are listed as [first frame, last frame + 1) with their times; --write puts them into
project.json as "keep".

What it cannot know is which parts of the tape belong to the film - a fragment of a television
programme recorded over the middle is a picture too. Look at the list (and the scene cuts from
find_cuts.py), then edit "keep" by hand where needed.
"""
import os, sys, json, argparse
import numpy as np
import vhsconfig as C
import vhsfix as V
import vhssync as SY

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-seconds", type=float, default=2.0, help="shorter stretches of picture are ignored")
    ap.add_argument("--bridge-seconds", type=float, default=2.0, help="shorter gaps inside the picture are bridged")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    th = SY.thumbnails(C.SOURCE, C.path("analysis"))
    _, pic = SY.unit(th)
    fps = float(V.FPS)
    idx = np.nonzero(pic)[0]
    if not idx.size:
        sys.exit("no picture found in the capture")
    runs, s, p = [], int(idx[0]), int(idx[0])
    for t in idx[1:]:
        t = int(t)
        if t - p > a.bridge_seconds * fps:
            runs.append([s, p + 1])
            s = t
        p = t
    runs.append([s, p + 1])
    runs = [r for r in runs if r[1] - r[0] >= a.min_seconds * fps]
    tm = lambda n: f"{int(n / fps // 60):d}:{n / fps % 60:05.2f}"
    print(f"{len(th)} frames in the capture, picture in {int(pic.sum())}")
    for s, e in runs:
        print(f"  frames {s:7d} - {e:7d}   {tm(s)} - {tm(e)}   ({(e - s) / fps / 60:.2f} min)")
    print(f"total {sum(e - s for s, e in runs)} frames = {sum(e - s for s, e in runs) / fps / 60:.2f} min")
    if a.write:
        j = json.load(open(C.FILE, encoding="utf-8"))
        j["keep"] = runs
        json.dump(j, open(C.FILE, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print("written to", C.FILE, "- restart nothing: the stages read it when they start")
