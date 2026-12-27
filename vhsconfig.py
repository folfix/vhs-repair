"""Settings of one restoration project, shared by every stage.

A project is a working folder that holds `project.json` (written by init_project.py):

{
  "source": "D:/tapes/tape1.mp4",              the main capture; it is only ever read
  "extra_sources": ["D:/tapes/tape1_b.mp4"],   further captures of the same tape (optional)
  "keep": [[77, 392], [757, 68288]],           frame ranges [first, last + 1) that make up the film
  "output": "D:/tapes/tape1 - repaired 1080p.mp4",
  "ffmpeg": "ffmpeg",                          ffmpeg executable; ffprobe is expected beside it
  "crop": [3, 2, 3, 2],                        blanking cut off before upscaling: left, top, right, bottom
  "output_size": [1440, 1080],
  "width": 768, "height": 576, "fps": [25, 1], "frames": 79497,    measured by init_project.py
  "color": {"range": "tv", "space": "bt709", "primaries": "bt709", "trc": "bt709"},  as tagged in the source
  "extra_info": [{"path": "...", "width": 768, "height": 576, "space": "bt709"}],     what the extra captures are like
  "audio_rate": 44100,                         sample rate of the main capture's sound
  "audio_stretch": 1.000964,                   the sound is resampled to last this many times longer (tape deck
                                               speed: see capture_dshow.py, audio_align.py); 1 = leave alone
  "audio_offset": 0.0,                         seconds the sound is moved later (negative: earlier)
  "audio_channel": "left"                      a mono tape recorded into one channel of a stereo capture: "left" or
                                               "right" puts that channel on both speakers, "mix" the sum; "" = as it is
}

Which folder is the project: the environment variable VHS_WORK, otherwise the current directory.
Everything the stages write (analysis, intermediate lossless chunks, logs, QC) goes into it.
"""
import os
import json
import shutil

WORK = os.path.abspath(os.environ.get("VHS_WORK") or os.getcwd())
FILE = os.path.join(WORK, "project.json")
if not os.path.exists(FILE):
    raise SystemExit(f"No project.json in {WORK}.\nRun init_project.py first, or set VHS_WORK to the project folder.")
with open(FILE, encoding="utf-8") as _f:
    _c = json.load(_f)


def _tool(name):
    exe = shutil.which(name)
    if exe is None and os.path.exists(name):
        exe = name
    if exe is None:
        raise SystemExit(f"{name!r} not found - put the path of ffmpeg into project.json (\"ffmpeg\")")
    return exe


SOURCE = _c["source"]
EXTRA_SOURCES = list(_c.get("extra_sources") or [])
FFMPEG = _tool(_c.get("ffmpeg") or "ffmpeg")
_probe = os.path.join(os.path.dirname(FFMPEG), "ffprobe" + os.path.splitext(FFMPEG)[1])
FFPROBE = _probe if os.path.exists(_probe) else _tool("ffprobe")
W, H = int(_c["width"]), int(_c["height"])
FPS_NUM, FPS_DEN = (int(x) for x in _c["fps"])
FPS = FPS_NUM // FPS_DEN if FPS_NUM % FPS_DEN == 0 else FPS_NUM / FPS_DEN
FPS_STR = f"{FPS_NUM}/{FPS_DEN}" if FPS_DEN != 1 else str(FPS_NUM)
NFRAMES = int(_c["frames"])
KEEP = [(int(a), int(b)) for a, b in (_c.get("keep") or [[0, NFRAMES]])]
OUTPUT = _c.get("output") or os.path.splitext(SOURCE)[0] + " - repaired.mp4"
CROP = tuple(int(x) for x in (_c.get("crop") or [0, 0, 0, 0]))
COLOR = dict(_c.get("color") or {})
OUT_SIZE = tuple(int(x) for x in (_c.get("output_size") or [1440, 1080]))
EXTRA_INFO = {os.path.normcase(os.path.abspath(e["path"])): e for e in (_c.get("extra_info") or [])}
AUDIO_RATE = int(_c.get("audio_rate") or 0)
AUDIO_STRETCH = float(_c.get("audio_stretch") or 1.0)
AUDIO_OFFSET = float(_c.get("audio_offset") or 0.0)
AUDIO_CHANNEL = str(_c.get("audio_channel") or "")


def path(*parts):
    """A path inside the project folder."""
    return os.path.join(WORK, *parts)
