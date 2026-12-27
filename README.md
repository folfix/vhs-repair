# vhs-repair

Repairs damaged frames in captures of VHS tapes — dropouts, white and dark streaks, thick
burnt-out bars, colour streaks, tracking noise — and then denoises and upscales the film.

The damaged picture is **taken back from places where it survived**: the neighbouring frames,
other moments of the same shot, and other captures of the same tape. It is classical computer
vision (OpenCV + ffmpeg) running on an ordinary PC. There is no neural network and nothing is
generated: every repaired pixel is a real pixel of the recording, moved to where it belongs.

Polish version: [README.pl.md](README.pl.md)

## What it does

| Stage | Script | What happens |
|---|---|---|
| analysis | `find_cuts.py`, `find_lost.py` | Scene cuts; frames that are garbage as a whole. |
| 0 (optional) | `sync_sources.py`, `merge_sources.py` | Several captures of the same tape are aligned frame by frame and merged: what is destroyed in one playback is often intact in another. |
| 1 | `run_repair.py` | Damage is found in every frame and rebuilt from the motion-compensated neighbouring frames (±3), in three passes; content is carried forward through long bursts of damage. |
| 1b | `run_plate.py` | "Scene plate": for heavily damaged frames, a clean picture of the static scene is built from clean frames of the same shot up to 5 minutes away and used where the neighbours were destroyed too. |
| 2 | `run_denoise.py` | Motion-compensated temporal denoising (tape noise), with a gentle spatial fallback where nothing matches. |
| 3 | `finalize.py` | Blanking cropped, upscaled (default 1440×1080), light sharpening, H.264, original sound cut to the same frame ranges. |

Every stage works in chunks, writes lossless intermediate files (FFV1, YUV 4:4:4) and can be
interrupted and resumed. The capture itself is only ever read. Before anything runs, `run_all.py`
sends a frame of random values through the intermediate format and stops unless it comes back
bit for bit — ffmpeg will silently re-matrix colours if it is told the wrong thing, and a
"lossless" chain that shifts colours at every stage is easy to build by accident.

## What it does not do

* It cannot bring back what no frame and no capture contains. Where a stretch of tape is
  destroyed in every frame around and nothing else shows that part of the scene, the repair is a
  smooth fill and looks smeared. A second capture of the tape is the only real cure.
* The scene plate needs a (mostly) static camera. Hand-held shots are repaired from the
  neighbouring frames only.
* Things that move are never taken from another moment of the shot — only the static scene is.
* It does not deinterlace, stabilise or colour-correct. Captures must be progressive frames with
  a constant frame rate (a deinterlaced capture from OBS or similar is fine).
* Developed and tested on PAL captures (768×576, 25 fps). Other sizes and frame rates are read
  from the file, but the detection thresholds were tuned on PAL material.

## Requirements

* Python 3.10+ with `numpy` and `opencv-python-headless` (`pip install -r requirements.txt`)
* `ffmpeg` and `ffprobe` (a build with `libx264`, `zscale` and `ffv1`)
* Disk: the lossless intermediates take roughly 0.4 MB per frame and stage
  (about 80 GB for a 45-minute film). RAM: about 1 GB per worker process.

## Quick start

```
python init_project.py --work D:\work\tape1 --source D:\tapes\tape1.mp4 --keep 120-4500,5200-70000
python run_all.py --work D:\work\tape1
```

`--keep` lists the frame ranges `[first, last+1)` of the capture that should end up in the film
(leave it out to keep everything). Use it to cut the blank lead-in and lead-out or anything
else that does not belong to the film; the sound is cut the same way.

`run_all.py` runs all stages one after another (`--from` / `--to` select a part, `--workers N`
sets the number of processes). Progress is written to `pipeline_log.txt` and to one log per
stage in the project folder. Run it again after an interruption: finished chunks are skipped.

A long tape needs a lot of disk: about 2.3 GB per minute of film for the lossless intermediates.
`--tidy` deletes a stage's chunks as soon as no later stage reads them (about half the peak);
the stages cannot then be re-run from the middle.

The film is written next to the capture as `<name> - repaired.mp4` unless `--output` says
otherwise.

## Capturing

The stages expect progressive frames at a constant rate in which every frame is a new moment.
Two things spoil that before the file exists, and no later stage can undo them:

* **Repeated frames.** A streaming or screen-recording program draws the device's picture on its
  own clock; when the clocks drift close, it shows one device frame twice and skips the next. On
  the test tape one capture had 8 seconds out of every 40 in which every other frame was a
  repeat. `sync_sources.py` reports the repeated frames of every capture — look at that number.
* **Deinterlacing what is not interlaced.** Many USB grabbers deinterlace by themselves; a second
  deinterlacer in the recording program then only softens the picture.

`capture_dshow.py` (Windows) records straight from a DirectShow device with ffmpeg: every device
frame once, lossless (FFV1, the device's own pixel format), no scaling, no colour conversion,
uncompressed sound:

```
python capture_dshow.py --list
python capture_dshow.py --video "USB Video" --audio "Microphone (USB Audio)" --out tape1.mkv --minutes 60
```

Close every other program that uses the device first. The recording ends by the clock after
`--minutes` (or when a file `<out>.stop` appears). Tried on one grabber so far: a 56-minute tape
came out as 84,082 frames without a single gap in the device's time stamps.

A tape deck rarely runs at exactly the nominal speed (0.1 % fast was measured), so a capture that
keeps every frame has slightly more frames than the sound has seconds. `capture_dshow.py` writes
the ratio next to the capture and `init_project.py` takes it over; with a second capture made by
a recording program as reference, `audio_align.py --write` measures it to the millisecond and
also finds the offset between sound and picture. The final stages then resample the sound to
fit — which puts back the pitch the tape was recorded with.

A camcorder tape is usually mono, and played into a stereo capture card it arrives in one channel
only — the film would play from one speaker. `init_project.py` notices that and writes
`"audio_channel": "left"` (or `"right"`) into `project.json`, which puts that channel on both.

`resound.py` gives a finished film a new soundtrack after `audio_offset`, `audio_stretch` or
`audio_channel` have changed (lip sync a frame or two off is the usual reason) — in under a
minute, because the picture stream is copied, not encoded again.

`find_content.py` lists the stretches of the capture that have a picture at all (a capture
starts before the tape plays and runs on after it has ended) and can write them as `keep`.

`check_capture.py` looks a fresh capture over before hours of processing are spent on it:
repeated frames, gaps in the device's time stamps, how loud the sound is and in which channels
(a silent capture looks fine until someone plays it), where the picture is, and the blank edges
to crop.

## Several captures of one tape

Every playback of a tape is damaged in slightly different places — tracking, head clogging and
noise change from pass to pass; only physical damage of the tape stays. Capture the tape (or
just its worst part) two or three times with the same settings, then:

```
python init_project.py --work D:\work\tape1 --source tape1.mp4 --extra tape1_b.mp4 tape1_c.mp4
python run_all.py --work D:\work\tape1
```

The extra captures need not start at the same moment, need not cover the whole tape, and may
have dropped or repeated frames: `sync_sources.py` finds which frame shows the same moment and
leaves out frames a capture merely repeats; `merge_sources.py` registers the frames to each other
(the captures differ by a small shift, line jitter and levels). A pixel of the main capture is
then replaced by another capture's pixel only when the evidence is in time, not in shape: the
main capture's own previous and next frame (motion-compensated) agree with each other, the main
frame is off both, and the other capture fits both in brightness and colour — or two extra
captures agree against it. The main capture defines the frame numbers and the sound.

A frame the main capture has no picture for is replaced as a whole by another capture's frame of
that moment: a frame it repeats or lost, a frame drowned in dropouts, a frame torn apart by a
loss of tracking. This matters most at the seams between recordings on the tape: there a deck
loses the picture for a second, and it loses it a little differently on every playback, so one
capture often still has the frames another turned into garbage. Such frames match nothing and
cannot be aligned, so the other captures' frames for them are taken from the offset around the
gap. The frame is recognised by being on its own — it does not continue the picture before it and
no other capture shows the same (at a scene cut the captures confirm each other) — and the
stand-in has to continue the picture clearly better than it does. On the test tape this brought
back about 2 seconds that the best capture had lost at two seams.

What to expect: the merge pays off where the main capture is damaged and another is not. On a
main capture that is already clean it changes very little (on the test tape about 0.01 % of the
picture, of which roughly 7 in 10 pixels measurably improved and 1 in 10 got worse) — choose the
best capture as the main one; the others are insurance, not a second coat of paint.

If you add a capture after the film has already been processed, put it into `extra_sources` in
`project.json` and run

```
python run_all.py --work D:\work\tape1 --to merge
python invalidate.py
python run_all.py --work D:\work\tape1
```

(`invalidate.py` needs `VHS_WORK` set to the project folder, or to be started from it.) It deletes
only the intermediate results that depend on the frames the new capture covers, so just that part
of the film is recomputed.

## Handing the film over to another tool

`finalize.py` makes a finished H.264 film. If more processing follows in another program (VapourBox,
Hybrid, an editor) — chroma clean-up, dehaloing, a different upscaler, sound restoration — give it
the repaired picture instead, so that nothing is denoised, sharpened and compressed twice:

```
python export_master.py --stage denoised      (or --stage plated: repaired, not denoised)
```

The chunks are joined without re-encoding into one lossless file (FFV1, YUV 4:4:4, the size, frame
rate and colour tags of the capture; sound as FLAC). In the other program leave deinterlacing off
for a progressive capture, do not denoise a second time after `--stage denoised`, and check in its
preview that it does not convert the colours of a file that is already tagged BT.709.

## Checking the result

| Script | Purpose |
|---|---|
| `qc_scan.py --out denoised` then `qc_report.py denoised` | The same damage detector on the source and on the result, per frame: how much damage is left, brightness, frame-to-frame change, frames that became worse. |
| `qc_zebra.py --out repaired` | Looks for fine high-contrast patterns that the source does not have (processing artefacts). |
| `qc_view.py 3905 7651` | Before/after pictures of given source frames taken from the finished film. |
| `qc_stages.py 3905 x,y,w,h` | One detail through all stages. |
| `plate_stats.py plated` | How many heavily damaged frames found a scene plate. |
| `test_merge_synth.py` | Self-test of the multi-capture stage on synthetic captures with a known truth. |

## How it works

**Finding damage.** Candidates are thin and thick horizontal bright or dark runs (morphological
top-hat along the vertical) and chroma streaks. A candidate becomes damage only when the
motion-compensated neighbouring frames disagree with it; real picture detail that merely looks
like a streak is confirmed by the neighbours and left alone. Streaks that show only in the
difference to the neighbours, isolated spots and everything inside heavily damaged zones are
judged by the same comparison.

**Rebuilding.** Motion is estimated with dense optical flow on half-size, de-streaked frames.
Pass 1 copies from the raw neighbours (their own candidates excluded), pass 2 re-estimates the
motion on the result of pass 1, pass 3 uses the already finished previous frames, so a picture
can be carried through a long burst of damage. Inside heavy zones the motion field is extended
from the intact surroundings. What still has no temporal source is filled from the lines above
and below.

**No stacked resampling.** Carrying a picture forward frame after frame means resampling it at a
sub-pixel offset every time. Bicubic interpolation slightly amplifies fine detail; after a
hundred steps that turns into a black-and-white ripple. Therefore every finished pixel remembers
where it originally came from (frame, x, y), and carried content is always resampled from that
origin exactly once.

**Scene plate.** For a frame with large destroyed areas, clean key frames of the shot are
registered to it (SIFT features on its undamaged part, affine fit, dense refinement). Per pixel
the median over the registered key frames is the "truth" of the static scene. The original
frame is compared with it: pixels that agree are real and stay; where the surroundings prove
that the place shows the static scene, the disagreeing pixels are damage and are taken from the
plate. Frames too damaged to register borrow the registration of a frame matched shortly before.

**Merging captures.** See the section above; details in `vhsmerge.py` and `vhssync.py`.

## Example

A 53-minute family tape (79,497 frames captured, 67,846 kept), 16-core laptop CPU, 14 workers:

| Stage | Time |
|---|---|
| 1 repair | 4 h 24 min |
| 1b scene plate | 1 h 49 min |
| 2 denoise | 1 h 21 min |
| 3 upscale + encode | 35 min |

Measured with `qc_scan.py` (the same detector on the capture and on the result, every frame):

| | Capture | Result |
|---|---|---|
| Picture area with strong streak damage (mean) | 2.42% | 0.04% |
| Frames with more than 1% strong damage | 43,716 | 4 |
| Frames with more than 3% strong damage | 18,104 | 0 |
| All streak candidates, real detail included (mean area) | 10.4% | 1.9% |

70% of the frames were heavily damaged (a destroyed zone of at least 6% of the picture); 42% of
those found a scene plate — nearly every frame of the static-camera shots, almost none of the
hand-held ones. `qc_zebra.py` finds no frame with more than 0.15% of invented pattern, no new
frame-to-frame jump above 3 levels was introduced, and the picture the repair did not touch
differs from the capture by less than 0.2 level on average.

## Licence

MIT — see [LICENSE](LICENSE).
