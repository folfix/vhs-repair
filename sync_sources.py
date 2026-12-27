"""Stage 0, part 1: find which frames of the extra captures show the same moment as the main one.

  sync_sources.py [MAIN EXTRA [EXTRA ...]] [--out sync.json] [--cache DIR]

Without file names the captures of the project are taken (project.json: source, extra_sources).

The main capture defines the frame numbers. The result (sync.json) is used by merge_sources.py.
"""
import os, sys, json, argparse
import vhsconfig as C
import vhsfix as V
import vhssync as SY

if __name__ == "__main__":
    work = C.WORK
    ap = argparse.ArgumentParser()
    ap.add_argument("main", nargs="?", default=C.SOURCE)
    ap.add_argument("extra", nargs="*", default=C.EXTRA_SOURCES)
    ap.add_argument("--out", default=os.path.join(work, "analysis", "sync.json"))
    ap.add_argument("--cache", default=os.path.join(work, "analysis"))
    a = ap.parse_args()
    if not a.extra:
        sys.exit("no extra captures given (project.json: extra_sources)")

    pm = SY.probe(a.main)
    rep_main = SY.repeats(a.main, a.cache)
    print(f"main : {a.main}\n       {pm['width']}x{pm['height']} {pm['fps']:.3f} fps, {len(rep_main)} frames", flush=True)
    res = dict(main=dict(path=a.main, frames=int(len(SY.thumbnails(a.main, a.cache))),
                         repeats=[int(v) for v in rep_main.nonzero()[0]]), extras=[])
    print(f"       repeated frames in the main capture: {int(rep_main.sum())}", flush=True)
    bad = False
    for e in a.extra:
        pe = SY.probe(e)
        print(f"extra: {e}\n       {pe['width']}x{pe['height']} {pe['fps']:.3f} fps", flush=True)
        if abs(pe["fps"] - pm["fps"]) > 1e-3:
            print("       ! different frame rate than the main capture - skipped")
            bad = True
            continue
        if (pe["width"], pe["height"]) != (pm["width"], pm["height"]):
            print("       different picture size: its frames are resized to the main capture's (project.json: extra_info)")
        if not pe["cfr"]:
            print("       ! variable frame rate - frame numbers may be unreliable")
        mp, rep = SY.align(a.main, e, a.cache)
        gs = SY.guess(mp, rep["frames"], SY.repeats(e, a.cache))
        rep["guessed"] = SY.runs(gs)
        res["extras"].append(rep)
        sure = rep["score"] > 0.6 and rep["score"] > rep["runner_up"] + 0.15
        print(f"       offset {rep['offset']:+d} frames, similarity at the offset {rep['score']:.3f} "
              f"(next best elsewhere {rep['runner_up']:.3f}) -> {'OK' if sure else 'UNCERTAIN'}")
        print(f"       matched {rep['matched']} frames of the main capture in {len(rep['runs'])} run(s), "
              f"mean similarity {rep['mean_similarity']:.3f}, neighbour-offset cost ratio {rep['neighbour_cost_ratio']}")
        print(f"       repeated frames in this capture (not used): {rep['repeated_frames']}; frames left out because a "
              f"different offset fits them better: {rep['off_the_prevailing_offset']}; offsets in use: {rep['offsets']}")
        for s, t, j0 in rep["runs"][:12]:
            print(f"         main {s:6d}-{t:6d}  <->  extra {j0:6d}-{j0 + t - s:6d}   (offset {s - j0:+d})")
        if len(rep["runs"]) > 12:
            print(f"         ... {len(rep['runs']) - 12} more")
        print(f"       frames next to a matched stretch that could not be matched themselves: {int((gs >= 0).sum())} "
              f"(the frame of this capture is guessed from the offset; used only where the main capture has no picture)")
        if rep["neighbour_cost_ratio"] == rep["neighbour_cost_ratio"] and rep["neighbour_cost_ratio"] < 1.15:
            print("       ! the neighbouring offset matches almost as well: the captures may sit half a frame apart")
        bad |= not sure
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("written", a.out)
    sys.exit(1 if bad else 0)
