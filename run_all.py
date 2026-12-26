"""Unattended run of the whole pipeline for the project in VHS_WORK (or the current directory).
Every stage is resumable; the chain stops at the first failure. Progress: pipeline_log.txt and
one log per stage in the project folder.

  run_all.py [--work DIR] [--workers N] [--from STAGE] [--to STAGE]

Stages, in order:
  cuts     scene cuts                              -> analysis/cuts_mc.json     (kept if it exists)
  lost     frames lost as a whole                  -> analysis/lost_frames.json (kept if it exists)
  sync     time alignment of the extra captures    -> analysis/sync.json        (only with extra_sources)
  merge    stage 0: merge the captures             -> merged/                   (only with extra_sources)
  repair   stage 1: repair from neighbouring frames -> repaired/
  plate    stage 1b: scene plate for heavy damage  -> plated/
  denoise  stage 2: motion-compensated denoise     -> denoised/
  encode   stage 3: crop, upscale, encode, sound   -> the film
"""
import os, sys, time, json, shutil, argparse, subprocess

ORDER = ["cuts", "lost", "sync", "merge", "repair", "plate", "denoise", "encode"]
ap = argparse.ArgumentParser()
ap.add_argument("--work", default="")
ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) * 2 // 3))
ap.add_argument("--from", dest="first", default=ORDER[0], choices=ORDER)
ap.add_argument("--to", dest="last", default=ORDER[-1], choices=ORDER)
ap.add_argument("--sharpen", default="cas=0.5")
ap.add_argument("--crf", default="16")
ap.add_argument("--preset", default="slow")
ap.add_argument("--tidy", action="store_true",
                help="delete a stage's lossless chunks as soon as no later stage needs them (a long tape "
                     "otherwise needs about 2.3 GB of disk per minute); the stages cannot be re-run from the middle afterwards")
a = ap.parse_args()
if a.work:
    os.environ["VHS_WORK"] = os.path.abspath(a.work)
import vhsconfig as C                      # noqa: E402  (after VHS_WORK is known)

S = os.path.dirname(os.path.abspath(__file__))
LOG = C.path("pipeline_log.txt")


def log(msg):
    line = f"[{time.strftime('%d.%m %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(name, script, args, logname):
    log(f"START {name}")
    t0 = time.time()
    env = dict(os.environ, VHS_WORK=C.WORK, PYTHONPATH=S + os.pathsep + os.environ.get("PYTHONPATH", ""))
    with open(C.path(logname), "w", encoding="utf-8") as f:
        rc = subprocess.call([sys.executable, "-u", os.path.join(S, script)] + [str(x) for x in args],
                             stdout=f, stderr=subprocess.STDOUT, cwd=S, env=env)
    log(f"END {name}: exit code {rc}, {(time.time() - t0) / 60:.1f} min")
    if rc != 0:
        log("CHAIN STOPPED")
        sys.exit(rc)


def tidy(*folders):
    """Free the disk space of intermediate chunks no later stage reads (only with --tidy)."""
    if not a.tidy:
        return
    for name in folders:
        d = C.path(name)
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
            log(f"tidy: removed {name}")


def synced():
    """Is analysis/sync.json there and about the captures the project lists now?"""
    try:
        j = json.load(open(C.path("analysis", "sync.json"), encoding="utf-8"))
    except (OSError, ValueError):
        return False
    same = lambda p, q: os.path.normcase(os.path.abspath(p)) == os.path.normcase(os.path.abspath(q))
    return same(j["main"]["path"], C.SOURCE) and len(j["extras"]) == len(C.EXTRA_SOURCES) and \
        all(same(e["path"], x) for e, x in zip(j["extras"], C.EXTRA_SOURCES))


if __name__ == "__main__":
    w = a.workers
    todo = ORDER[ORDER.index(a.first):ORDER.index(a.last) + 1]
    log(f"project {C.WORK}: stages {todo[0]}..{todo[-1]}, {w} workers")
    import vhsfix
    vhsfix.check_lossless(C.WORK)
    if "cuts" in todo and not os.path.exists(C.path("analysis", "cuts_mc.json")):
        run("scene cuts", "find_cuts.py", [w], "cuts_log.txt")
    if "lost" in todo and not os.path.exists(C.path("analysis", "lost_frames.json")):
        run("lost frames", "find_lost.py", ["--workers", w], "lost_log.txt")
    if C.EXTRA_SOURCES:
        if "sync" in todo and not synced():
            run("capture alignment", "sync_sources.py", [], "sync_log.txt")
        if "merge" in todo:
            run("stage 0 merge captures", "merge_sources.py", ["--workers", max(2, w - 2)], "merge_log.txt")
    if "repair" in todo:
        run("stage 1 repair", "run_repair.py", ["--workers", w, "--out", C.path("repaired")], "repair_log.txt")
    if "plate" in todo:
        # the plate stage holds a shot's key frames in every worker: fewer workers to stay within RAM
        run("stage 1b scene plate", "run_plate.py", ["--workers", max(2, w - 3)], "plate_log.txt")
        tidy("merged", "repaired", "keys")
    if "denoise" in todo:
        run("stage 2 denoise", "run_denoise.py", ["--workers", max(2, w - 1), "--src", C.path("plated"),
                                                  "--out", C.path("denoised")], "denoise_log.txt")
        tidy("plated")
    if "encode" in todo:
        run("stage 3 upscale+encode", "finalize.py", ["--src", C.path("denoised"), "--sharpen", a.sharpen,
                                                      "--crf", a.crf, "--preset", a.preset], "encode_log.txt")
    log("ALL DONE")
