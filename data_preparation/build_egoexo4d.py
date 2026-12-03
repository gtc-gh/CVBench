"""Build the Ego-Exo4D images of CVBench from the official Ego-Exo4D videos.

Every other CVBench image is in the data release. Ego-Exo4D frames may not be
redistributed: each user signs the Ego-Exo4D license, downloads the videos and runs
this script, which

1. extracts the frames CVBench uses from the ``downscaled_takes/448`` videos (cameras
   cam01-cam04, first frame of every second, resized to 1137 x 640) into ``--work_dir``;
2. writes them, resized to 796 x 448, to ``data/images/Ego-Exo4D`` and
   ``data/clips/Ego-Exo4D``;
3. checks every image against ``metadata/image_md5.json``.

Steps 1 and 3 run with the Python that runs this script, with
``data_preparation/requirements.txt`` (``opencv-python==4.8.1.78``, ``Pillow==9.4.0``).
Step 2 runs with ``--resize_python`` (default: the same Python). With a Pillow linked
against IJG libjpeg 9 there, every image is byte-identical to the release; with a
standard Pillow wheel the JPEG bytes differ slightly (same frames), which step 3
recognises. See ``data_preparation/README.md``.

Example::

    python data_preparation/build_egoexo4d.py --egoexo4d <egoexo_root> --work_dir /scratch/cvbench_egoexo4d
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PROVENANCE = REPO / "metadata" / "provenance.json"
MANIFEST = REPO / "metadata" / "egoexo4d_manifest.json"
CHECKSUMS = REPO / "metadata" / "image_md5.json"
DATASET = "Ego-Exo4D"
STAMP = ".extracted_with.json"
FRAME_SIZE = (1137, 640)    # step 1, as in the original pipeline
TARGET_SIZE = (796, 448)    # step 2: the benchmark images
VIDEO = "takes/<take>/frame_aligned_videos/downscaled/448/camXX.mp4"


class SourceError(Exception):
    pass


def fail(msg):
    raise SourceError(msg)


def default_workers():
    # ProcessPoolExecutor accepts at most 61 workers on Windows
    n = os.cpu_count() or 1
    return min(n, 61) if os.name == "nt" else n


def run_parallel(fn, jobs, workers):
    """``[fn(*job) for job in jobs]`` in worker processes.

    Stops at the first error (raised as is) and on Ctrl-C, without waiting for the
    queued jobs, and does not leave worker processes behind.
    """
    workers = max(1, min(workers, default_workers()))
    if workers == 1 or len(jobs) < 2:
        return [fn(*job) for job in jobs]
    ex = ProcessPoolExecutor(workers)
    futures = [ex.submit(fn, *job) for job in jobs]
    try:
        wait(futures, return_when=FIRST_EXCEPTION)
        for f in futures:
            if f.done() and f.exception() is not None:
                raise f.exception()
        return [f.result() for f in futures]
    except BaseException:
        for f in futures:
            f.cancel()
        for p in list(getattr(ex, "_processes", {}).values()):
            p.terminate()
        ex.shutdown(wait=False)
        raise
    finally:
        ex.shutdown(wait=False)


def needed_frames():
    """Frame folder (relative to --work_dir) -> names of the frames CVBench uses in it."""
    prov = json.loads(PROVENANCE.read_text())
    sources = [v for s in prov["spatial"] for v in s["views"].values()]
    sources += [f for c in prov["temporal"] for frames in c["views"].values() for f in frames]
    out = defaultdict(set)
    for p in map(Path, sources):
        out[p.parent.as_posix()].add(p.name)
    return dict(out)


def takes_and_cameras():
    """[(take, [cameras])] that CVBench uses."""
    rec = defaultdict(set)
    for folder in needed_frames():
        _, _, take, cam = folder.split("/")
        rec[take].add(f"cam{int(cam):02d}")
    return sorted((t, sorted(c)) for t, c in rec.items())


# ---------------------------------------------------------------------------- step 1

def partial(path):
    return path.with_name(path.stem + ".partial" + path.suffix)


def check_stamp(work, src, fresh):
    """Never mix frames written by other OpenCV/Pillow versions or from another download."""
    import cv2
    import PIL
    from PIL import features
    ds_dir = work / DATASET
    stamp = {"opencv": cv2.__version__, "pillow": PIL.__version__,
             "libjpeg_turbo": bool(features.check_feature("libjpeg_turbo")), "src": str(Path(src).resolve())}
    if fresh and ds_dir.exists():
        shutil.rmtree(ds_dir)
    f = ds_dir / STAMP
    has_frames = ds_dir.exists() and any(p.is_file() and p.name != STAMP for p in ds_dir.rglob("*"))
    if has_frames and not f.exists():
        fail(f"{ds_dir} holds frames from an earlier run without a stamp; run again with --fresh or delete {ds_dir}")
    if has_frames and json.loads(f.read_text()) != stamp:
        fail(f"{ds_dir} holds frames extracted with {json.loads(f.read_text())}, but this run uses {stamp}; "
             f"run again with --fresh or delete {ds_dir}, so that they are extracted again")
    ds_dir.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(stamp, indent=1))


def extract_video(video, out_dir, take, keep):
    """Frames ``keep`` of one video: the first frame of every whole second, numbered from 000001."""
    import cv2
    from PIL import Image
    if all((out_dir / n).exists() for n in keep):
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        fail(f"OpenCV cannot open {video}")
    last = max(int(n[:6]) for n in keep)
    saved, last_sec = 0, -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        sec = int(cap.get(cv2.CAP_PROP_POS_MSEC) // 1000)
        if sec != last_sec:  # first frame of every whole second
            last_sec = sec
            saved += 1
            path = out_dir / f"{saved:06d}.jpg"
            if path.name in keep and not path.exists():
                tmp = partial(path)
                if not cv2.imwrite(str(tmp), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 100]):
                    fail(f"could not write {tmp} (disk full or not writable?)")
                # then resized in place to 1137x640, as in the original pipeline
                with Image.open(tmp) as img:
                    resized = img.resize(FRAME_SIZE, Image.LANCZOS)
                resized.save(tmp, quality=100, subsampling=0, optimize=True)
                os.replace(tmp, path)
            if saved >= last:
                break
    cap.release()
    if not all((out_dir / n).exists() for n in keep):
        fail(f"{video} ended after {saved} seconds, before all the frames CVBench uses")
    print(f"{take}/{video.name}: {saved} seconds counted", flush=True)


def extract(src, work, workers, fresh):
    given = Path(src)
    root = given / "takes" if (given / "takes").is_dir() else given
    check_stamp(work, src, fresh)
    jobs, missing = [], []
    for folder, keep in sorted(needed_frames().items()):
        _, _, take, cam = folder.split("/")
        video = root / take / "frame_aligned_videos" / "downscaled" / "448" / f"cam{int(cam):02d}.mp4"
        if video.is_file():
            jobs.append((video, work / folder, take, keep))
        else:
            missing.append(str(video))
    if missing:
        fail(f"{len(missing)} of the {len(jobs) + len(missing)} videos CVBench uses were not found under "
             f"--egoexo4d {src} (expected {VIDEO}), e.g. " + ", ".join(missing[:3])
             + ". 'build_egoexo4d.py --list' shows the takes and cameras CVBench needs.")
    run_parallel(extract_video, jobs, workers)


# ---------------------------------------------------------------------------- step 2

def resize_to(src, dst):
    """Write ``src`` resized to 796 x 448 at ``dst``; never leaves a partial file. Returns an error or None."""
    from PIL import Image
    tmp = partial(Path(dst))
    try:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as img:
            if img.size == TARGET_SIZE:
                shutil.copy2(src, tmp)
            else:
                img.resize(TARGET_SIZE, Image.Resampling.LANCZOS).save(tmp, quality=95, subsampling=0)
        os.replace(tmp, dst)
        return None
    except Exception as e:
        if tmp.exists():
            tmp.unlink()
        return f"{src}: {e}"


def build(work, out, workers):
    """Every image and clip frame listed in metadata/provenance.json, from the step-1 frames."""
    prov = json.loads(PROVENANCE.read_text())
    jobs = [(work / src, out / "images" / s["dataset"] / str(s["sample_id"]) / f"{view}.jpg")
            for s in prov["spatial"] for view, src in s["views"].items()]
    jobs += [(work / src, out / "clips" / c["dataset"] / str(c["clip_id"]) / view / Path(src).name)
             for c in prov["temporal"] for view, frames in c["views"].items() for src in frames]
    missing = [str(s) for s, _ in jobs if not s.exists()]
    if missing:
        print(f"ERROR: {len(missing)}/{len(jobs)} frames of step 1 are missing under {work}, e.g. {missing[0]}")
        return 1
    errors = [e for e in run_parallel(resize_to, jobs, workers) if e]
    for e in errors[:10]:
        print("ERROR", e)
    print(f"wrote {len(jobs) - len(errors)}/{len(jobs)} images under {out}")
    return 1 if errors else 0


# ---------------------------------------------------------------------------- step 3

def md5(path):
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except FileNotFoundError:
        return None


def verify(out, workers):
    """Compare the built images with metadata/image_md5.json.

    'files' are the released images (byte-identical with a libjpeg-9 Pillow in step 2);
    'files_standard_pillow' the same build with a standard Pillow wheel (libjpeg-turbo),
    which differs by under one grey level of JPEG coding but has the same frames.
    """
    sums = json.loads(CHECKSUMS.read_text())
    release, standard = sums["files"], sums["files_standard_pillow"]
    rels = sorted(release)
    got = run_parallel(md5, [(str(out / r),) for r in rels], workers)
    per = defaultdict(list)
    for rel, h in zip(rels, got):
        per["missing" if h is None else "release" if h == release[rel]
            else "standard" if h == standard.get(rel) else "different"].append(rel)
    print(f"{DATASET}: {len(per['release'])}/{len(rels)} identical to the release"
          + (f", {len(per['standard'])} identical to the standard-Pillow build" if per["standard"] else "")
          + f", {len(per['different'])} different, {len(per['missing'])} missing")
    for r in (per["different"] + per["missing"])[:3]:
        print("    e.g.", r)
    if per["different"] or per["missing"]:
        print("RESULT: some images are missing or different; see data_preparation/README.md, 'Check the result'")
        return 1
    if per["standard"]:
        print("RESULT: correct; the images match the release frames "
              "(step 2 used a standard Pillow, so JPEG bytes differ slightly from the release)")
    else:
        print("RESULT: correct; every image is byte-identical to the release")
    return 0


# ---------------------------------------------------------------------------- driver

def print_list():
    takes = takes_and_cameras()
    print("Ego-Exo4D: https://ego-exo4d-data.org/ (sign the license agreement, then use the egoexo downloader)")
    print(f"  download: the 'downscaled_takes/448' part of the {len(takes)} takes below")
    print(f"  pass:     --egoexo4d DIR, such that DIR/{VIDEO} exists (DIR = download folder or its takes/)")
    print(f"  uses:     {sum(len(c) for _, c in takes)} videos")
    for take, cams in takes:
        print(f"    {take} [{' '.join(cams)}]")


def preflight(resize_python):
    """Check the environments before the extraction; return False on a fatal problem."""
    try:
        import cv2
        import PIL
        from PIL import features
    except ImportError as e:
        print(f"ERROR: {e}; install data_preparation/requirements.txt in this Python")
        return False
    if cv2.__version__ != "4.8.1":
        print(f"WARNING: OpenCV {cv2.__version__}; byte-identical frames need opencv-python==4.8.1.78")
    if PIL.__version__ != "9.4.0":
        print(f"WARNING: Pillow {PIL.__version__}; byte-identical frames need Pillow==9.4.0 in step 1")
    if not features.check_feature("libjpeg_turbo"):
        print(f"WARNING: this Python's Pillow {PIL.__version__} is not built with libjpeg-turbo; the frames of "
              "step 1 will decode differently. Run this script with a pip Pillow wheel (requirements.txt) "
              "and use --resize_python for the libjpeg-9 Pillow.")
    probe = subprocess.run([resize_python, "-c", "import PIL, PIL.features as f; "
                            "print(PIL.__version__, f.check_feature('libjpeg_turbo'))"],
                           capture_output=True, text=True)
    if probe.returncode:
        print(f"ERROR: --resize_python {resize_python} cannot import Pillow: {probe.stderr.strip()[-300:]}")
        return False
    version, turbo = probe.stdout.split()
    print(f"step 2 uses Pillow {version} ("
          + ("libjpeg-turbo: images will match files_standard_pillow" if turbo == "True"
             else "libjpeg: images should match the release byte for byte") + ")")
    return True


def run(title, cmd):
    print(f"\n=== {title}\n+ " + " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.Popen([str(c) for c in cmd], cwd=REPO)
    try:
        return proc.wait()
    except KeyboardInterrupt:  # stop the step and its worker processes too
        for stop in (lambda: proc.send_signal(signal.SIGINT), proc.terminate, proc.kill):
            stop()
            try:
                proc.wait(timeout=15)
                break
            except subprocess.TimeoutExpired:
                continue
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--egoexo4d", metavar="DIR", help=f"Ego-Exo4D download: DIR/{VIDEO}")
    parser.add_argument("--work_dir", help="Folder for the extracted frames (about 7.5 GB; delete it afterwards).")
    parser.add_argument("--out_root", default=str(REPO / "data"),
                        help="The data folder of the data release (default: data/ of this repository).")
    parser.add_argument("--resize_python", default=sys.executable,
                        help="Python for step 2 (one whose Pillow links IJG libjpeg 9 gives byte-identical images).")
    parser.add_argument("--workers", type=int, default=default_workers(), help="Parallel processes (default: all cores).")
    parser.add_argument("--fresh", action="store_true", help="Extract the frames again even if --work_dir has them.")
    parser.add_argument("--list", action="store_true", help="Print what to download and exit.")
    parser.add_argument("--step2_only", action="store_true", help=argparse.SUPPRESS)  # run by step 2
    args = parser.parse_args()
    try:
        sys.exit(_main(parser, args))
    except KeyboardInterrupt:
        sys.exit("interrupted")


def _main(parser, args):
    if args.list:
        print_list()
        return 0
    if not args.work_dir:
        parser.error("--work_dir is required")
    work, out, workers = Path(args.work_dir).resolve(), Path(args.out_root).resolve(), max(1, args.workers)
    if args.step2_only:
        return build(work, out, workers)
    if not args.egoexo4d:
        parser.error("give the Ego-Exo4D download folder with --egoexo4d (see --list)")
    if not Path(args.egoexo4d).exists():
        parser.error(f"--egoexo4d {args.egoexo4d} does not exist")
    found = shutil.which(args.resize_python)
    resize_python = str(Path(found).resolve()) if found else None
    if resize_python is None or not os.access(resize_python, os.X_OK):
        parser.error(f"--resize_python {args.resize_python} is not an executable Python")
    if not preflight(resize_python):
        return 1

    print(f"\n=== step 1: extract the Ego-Exo4D frames into {work}", flush=True)
    try:
        extract(args.egoexo4d, work, workers, args.fresh)
    except SourceError as e:
        print(f"ERROR: {e}")
        print("FAILED: step 1. See data_preparation/README.md.")
        return 1
    if run(f"step 2: build {out / 'images'} and {out / 'clips'}",
           [resize_python, Path(__file__).resolve(), "--step2_only", "--work_dir", work, "--out_root", out,
            "--workers", workers]):
        print("FAILED: step 2. See the messages above and data_preparation/README.md.")
        return 1
    print("\n=== step 3: check the images", flush=True)
    if verify(out, workers):
        print("FAILED: step 3. See data_preparation/README.md.")
        return 1
    print(f"done: the Ego-Exo4D images are built and checked under {out}. You can delete {work}.")
    return 0


if __name__ == "__main__":
    main()
