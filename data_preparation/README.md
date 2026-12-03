# Ego-Exo4D images

The [data release](https://huggingface.co/datasets/gtc-hf/CVBench) holds every CVBench
image except those from Ego-Exo4D, whose license does not allow redistribution.
`build_egoexo4d.py` builds them from the official Ego-Exo4D videos: it extracts the
frames the questions use, resizes them to 796 × 448 and checks every image against
`metadata/image_md5.json`.

## Quick start

Run the commands from the repository root, after copying the `data/` folder of the
data release into it.

```bash
conda create -n cvbench-extract python=3.10 -y
conda activate cvbench-extract
pip install -r data_preparation/requirements.txt

python data_preparation/build_egoexo4d.py --list     # the takes and cameras CVBench uses
python data_preparation/build_egoexo4d.py --egoexo4d <egoexo_root> --work_dir /scratch/cvbench_egoexo4d
```

Keep the pinned versions of `requirements.txt` (Python 3.10 or 3.11): other OpenCV or
Pillow versions decode the videos slightly differently. The script writes the 16,000
Ego-Exo4D images and clip frames (2.2 GB) to `data/images/Ego-Exo4D` and
`data/clips/Ego-Exo4D`, and the extracted frames (7.5 GB) to `--work_dir`, which you can
delete afterwards. It takes a few minutes with 24 workers (`--workers N`, default all
cores). An interrupted run can be restarted; frames already extracted are kept
(`--fresh` extracts them again).

## Download

Sign the license agreement at [ego-exo4d-data.org](https://ego-exo4d-data.org/) and
install the `egoexo` downloader (`pip install ego4d`). CVBench uses the
`downscaled_takes/448` part of the 51 takes listed in `metadata/egoexo4d_manifest.json`
(about 8 GB; the whole part is 439 GB). The downloader selects takes by uid, so get
the metadata first:

```bash
egoexo -o <egoexo_root> --parts metadata                  # writes <egoexo_root>/takes.json
python -c "import json, sys; uid = {t['take_name']: t['take_uid'] for t in json.load(open(sys.argv[1]))}; \
print(' '.join(uid[n] for n in json.load(open('metadata/egoexo4d_manifest.json'))['takes']))" \
    <egoexo_root>/takes.json > egoexo_uids.txt              # 51 uids
egoexo -o <egoexo_root> --parts downscaled_takes/448 --uids $(cat egoexo_uids.txt)
```

Pass the download folder (or its `takes/` folder) as `--egoexo4d`; it must contain
`takes/cmu_bike05_4/frame_aligned_videos/downscaled/448/cam01.mp4`. The default
`takes` part holds the full-resolution videos, which CVBench does not use.

## Byte-identical images (optional)

The released images were written with a Pillow linked against libjpeg 9. Without it,
the built JPEGs differ by under one grey level (same frames) and are still reported as
correct. To match the bytes, run the resize step with such a Pillow:

```bash
conda create -n cvbench-resize --override-channels -c https://repo.anaconda.com/pkgs/main \
    python=3.10 "pillow=12.0.0=py310h3b88751_1" "jpeg=9f=h5ce9db8_0" -y
python data_preparation/build_egoexo4d.py ... --resize_python "$(conda run -n cvbench-resize which python)"
```

## Check the result

The last lines report how many images are correct, e.g.

```
Ego-Exo4D: 16000/16000 identical to the release, 0 different, 0 missing
RESULT: correct; every image is byte-identical to the release
```

| Report | What to do |
|---|---|
| `identical to the standard-Pillow build` | Nothing: correct (see the optional step above for identical bytes). |
| `missing`, or an error in step 1 | The download is incomplete or the folder is at the wrong level: check the path above and run again. |
| `different` | Other library versions were used: run again with `--fresh` in the `cvbench-extract` environment. |
