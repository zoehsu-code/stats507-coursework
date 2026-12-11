# From Global to Local: Exploring Temporal Correspondence Between Video Color and Music

This pilot measures whether the timing of changes in video color corresponds to
changes in accompanying music. It uses the first 50 IDs in the published
[VidMuse benchmark manifest](https://huggingface.co/datasets/HKUSTAudio/VidMuse-V2M-Dataset/blob/cb3a422/V2M-bench.txt),
in file order. Each ID points to a benchmark MP4 and a separate music WAV.

## Great Lakes setup

From the coursework checkout, use an active Python 3.10–3.12 environment.
Set `WORK` to a writable Great Lakes scratch directory and `ACCOUNT` to a
Slurm account with access to the A40 partition. Run the setup and downloads
where Hugging Face is reachable.

```bash
cd final_project
WORK=/path/to/your/great-lakes/scratch/vidmuse
ACCOUNT=your_slurm_account
PYTHON="$(command -v python)"
mkdir -p "$WORK"
git clone https://github.com/zoehsu-code/music_generate.git "$WORK/music_generate"
git -C "$WORK/music_generate" checkout --detach 769ee4a
"$PYTHON" -m pip install -r "$WORK/music_generate/requirements-music.txt"
"$PYTHON" -m pip install 'huggingface_hub[hf_xet]<1'
PYTHONPATH="$WORK/music_generate" "$PYTHON" - "$WORK/hf-cache" <<'PY'
import sys
from huggingface_hub import hf_hub_download
from music_event_curve.encoder import CONFIG_REVISION, WEIGHT_REVISION

for filename in ("msd_stats.json", "pretrained_msd.pt"):
    hf_hub_download("minzwon/MusicFM", filename, revision=WEIGHT_REVISION, cache_dir=sys.argv[1])
hf_hub_download("facebook/wav2vec2-conformer-rope-large-960h-ft", "config.json",
                revision=CONFIG_REVISION, cache_dir=sys.argv[1])
PY
```

Download and process one pair first.

```bash
"$PYTHON" analyze_vidmuse.py download --data "$WORK/data" --limit 1
sbatch --account="$ACCOUNT" --partition=spgpu --gres=gpu:1 --cpus-per-task=4 \
  --mem=24G --time=00:30:00 --output="$WORK/smoke-%j.out" \
  --wrap="\"$PYTHON\" analyze_vidmuse.py analyze --data \"$WORK/data\" --limit 1 --output \"$WORK/smoke\" --music-repo \"$WORK/music_generate\" --cache \"$WORK/hf-cache\" --offline"
```

After reviewing the smoke output, download the remaining selected pairs and
submit the pilot. The downloader reuses files from the smoke step. Both commands
default to 50 pairs. Use a new output directory for each analysis run.

```bash
"$PYTHON" analyze_vidmuse.py download --data "$WORK/data"
sbatch --account="$ACCOUNT" --partition=spgpu --gres=gpu:1 --cpus-per-task=4 \
  --mem=24G --time=02:00:00 --output="$WORK/pilot-%j.out" \
  --wrap="\"$PYTHON\" analyze_vidmuse.py analyze --data \"$WORK/data\" --output \"$WORK/pilot\" --music-repo \"$WORK/music_generate\" --cache \"$WORK/hf-cache\" --offline"
```

## Method

```mermaid
flowchart TD
    V[Video frames] --> C[CIELAB mean and histogram]
    C --> E[Adjacent-frame distances]
    W[Music WAV] --> M[MusicFM layer 7]
    M --> D[Adjacent-feature cosine distance]
    E --> A[Shared time grid and smoothing]
    D --> A
    A --> P[Pearson by pair and shift]
```

Frames are resized proportionally to fit within 160 × 160 pixels and converted
from sRGB to eight-bit CIELAB (D50) with Pillow ImageCms. The mean-color curve
uses Euclidean distance. The color-distribution curve uses Hellinger distance
between normalized 8 × 8 × 8 histograms with fixed bins.

MusicFM-MSD encodes 24 kHz mono audio at 25 Hz. Both modalities use the
midpoints of adjacent observations, with zero time at the first decoded
observation. The pilot assumes the published MP4 and WAV starts correspond.
It records durations and original presentation timestamps for inspection and
uses only their overlapping time support. Curves are standardized, linearly
interpolated to 25 Hz, and smoothed with a 31-point Hann window.

Pearson correlations use fixed video anchors across shifts
−2, −1, −0.5, 0, +0.5, +1, and +2 seconds. Positive shifts compare color
with later music. At least five seconds of anchors must remain after trimming
two seconds at each end. Mean absolute Pearson averages the per-pair absolute
correlations. Shifts provide descriptive controls for timing.

## Outputs

| File | Contents |
| --- | --- |
| `sample.json` | Dataset revision and selected pair IDs |
| `dataset.csv`, `duration_summary.csv` | Media formats, durations, duration differences, and decoded starts |
| `*_raw.npz` | Midpoint times and raw color and music event curves |
| `scores.csv`, `summary.csv` | Per-pair signed and absolute Pearson, plus shift summaries for each method and the shared cohort |
| `event_curves.png`, `pearson_distribution.png`, `temporal_shift.png` | Curve examples, zero-shift distribution, and shift comparison |
| `counts.json`, `failures.csv` | Decode and score coverage, plus per-pair failure reasons |

Download errors are written to `data/download_failures.csv`. Decode failures,
near-constant curves, short time support, and encoder OOM are reported with
their pair IDs. Use the shared cohort at shift zero to compare the two color
methods on identical samples.

## Full benchmark and chance-level controls

On the Great Lakes login node, update the existing coursework checkout and run:

```bash
cd /scratch/cse584w26_class_root/cse584w26_class/xvming/vidmuse507/coursework
git pull --ff-only
bash final_project/submit_vidmuse_full.sh
```

The launcher uses the existing Python environment, MusicFM weights and revision
of the data. It downloads missing files into the original data directory and
keeps every existing nonempty MP4 and WAV. It reuses the first 50 feature
archives if the original pilot metadata and archives are present. It processes
the remaining clips in 25-pair GPU shards and submits a dependent CPU job.
The launcher prints both job IDs and the results directory.

`controls/coverage.json` records missing curves and onset extraction failures.
Check the GPU shard logs and `failures.csv` files for individual failures.
`paired_controls.csv` reports matched and mismatch scores per target clip.
Each target is compared with up to 20 other soundtracks of similar duration
(duration ratio no more than 1.25). The seven lag scores and the mismatched
comparisons use identical video anchors for that target. The summary gives
clip-level bootstrap intervals for signed correlation differences conditional
on the available donor library. It reports absolute correlation descriptively.
The 20-second window and spectral-flux onset analyses are sensitivity checks.
Whole-overlap scores can differ from the original pilot because additional
donor curves constrain the common time interval. Generation is a stretch goal.
