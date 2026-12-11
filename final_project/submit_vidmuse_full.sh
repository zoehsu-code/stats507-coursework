#!/usr/bin/env bash
# Run on the Great Lakes login node after pulling the coursework repository.
set -euo pipefail
WORK=${WORK:-/scratch/cse584w26_class_root/cse584w26_class/xvming/vidmuse507}
ACCOUNT=${ACCOUNT:-cse584w26_class}
PROJECT_DIR=$(cd "$(dirname "$0")" && pwd)
PYTHON="$WORK/venv/bin/python"
PILOT="$WORK/pilot-20261124-223827"
RUN="$WORK/full-$(date +%Y%m%d-%H%M%S)"
mkdir "$RUN"

"$PYTHON" -u "$PROJECT_DIR/analyze_vidmuse.py" download --data "$WORK/data" --limit 300

first_shard=0
if "$PYTHON" - "$PILOT" "$WORK/data/sample.json" <<'PY'
import csv
import json
import sys
from pathlib import Path

pilot, manifest = map(Path, sys.argv[1:])
ids = [p["id"] for p in json.loads(manifest.read_text())["pairs"][:50]]
metadata = pilot / "dataset.csv"
if not metadata.is_file():
    sys.exit(1)
with metadata.open() as stream:
    decoded = {row["id"] for row in csv.DictReader(stream)}
for key in ids:
    if key not in decoded or not (pilot / f"{key}_raw.npz").is_file():
        sys.exit(1)
PY
then
  first_shard=2
fi
printf 'Run directory: %s\nFirst shard: %s\n' "$RUN" "$first_shard"

gpu_job=$(sbatch --parsable --account="$ACCOUNT" --partition=spgpu --gres=gpu:1 \
  --cpus-per-task=4 --mem=24G --time=03:00:00 --job-name=vidmuse-curves \
  --array="${first_shard}-11%3" --output="$RUN/gpu-%A_%a.out" \
  --wrap="\"$PYTHON\" -u \"$PROJECT_DIR/analyze_vidmuse.py\" analyze \
    --data \"$WORK/data\" --offset \$((25 * SLURM_ARRAY_TASK_ID)) --limit 25 \
    --output \"$RUN/shard-\$SLURM_ARRAY_TASK_ID\" --music-repo \"$WORK/music_generate\" \
    --cache \"$WORK/hf-cache\" --offline")
gpu_job=${gpu_job%%;*}
printf 'GPU array: %s\n' "$gpu_job"

pilot_arg=""
if [[ "$first_shard" == 2 ]]; then
  pilot_arg="\"$PILOT\""
fi
# afterany permits a results/coverage report if an individual shard fails.
cpu_job=$(sbatch --parsable --account="$ACCOUNT" --partition=standard --cpus-per-task=4 \
  --mem=24G --time=03:00:00 --job-name=vidmuse-controls \
  --dependency="afterany:$gpu_job" --output="$RUN/cpu-%j.out" \
  --wrap="\"$PYTHON\" -u \"$PROJECT_DIR/benchmark_controls.py\" \
    --data \"$WORK/data\" --music-repo \"$WORK/music_generate\" \
    --output \"$RUN/controls\" --curves $pilot_arg \"$RUN\"/shard-* --onsets")
printf 'CPU analysis job: %s\nResults: %s/controls\n' "$cpu_job" "$RUN"
