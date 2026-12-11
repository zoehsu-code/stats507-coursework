"""Evaluate full VidMuse event curves with matched, mismatched, and lag controls."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from analyze_vidmuse import COUNT, DATASET, REVISION, write_csv

METHODS = ("lab_mean", "lab_histogram")
RATE = 25
LAGS = (-2, -1, -.5, 0, .5, 1, 2)
SECONDS = 20
WINDOW = 31


def load_curves(roots, manifest_ids):
    records = {}
    for root in roots:
        catalog = root / "dataset.csv"
        if not catalog.is_file():
            continue
        with catalog.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["id"]
                path = root / f"{key}_raw.npz"
                if key not in manifest_ids or not path.is_file():
                    continue
                if key in records:
                    raise ValueError(f"Duplicate curve: {key}")
                with np.load(path) as data:
                    records[key] = (float(row["music_seconds"]), dict(data))
    return records


def grid_curve(values, times, smooth):
    grid = np.arange(int(np.ceil(times[0] * RATE)),
                     int(np.floor(times[-1] * RATE)) + 1) / RATE
    z = (values - values.mean()) / max(values.std(), 1e-8)
    sampled = np.interp(grid, times, z)
    return grid, smooth(sampled, WINDOW)


def audio_flux(path, load_audio):
    """Positive log spectral flux on a 25 Hz grid from 24 kHz mono audio."""
    waveform, metadata = load_audio(path)
    size, hop = 2048, 960
    frames = np.lib.stride_tricks.sliding_window_view(waveform, size)[::hop]
    spectrum = np.log1p(np.abs(np.fft.rfft(frames * np.hanning(size), axis=1)))
    flux = np.maximum(np.diff(spectrum, axis=0), 0).mean(axis=1)
    times = (np.arange(len(flux)) * hop + (size - 1 + hop) / 2) / 24000
    return flux, times, metadata["duration"]


def correlation(video, audio):
    if video.std() < 1e-8 or audio.std() < 1e-8:
        return np.nan
    return float(np.corrcoef(video, audio)[0, 1])


def score(video, music, candidates, rng):
    # Use the same anchors for every comparison, with no extrapolation.
    start = max(video[0][0], music[0][0] + 2, *(x[0][0] for x in candidates))
    end = min(video[0][-1], music[0][-1] - 2, *(x[0][-1] for x in candidates))
    keep = (video[0] >= start) & (video[0] <= end)
    times, values = video[0][keep], video[1][keep]
    if len(times) < SECONDS * RATE:
        return []
    native = np.interp(times, *music)
    mismatched = [np.interp(times, *x) for x in candidates]
    shifted = [np.interp(times + lag, *music) for lag in LAGS]
    # A short-window sensitivity check using identical anchors in each condition.
    length = SECONDS * RATE
    start_index = int(rng.integers(len(times) - length + 1))
    short = slice(start_index, start_index + length)
    result = []
    for name, selection in (("whole_overlap", slice(None)), ("20s_window", short)):
        anchor = values[selection]
        aligned = correlation(anchor, native[selection])
        cross = [correlation(anchor, x[selection]) for x in mismatched]
        lags = [correlation(anchor, x[selection]) for x in shifted]
        valid_cross = np.isfinite(cross)
        if not np.isfinite(aligned) or not valid_cross.any() or not np.isfinite(lags).all():
            continue
        cross = np.asarray(cross)[valid_cross]
        result.append((name, aligned, cross, lags, len(anchor)))
    return result


def run(args):
    sys.path.insert(0, str(args.music_repo.resolve()))
    from video_event_curve.event_curve import hann_smooth

    sample = json.loads((args.data / "sample.json").read_text())
    manifest = {pair["id"]: pair for pair in sample["pairs"]}
    if (sample["dataset"], sample["revision"], len(manifest)) != (DATASET, REVISION, COUNT):
        raise ValueError("Expected the pinned 300-pair benchmark manifest")
    records = load_curves(args.curves, manifest)
    missing = sorted(set(manifest) - records.keys())
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, shifts, problems = [], [], []
    features = {"musicfm": {}, "onset_flux": {}}
    if args.onsets:
        from music_event_curve.audio_io import load_audio
    for key, (duration, raw) in records.items():
        keep = raw["music_times"] < duration
        features["musicfm"][key] = grid_curve(raw["music"][keep], raw["music_times"][keep], hann_smooth)
        if args.onsets:
            try:
                values, times, _ = audio_flux(args.data / manifest[key]["music"], load_audio)
                features["onset_flux"][key] = grid_curve(values, times, hann_smooth)
            except (OSError, ValueError) as error:
                problems.append({"id": key, "reason": str(error)})
    for feature, audio in features.items():
        for key in sorted(audio):
            duration, raw = records[key]
            pool = sorted((other for other in audio if other != key and
                           audio[other][0][-1] >= 22 and
                           abs(np.log(records[other][0] / duration)) <= np.log(1.25)),
                          key=lambda other: (abs(np.log(records[other][0] / duration)), other))
            if not pool:
                continue
            pool = pool[:20]
            peers = [audio[other] for other in pool]
            window_seed = int(rng.integers(2**32))
            for method in METHODS:
                visual = grid_curve(raw[method], raw["color_times"], hann_smooth)
                for scope, matched, cross, lag_scores, anchors in score(
                        visual, audio[key], peers, np.random.default_rng(window_seed)):
                    mean_cross = float(cross.mean())
                    rows.append(dict(id=key, audio_feature=feature, method=method, scope=scope,
                                     matched_r=matched, mismatched_r=mean_cross, delta_r=matched - mean_cross,
                                     matched_abs_r=abs(matched), mismatched_abs_r=np.abs(cross).mean(),
                                     donors=len(cross), candidate_ids=" ".join(pool), anchors=anchors))
                    shifts.extend(dict(id=key, audio_feature=feature, method=method, scope=scope,
                                       lag=lag, r=value) for lag, value in zip(LAGS, lag_scores))
    (args.output / "coverage.json").write_text(json.dumps(dict(
        requested=COUNT, extracted=len(records), missing_curves=missing,
        onset_failures=problems, seed=args.seed), indent=2) + "\n")
    if not rows:
        raise ValueError("No valid matched/mismatched comparisons")
    write_csv(args.output / "paired_controls.csv", rows, list(rows[0]))
    write_csv(args.output / "lag_scores.csv", shifts, list(shifts[0]))
    summary = []
    for feature, method, scope in sorted({(r["audio_feature"], r["method"], r["scope"]) for r in rows}):
        group = [r for r in rows if (r["audio_feature"], r["method"], r["scope"]) == (feature, method, scope)]
        delta = np.array([r["delta_r"] for r in group])
        # Resample target clips, conditional on the fixed donor library.
        boot = rng.choice(delta, size=(5000, len(delta)), replace=True).mean(axis=1)
        lo, hi = np.quantile(boot, [.025, .975])
        summary.append(dict(audio_feature=feature, method=method, scope=scope, n=len(delta),
                            mean_matched_r=np.mean([r["matched_r"] for r in group]),
                            mean_mismatched_r=np.mean([r["mismatched_r"] for r in group]),
                            mean_delta_r=delta.mean(), ci_low=lo, ci_high=hi,
                            mean_matched_abs_r=np.mean([r["matched_abs_r"] for r in group]),
                            mean_mismatched_abs_r=np.mean([r["mismatched_abs_r"] for r in group])))
    write_csv(args.output / "control_summary.csv", summary, list(summary[0]))
    lag_summary = []
    for feature, method, scope, lag in sorted({
            (r["audio_feature"], r["method"], r["scope"], r["lag"]) for r in shifts}):
        values = np.array([r["r"] for r in shifts if
                           (r["audio_feature"], r["method"], r["scope"], r["lag"]) ==
                           (feature, method, scope, lag)])
        lag_summary.append(dict(audio_feature=feature, method=method, scope=scope, lag=lag,
                                n=len(values), mean_r=values.mean(), mean_abs_r=np.abs(values).mean()))
    write_csv(args.output / "lag_summary.csv", lag_summary, list(lag_summary[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "output", "music-repo"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--curves", type=Path, nargs="+", required=True)
    parser.add_argument("--onsets", action="store_true")
    parser.add_argument("--seed", type=int, default=507)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
