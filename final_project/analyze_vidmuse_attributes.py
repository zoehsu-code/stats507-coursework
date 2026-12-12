"""VidMuse global and local attributes plus event timing. CPU only."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyloudnorm
from PIL import ImageCms
from scipy.signal import find_peaks
from scipy.stats import rankdata

from analyze_vidmuse import write_csv
from benchmark_controls import LAGS, RATE, audio_flux, grid_curve, load_curves, score


def measure_video(path, load_video, transform):
    reader = load_video(path)
    times, levels = [], []
    last_bin = -1
    for frame, time in reader.extract_frames():
        slot = int(time * 2)
        if slot == last_bin:
            continue
        last_bin = slot
        frame.thumbnail((160, 160))
        times.append(time)
        levels.append(np.asarray(ImageCms.applyTransform(frame, transform))[..., 0].mean() * 100 / 255)
    t, x = np.asarray(times), np.asarray(levels)
    if len(t) < 3:
        raise ValueError("Too few video samples")
    w = np.diff(np.r_[t, reader.metadata["duration"]])
    mean = np.average(x, weights=w)
    return (t, x), mean, np.average((x - mean)**2, weights=w)


def measure_audio(path, load_audio):
    y, metadata = load_audio(path)
    loudness = pyloudnorm.Meter(24000).integrated_loudness(y)
    if not np.isfinite(loudness):
        raise ValueError("Undefined integrated loudness")
    start = np.arange(0, len(y) - 9600 + 1, 960)
    energy = np.r_[0., np.cumsum(np.square(y, dtype=np.float64))]
    rms = 10 * np.log10(np.maximum((energy[start + 9600] - energy[start]) / 9600, 1e-12))
    rms_t = (start + 4799.5) / 24000
    frames = np.lib.stride_tricks.sliding_window_view(y, 2048)[::960]
    frequencies = np.fft.rfftfreq(2048, 1 / 24000)
    cents = []
    for i in range(0, len(frames), 512):
        batch = frames[i:i + 512]
        batch = batch[np.mean(np.square(batch), axis=1) > 1e-6]
        spec = np.abs(np.fft.rfft(batch * np.hanning(2048), axis=1))
        cents.extend(spec @ frequencies / spec.sum(axis=1))
    if not cents:
        raise ValueError("No non-silent spectral windows")
    flux, ft, _ = audio_flux(path, lambda _: (y, metadata))
    return loudness, np.median(cents), (rms_t, rms), (ft, flux)


def correlation(x, y, ranked=False):
    if ranked:
        x, y = rankdata(x, axis=-1), rankdata(y, axis=-1)
    x, y = x - x.mean(axis=-1, keepdims=True), y - y.mean(axis=-1, keepdims=True)
    denom = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    return np.divide((x * y).sum(axis=-1), denom, out=np.full_like(denom, np.nan), where=denom > 0)


def interval(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return np.quantile(values, [.025, .975]) if len(values) else (np.nan, np.nan)


def global_scores(rows, rng):
    light = np.array([r["mean_L"] for r in rows])
    order = np.argsort([r["seconds"] for r in rows], kind="stable")
    groups = np.array_split(order, max(1, len(rows) // 10))
    indices = rng.integers(len(rows), size=(5000, len(rows)))
    shuffle = np.tile(np.arange(len(rows)), (5000, 1))
    for permutation in shuffle:
        for group in groups:
            chain = rng.permutation(group)
            permutation[chain] = np.roll(chain, 1)
    for feature in ("lufs_mono", "median_centroid_hz"):
        audio = np.array([r[feature] for r in rows])
        for ranked in (False, True):
            observed = correlation(light, audio, ranked).item()
            lo, hi = interval(correlation(light[indices], audio[indices], ranked))
            null = correlation(light, audio[shuffle], ranked)
            null_lo, null_hi = interval(null)
            yield dict(feature=feature, metric="spearman" if ranked else "pearson",
                       n=len(rows), matched=observed, ci_low=lo, ci_high=hi,
                       mismatch_mean=np.nanmean(null), mismatch_q025=null_lo, mismatch_q975=null_hi)


def peaks(curve):
    index, _ = find_peaks(curve[1], prominence=.5, distance=5)
    return curve[0][index]


def event_scores(color, original, peers):
    start = max(original[0][0] + .5, *(x[0][0] for x in peers))
    end = min(original[0][-1] - .5, *(x[0][-1] for x in peers))
    anchors = peaks(color)
    anchors = anchors[(anchors >= start + .5) & (anchors <= end - .5)]
    if not len(anchors):
        return None

    def distances(curve, lag):
        events = peaks(curve)
        events = events[(events >= start + lag) & (events <= end + lag)]
        if not len(events):
            return np.full(len(anchors), np.inf)
        right = np.searchsorted(events, anchors + lag)
        left_events = events[np.maximum(right - 1, 0)]
        right_events = events[np.minimum(right, len(events) - 1)]
        return np.minimum(abs(left_events - anchors - lag), abs(right_events - anchors - lag))

    matched = distances(original, 0)
    cross = np.array([distances(c, 0) for c in peers])
    shifted = np.array([distances(original, lag) for lag in (-.5, .5)])
    return dict(events=len(anchors), matched_hit=np.mean(matched <= .5),
                mismatch_hit=np.mean(cross <= .5), shifted_hit=np.mean(shifted <= .5),
                median_distance_s=np.median(matched))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "output", "music-repo"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--curves", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.music_repo.resolve()))
    from music_event_curve.audio_io import load_audio
    from video_event_curve.event_curve import hann_smooth
    from video_event_curve.video_io import load_video

    manifest = {p["id"]: p for p in json.loads((args.data / "sample.json").read_text())["pairs"]}
    prior = load_curves(args.curves, manifest)
    transform = ImageCms.buildTransform(
        ImageCms.createProfile("sRGB"), ImageCms.createProfile("LAB"), "RGB", "LAB"
    )
    args.output.mkdir(parents=True)
    rng = np.random.default_rng(507)
    rows, failures, local, events = [], [], [], []
    curves = {}
    for key, (seconds, raw) in sorted(prior.items()):
        pair = manifest[key]
        try:
            visual, mean, variance = measure_video(args.data / pair["video"], load_video, transform)
            lufs, centroid, rms, flux = measure_audio(args.data / pair["music"], load_audio)
        except (ValueError, OSError) as exc:
            failures.append(dict(id=key, error=str(exc)))
            continue
        rows.append(dict(id=key, seconds=seconds, mean_L=mean, within_L_var=variance,
                         lufs_mono=lufs, median_centroid_hz=centroid))
        curves[key] = (visual, rms, grid_curve(raw["lab_histogram"], raw["color_times"], hann_smooth),
                       grid_curve(flux[1], flux[0], hann_smooth))
        print("Extracted", key, flush=True)

    write_csv(args.output / "failures.csv", failures, ["id", "error"])
    if len(rows) < 3:
        raise ValueError("Too few eligible clips")
    for key, (visual, rms, color, flux) in curves.items():
        seconds = prior[key][0]
        distance = {j: abs(np.log(prior[j][0] / seconds)) for j in curves if j != key}
        donors = sorted((j for j in distance if distance[j] <= np.log(1.25)),
                        key=lambda j: (distance[j], j))[:20]
        if not donors:
            continue
        t = np.arange(int(np.ceil(visual[0][0] * RATE)), int(np.floor(visual[0][-1] * RATE)) + 1) / RATE
        comparisons = score((t, np.interp(t, *visual)), rms, [curves[j][1] for j in donors], rng)
        for scope, matched, cross, lags, n in comparisons:
            if scope == "whole_overlap":
                local.append(dict(id=key, matched=matched, mismatch=cross.mean(),
                                  delta=matched - cross.mean(), anchors=n,
                                  **{f"r_{lag:g}": r for lag, r in zip(LAGS, lags)}))
        timing = event_scores(color, flux, [curves[j][3] for j in donors])
        if timing:
            events.append(dict(id=key, **timing))

    summaries = []
    contrasts = {"local_match_minus_mismatch": [r["delta"] for r in local],
                 "event_match_minus_mismatch": [r["matched_hit"]-r["mismatch_hit"] for r in events],
                 "event_match_minus_shift": [r["matched_hit"]-r["shifted_hit"] for r in events]}
    contrasts.update({f"local_zero_minus_{lag:g}": [r["r_0"]-r[f"r_{lag:g}"] for r in local]
                      for lag in LAGS if lag})
    for name, values in contrasts.items():
        if values:
            lo, hi = interval(rng.choice(values, size=(5000, len(values))).mean(axis=1))
            summaries.append(dict(metric=name, n=len(values), mean=np.mean(values), ci_low=lo, ci_high=hi))
    for name, values in (("video_level_features", rows), ("global_summary", list(global_scores(rows, rng))),
                         ("local_attributes", local), ("event_timing", events), ("local_summary", summaries)):
        if values:
            write_csv(args.output / f"{name}.csv", values, list(values[0]))
    (args.output / "coverage.json").write_text(json.dumps(dict(
        manifest=len(manifest), prior_curves=len(prior), global_attributes=len(rows),
        local_attributes=len(local), event_timing=len(events),
        between_lightness_variance=float(np.var([r["mean_L"] for r in rows])),
        mean_within_lightness_variance=float(np.mean([r["within_L_var"] for r in rows]))), indent=2))


if __name__ == "__main__":
    main()
