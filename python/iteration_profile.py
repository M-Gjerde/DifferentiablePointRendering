"""Wall-time attribution for the viewer's synchronized native training timers."""
from collections import Counter
import time


def stage_times(timers, step_ms):
    """Split nested totals once, including repeated records for multiple cameras."""
    ms = Counter()
    for timer in timers:
        ms[timer["name"]] += timer["duration_ms"]
    paths = ms["Forward paths: transport"] + ms["Forward paths: hybrid continuation"]
    replay = ms["Adjoint: path replay"]
    stages = {
        "Forward paths": paths,
        "Other forward work": ms["Rendering time"] - paths,
        "Loss and cotangents": ms["Training: loss and cotangents"],
        "Path replay": replay,
        "Other adjoint work": ms["Adjoint pass total"] - replay,
        "Regularizers": ms["Surface regularizer backward total"],
        "Densification statistics": ms["Training: densification statistics"],
        "Optimizer": ms["Device optimizer: parameter update"],
        "BVH refit": ms["Device optimizer: point BVH refit"],
        "Readback": ms["Training: loss readback"],
    }
    stages.update({name: duration for name, duration in ms.items() if name.startswith("MLS: ")})
    # Older profiles and the direct integrator may omit these child timers.
    for parent, label, timer in (
        ("Other forward work", "Coverage and gather", "Forward paths: coverage and gather"),
        ("Other forward work", "Postprocessing", "Forward paths: postprocess"),
        ("Other adjoint work", "Coverage adjoint", "Adjoint: coverage"),
        ("Other adjoint work", "Clear gradients", "Adjoint setup: clear point gradients"),
    ):
        if timer in ms:
            stages[label] = ms[timer]
            stages[parent] -= ms[timer]
    stages["Other step work"] = step_ms - sum(stages.values())
    return dict(sorted(stages.items(), key=lambda item: -item[1]))


def profiled_step(renderer, cameras, options, iteration):
    renderer.set_profiling_enabled(timers=True, counters=False)
    try:
        renderer.reset_profiling_stats()
        start = time.perf_counter()
        result = renderer.render_training_step(cameras, options)
        elapsed = 1000 * (time.perf_counter() - start)
        profile = renderer.get_profiling_stats()
    finally:
        renderer.set_profiling_enabled(timers=False, counters=False)
    return result, dict(iteration=iteration, cameras=cameras, scene=profile["scene"],
                        step_ms=elapsed, stages_ms=stage_times(profile["timers"], elapsed),
                        timers=profile["timers"])


def summarize(records, skip=0):
    """Compute throughput from total time and stage shares from total milliseconds."""
    import math
    import statistics

    durations = []
    sums = Counter()
    for row in records:
        if row.get("iteration", 0) < 1:
            continue
        if skip:
            skip -= 1
            continue
        durations.append(row.get("iteration_ms", row["step_ms"]))
        if "stages_ms" in row:
            sums.update(row["stages_ms"])
        elif "timers" in row:
            sums.update(stage_times(row["timers"], row["step_ms"]))
    if not durations:
        raise ValueError("No measured iterations")
    n = len(durations)
    total = sum(durations)
    durations.sort()
    rank = 0.95 * (n - 1)
    lo, hi = durations[math.floor(rank)], durations[math.ceil(rank)]
    return dict(steps=n, mean_ms=total/n, median_ms=statistics.median(durations),
                p95_ms=lo + (hi-lo)*(rank % 1), iterations_per_second=1000*n/total,
                stages={key: {"mean_ms": v/n, "percent": 100*v/total} for key, v in sums.most_common()})


def summarize_training(rows, skip=0, window=32):
    """Use cumulative elapsed time to include work between adjacent training updates."""
    import math

    if skip < 0 or window < 1:
        raise ValueError("Expected a nonnegative skip and a positive window")
    end = [0.]
    counts = []
    previous = None
    for row in rows:
        step, seconds = int(row["iteration"]), float(row["total_time_sec"])
        if previous is not None and step != previous + 1:
            raise ValueError("Expected consecutive training iterations")
        if not math.isfinite(seconds) or seconds <= end[-1]:
            raise ValueError("Expected increasing elapsed times")
        end.append(seconds)
        counts.append(int(row["num_points"]))
        previous = step
    end, counts = end[skip:], counts[skip:]
    stats = summarize(dict(iteration=i, step_ms=1000*(end[i]-end[i-1])) for i in range(1, len(end)))
    del stats["stages"]
    window = min(len(counts), window)
    slowest = max(end[i]-end[i-window] for i in range(window, len(end)))
    return dict(**stats, min_points=min(counts), max_points=max(counts),
                window_steps=window, min_window_iterations_per_second=window/slowest)


if __name__ == "__main__":
    import argparse
    import csv
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="Iteration profile JSONL or training metrics.csv")
    parser.add_argument("--skip", type=int, default=0, help="Exclude this many measured updates per file")
    parser.add_argument("--window", type=int, default=32, help="Rolling window length for metrics.csv")
    args = parser.parse_args()
    if args.skip < 0 or args.window < 1:
        parser.error("--skip must be nonnegative and --window must be positive")
    for path in args.files:
        with path.open() as source:
            if path.suffix == ".csv":
                result = summarize_training(csv.DictReader(source), args.skip, args.window)
            else:
                result = summarize((json.loads(line) for line in source), args.skip)
        print(json.dumps({"path": str(path), **result}, indent=2))
