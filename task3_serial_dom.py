
import time
import hashlib
import statistics
import random
import struct
import multiprocessing as mp

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from common import (
    WORKERS,
    worker_seed,
    telemetry,
    scaling_metrics,
    append_log
)

LOG_PATH = "logs/task3.jsonl"
TARGET_SECONDS = 150
TRIALS = 2
HASH_ROUNDS = 32


def feature_worker(worker_id, count):
    start_ns = time.perf_counter_ns()

    rng = random.Random(worker_seed(worker_id))
    records = []

    for _ in range(count):
        candidate = rng.getrandbits(64)
        data = struct.pack(">Q", candidate)

        for _ in range(HASH_ROUNDS):
            data = hashlib.sha256(data).digest()

        if data[0] < 16:
            key = int.from_bytes(data[1:5], "big")
            feature = int.from_bytes(data[5:9], "big")

            records.append((key, feature))

    end_ns = time.perf_counter_ns()

    return {
        "worker_id": worker_id,
        "candidate_count": count,
        "records": records,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "elapsed": (end_ns - start_ns) / 1e9,
        "telemetry": telemetry()
    }


def merge_sort(items):
    if len(items) <= 1:
        return items

    middle = len(items) // 2

    left = merge_sort(items[:middle])
    right = merge_sort(items[middle:])

    merged = []
    i = j = 0

    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])

    return merged


def aggregate(results):
    unique = set()

    for result in results:
        unique.update(result["records"])

    ordered = merge_sort(list(unique))

    groups = {}

    for key, feature in ordered:
        groups.setdefault(key, []).append(feature)

    correlation = 0

    for values in groups.values():
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                correlation += values[i] * values[j]

    digest = hashlib.sha256()

    for key, feature in ordered:
        digest.update(struct.pack(">II", key, feature))

    digest.update(str(correlation).encode())

    return len(ordered), correlation, digest.hexdigest()


def calibrate():
    count = 20000

    print("Starting feature calibration...", flush=True)

    for _ in range(8):
        start = time.perf_counter()

        result = feature_worker(0, count)
        aggregate([result])

        elapsed = time.perf_counter() - start

        print(
            f"K1={count}, elapsed={elapsed:.3f}s",
            flush=True
        )

        if 135 <= elapsed <= 165:
            return count

        count = max(
            1,
            int(count * TARGET_SECONDS / max(elapsed, 0.001))
        )

    raise RuntimeError("Calibration did not converge.")


def run_trial(p, count, trial):
    start_ns = time.perf_counter_ns()

    executor = ProcessPoolExecutor(
        max_workers=p,
        mp_context=mp.get_context("spawn")
    )

    setup_end = time.perf_counter_ns()

    futures = [
        executor.submit(feature_worker, i, count)
        for i in range(p)
    ]

    results = [f.result() for f in futures]
    executor.shutdown()

    parallel_end = time.perf_counter_ns()

    unique_count, correlation, digest = aggregate(results)

    end_ns = time.perf_counter_ns()

    worker_data = []

    for result in results:
        worker_data.append({
            k: v for k, v in result.items()
            if k != "records"
        })

    return {
        "p": p,
        "trial": trial,
        "K1": count,
        "total_candidates": p * count,
        "work_ratio": p,
        "unique_count": unique_count,
        "correlation": correlation,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "T_setup": (setup_end - start_ns) / 1e9,
        "T_parallel": (parallel_end - setup_end) / 1e9,
        "T_reduce": (end_ns - parallel_end) / 1e9,
        "T_p": (end_ns - start_ns) / 1e9,
        "digest": digest,
        "parent_telemetry": telemetry(),
        "worker_pids": [
            r["telemetry"]["pid"] for r in results
        ],
        "worker_telemetry": worker_data
    }


def main():
    print("=" * 65)
    print("TASK 3: SERIAL AGGREGATION")
    print("=" * 65)

    if Path(LOG_PATH).exists():
        raise RuntimeError("Task 3 log already exists.")

    count = calibrate()
    baseline = None

    print(f"Calibrated K1={count}", flush=True)

    for p in WORKERS:
        records = []

        for trial in range(1, TRIALS + 1):
            print(
                f"Running p={p}, trial={trial}/{TRIALS}",
                flush=True
            )

            record = run_trial(p, count, trial)
            records.append(record)

            print(
                f"Completed: {record['T_p']:.3f}s",
                flush=True
            )

        if p == 1:
            baseline = statistics.median(
                r["T_p"] for r in records
            )

        for record in records:
            record.update(scaling_metrics(
                p,
                baseline,
                record["T_setup"],
                record["T_parallel"],
                record["T_reduce"]
            ))

            append_log(LOG_PATH, record)

            print(
                f"p={p} | "
                f"T={record['T_p']:.3f}s | "
                f"Reduce={record['T_reduce']:.3f}s | "
                f"Alpha={record['alpha_p']:.6f} | "
                f"S={record['S_scaled']:.6f}",
                flush=True
            )

    print("TASK 3 COMPLETED")
    print(f"Results saved to {LOG_PATH}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
