
import math
import random
import time
import hashlib
import statistics
import multiprocessing as mp

from concurrent.futures import ProcessPoolExecutor

from common import (
    WORKERS,
    worker_seed,
    telemetry,
    scaling_metrics,
    append_log
)

LOG_PATH = "logs/task1.jsonl"
TARGET_SECONDS = 195
TRIALS = 3
PATH_STEPS = 16


def monte_carlo_worker(worker_id, samples):
    rng = random.Random(worker_seed(worker_id))

    start_ns = time.perf_counter_ns()
    total = 0.0
    dt = 1.0 / PATH_STEPS
    sqrt_dt = math.sqrt(dt)

    for _ in range(samples):
        x = 0.0
        integral = 0.0

        for _ in range(PATH_STEPS):
            x += rng.gauss(0.0, 1.0) * sqrt_dt
            integral += x * x * dt

        total += math.exp(-integral)

    end_ns = time.perf_counter_ns()

    return {
        "worker_id": worker_id,
        "samples": samples,
        "sum": total,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "elapsed": (end_ns - start_ns) / 1e9,
        "telemetry": telemetry()
    }


def calibrate():
    samples = 100000

    print("Starting calibration...", flush=True)

    while True:
        result = monte_carlo_worker(0, samples)
        elapsed = result["elapsed"]

        print(
            f"Samples={samples}, time={elapsed:.3f}s",
            flush=True
        )

        if 180 <= elapsed <= 210:
            return samples

        factor = TARGET_SECONDS / max(elapsed, 0.001)
        samples = max(1, int(samples * factor))


def run_trial(p, n1, trial):
    start_ns = time.perf_counter_ns()

    context = mp.get_context("spawn")

    executor = ProcessPoolExecutor(
        max_workers=p,
        mp_context=context
    )

    setup_end_ns = time.perf_counter_ns()

    futures = [
        executor.submit(monte_carlo_worker, i, n1)
        for i in range(p)
    ]

    results = [future.result() for future in futures]

    executor.shutdown(wait=True)

    parallel_end_ns = time.perf_counter_ns()

    total_sum = math.fsum(r["sum"] for r in results)
    estimate = total_sum / (p * n1)

    digest = hashlib.sha256(
        repr(
            [(r["worker_id"], r["sum"]) for r in results]
        ).encode()
    ).hexdigest()

    end_ns = time.perf_counter_ns()

    setup = (setup_end_ns - start_ns) / 1e9
    parallel = (parallel_end_ns - setup_end_ns) / 1e9
    reduce = (end_ns - parallel_end_ns) / 1e9

    return {
        "p": p,
        "trial": trial,
        "N1": n1,
        "total_samples": p * n1,
        "work_ratio": p,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "T_setup": setup,
        "T_parallel": parallel,
        "T_reduce": reduce,
        "T_p": (end_ns - start_ns) / 1e9,
        "estimate": estimate,
        "digest": digest,
        "parent_telemetry": telemetry(),
        "worker_pids": [
            r["telemetry"]["pid"] for r in results
        ],
        "worker_telemetry": results
    }


def main():
    print("=" * 65)
    print("TASK 1: MONTE CARLO WEAK SCALING")
    print("=" * 65)

    n1 = calibrate()

    print(f"Calibrated N1 = {n1}", flush=True)

    baseline = None

    for p in WORKERS:
        records = []

        for trial in range(1, TRIALS + 1):
            print(
                f"Running p={p}, trial={trial}/{TRIALS}",
                flush=True
            )

            record = run_trial(p, n1, trial)
            records.append(record)

            print(
                f"Completed in {record['T_p']:.3f}s",
                flush=True
            )

        if p == 1:
            baseline = statistics.median(
                r["T_p"] for r in records
            )

        for record in records:
            metrics = scaling_metrics(
                p,
                baseline,
                record["T_setup"],
                record["T_parallel"],
                record["T_reduce"]
            )

            record.update(metrics)
            append_log(LOG_PATH, record)

            print(
                f"p={p} | "
                f"T={record['T_p']:.3f}s | "
                f"E={record['E_weak']:.6f} | "
                f"S={record['S_scaled']:.6f}",
                flush=True
            )

    print("TASK 1 COMPLETED")
    print(f"Results saved to {LOG_PATH}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
