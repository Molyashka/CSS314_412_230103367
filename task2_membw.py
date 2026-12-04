
import math
import time
import hashlib
import statistics
import subprocess
import multiprocessing as mp

from array import array
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from common import (
    WORKERS,
    worker_seed,
    telemetry,
    scaling_metrics,
    append_log
)

LOG_PATH = "logs/task2.jsonl"
TARGET_SECONDS = 150
SWEEPS = 40
TRIALS = 2
MASK = (1 << 64) - 1


def memory_worker(worker_id, size):
    start_ns = time.perf_counter_ns()

    seed = worker_seed(worker_id) & MASK
    buffer = array("Q", [seed]) * size

    stride = 8191

    while math.gcd(stride, size) != 1:
        stride += 2

    for sweep in range(SWEEPS):
        index = (seed + sweep) % size

        for _ in range(size):
            value = buffer[index]

            buffer[index] = (
                value * 6364136223846793005
                + index + sweep
            ) & MASK

            index = (index + stride) % size

    digest = hashlib.sha256(buffer).hexdigest()
    end_ns = time.perf_counter_ns()

    return {
        "worker_id": worker_id,
        "elements": size,
        "allocated_bytes": size * 8,
        "digest": digest,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "elapsed": (end_ns - start_ns) / 1e9,
        "telemetry": telemetry()
    }


def calibrate():
    ram = int(subprocess.check_output(
        ["sysctl", "-n", "hw.memsize"],
        text=True
    ).strip())

    max_size = int(ram * 0.35 / (8 * max(WORKERS)))
    size = 100000

    print("Starting memory calibration...", flush=True)

    for _ in range(8):
        result = memory_worker(0, size)
        elapsed = result["elapsed"]

        print(
            f"M1={size}, elapsed={elapsed:.3f}s",
            flush=True
        )

        if 135 <= elapsed <= 165:
            return size

        next_size = int(
            size * TARGET_SECONDS / max(elapsed, 0.001)
        )

        next_size = min(max_size, max(1, next_size))

        if next_size == size:
            break

        size = next_size

    raise RuntimeError(
        "Could not calibrate within the memory limit."
    )


def run_trial(p, size, trial):
    start_ns = time.perf_counter_ns()

    executor = ProcessPoolExecutor(
        max_workers=p,
        mp_context=mp.get_context("spawn")
    )

    setup_end = time.perf_counter_ns()

    futures = [
        executor.submit(memory_worker, i, size)
        for i in range(p)
    ]

    results = [f.result() for f in futures]
    executor.shutdown()

    parallel_end = time.perf_counter_ns()

    digest = hashlib.sha256(
        "".join(r["digest"] for r in results).encode()
    ).hexdigest()

    end_ns = time.perf_counter_ns()

    return {
        "p": p,
        "trial": trial,
        "M1": size,
        "sweeps": SWEEPS,
        "total_elements": p * size,
        "allocated_bytes": p * size * 8,
        "work_ratio": p,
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
        "worker_telemetry": results
    }


def main():
    print("=" * 65)
    print("TASK 2: MEMORY BANDWIDTH AND CACHE CONTENTION")
    print("=" * 65)

    if Path(LOG_PATH).exists():
        raise RuntimeError("Task 2 log already exists.")

    size = calibrate()
    baseline = None

    print(f"Calibrated M1={size}", flush=True)

    for p in WORKERS:
        records = []

        for trial in range(1, TRIALS + 1):
            print(
                f"Running p={p}, trial={trial}/{TRIALS}",
                flush=True
            )

            record = run_trial(p, size, trial)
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
                f"E={record['E_weak']:.6f} | "
                f"S={record['S_scaled']:.6f}",
                flush=True
            )

    print("TASK 2 COMPLETED")
    print(f"Results saved to {LOG_PATH}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
