
import os
import time
import json
import hashlib
import resource
import getpass
import statistics

from concurrent.futures import (
    ThreadPoolExecutor,
    ProcessPoolExecutor,
)

LOG = "logs/task1.jsonl"

SEED = int(
    hashlib.sha256(
        f"{os.uname().nodename}:{getpass.getuser()}".encode()
    ).hexdigest(), 16
)

MOD = 1000000007
WORKERS = [1, 2, 4, 8]
TRIALS = 3


def telemetry():
    usage = resource.getrusage(resource.RUSAGE_SELF)

    return {
        "pid": os.getpid(),
        "perf_counter_ns": time.perf_counter_ns(),
        "process_time_ns": time.process_time_ns(),
        "voluntary_switches": usage.ru_nvcsw,
        "involuntary_switches": usage.ru_nivcsw,
    }


def kernel(bounds):
    start, end = bounds
    before = telemetry()
    result = 0

    for i in range(start, end):
        x = (SEED + i * 7919) % MOD

        for j in range(64):
            x = (x * x + j + 17) % MOD

        result = (result + x) % MOD

    after = telemetry()

    return result, {
        "pid": os.getpid(),
        "before": before,
        "after": after,
    }


def partition(n, p):
    return [
        (n * i // p, n * (i + 1) // p)
        for i in range(p)
    ]


def benchmark(n, p, mode):
    before = telemetry()
    start = time.perf_counter_ns()

    if mode == "serial":
        results = [kernel((0, n))]
    else:
        executor = (
            ThreadPoolExecutor
            if mode == "thread"
            else ProcessPoolExecutor
        )

        with executor(max_workers=p) as pool:
            results = list(pool.map(kernel, partition(n, p)))

    elapsed = (time.perf_counter_ns() - start) / 1e9

    value = sum(r[0] for r in results) % MOD

    digest = hashlib.sha256(
        str(value).encode()
    ).hexdigest()

    return {
        "task": 1,
        "mode": mode,
        "p": p,
        "n": n,
        "wall_seconds": elapsed,
        "sha256": digest,
        "parent_before": before,
        "parent_after": telemetry(),
        "worker_pids": sorted({
            r[1]["pid"] for r in results
        }),
        "worker_telemetry": [r[1] for r in results],
    }


def calibrate(target=780):
    n = 10000

    while True:
        start = time.perf_counter()
        kernel((0, n))
        elapsed = time.perf_counter() - start

        if elapsed >= 2:
            break

        n *= 2

    estimated = max(1, int(n * target / elapsed))

    print("Calibration sample:", n)
    print("Sample seconds:", elapsed)
    print("Estimated N:", estimated)

    return estimated


def save(record):
    with open(LOG, "a") as f:
        f.write(json.dumps(record) + "\n")

    print(
        f"{record['mode']:8s} "
        f"p={record['p']} "
        f"T={record['wall_seconds']:.3f}s "
        f"S={record['speedup']:.4f} "
        f"E={record['efficiency']:.4f} "
        f"e={record['karp_flatt']}",
        flush=True,
    )


def metrics(record, t1):
    p = record["p"]
    speedup = t1 / record["wall_seconds"]

    record["T1"] = t1
    record["speedup"] = speedup
    record["efficiency"] = speedup / p

    record["karp_flatt"] = (
        (1 / speedup - 1 / p) / (1 - 1 / p)
        if p > 1 else None
    )

    return record


def main():
    os.makedirs("logs", exist_ok=True)

    if os.path.exists(LOG):
        raise SystemExit(
            "Log already exists. Preserve it before a new run."
        )

    n = calibrate()

    baseline = []

    for trial in range(TRIALS):
        record = benchmark(n, 1, "serial")
        record["trial"] = trial + 1
        baseline.append(record)

    t1 = statistics.median(
        r["wall_seconds"] for r in baseline
    )

    expected_hash = baseline[0]["sha256"]

    for record in baseline:
        assert record["sha256"] == expected_hash
        save(metrics(record, t1))

    for mode in ["thread", "process"]:
        for p in [2, 4, 8]:
            for trial in range(TRIALS):
                record = benchmark(n, p, mode)
                record["trial"] = trial + 1

                assert record["sha256"] == expected_hash

                save(metrics(record, t1))

    print("Task 1 completed.")


if __name__ == "__main__":
    main()
