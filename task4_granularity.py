
import os
import time
import json
import hashlib
import statistics
import multiprocessing as mp

from task2_ipc import telemetry

LOG = "logs/task4.jsonl"
TARGET = 240
MOD = 1000000007


def compute(item):
    index, iterations = item
    x = (index + 17) % MOD

    for j in range(iterations):
        x = (x * x + j + 13) % MOD

    return index, x


def compute_block(items):
    before = telemetry()
    results = [compute(item) for item in items]

    return results, {
        "pid": os.getpid(),
        "before": before,
        "after": telemetry(),
    }


def make_workload(m):
    tasks = []

    for i in range(m):
        position = i / max(1, m - 1)

        iterations = int(
            200 + 50000 * position ** 12
        )

        tasks.append((i, iterations))

    return tasks


def calibrate():
    sample = make_workload(1000)

    start = time.perf_counter()

    for item in sample:
        compute(item)

    elapsed = time.perf_counter() - start

    return max(
        1000,
        int(1000 * TARGET / elapsed)
    )


def benchmark(tasks, p, mode):
    m = len(tasks)

    if mode == "static":
        chunksize = max(1, m // p)
    elif mode == "medium":
        chunksize = max(1, m // (8 * p))
    elif mode == "fine":
        chunksize = 1
    else:
        chunksize = m

    if mode == "static":
        blocks = [
            tasks[m * i // p:m * (i + 1) // p]
            for i in range(p)
        ]
    else:
        blocks = [
            tasks[i:i + chunksize]
            for i in range(0, m, chunksize)
        ]

    before = telemetry()
    start = time.perf_counter_ns()

    if p == 1:
        output = [compute_block(tasks)]
    else:
        with mp.Pool(p) as pool:
            output = list(
                pool.imap_unordered(
                    compute_block,
                    blocks,
                    chunksize=1,
                )
            )

    elapsed = (
        time.perf_counter_ns() - start
    ) / 1e9

    values = []

    for results, _ in output:
        values.extend(results)

    values.sort()

    digest = hashlib.sha256(
        json.dumps(values).encode()
    ).hexdigest()

    workers = [w for _, w in output]

    return {
        "task": 4,
        "mode": mode,
        "p": p,
        "m": m,
        "chunksize": chunksize,
        "wall_seconds": elapsed,
        "sha256": digest,
        "parent_before": before,
        "parent_after": telemetry(),
        "worker_pids": sorted({
            w["pid"] for w in workers
        }),
        "worker_telemetry": workers,
    }


def save(record, t1):
    p = record["p"]
    s = t1 / record["wall_seconds"]

    record["T1"] = t1
    record["speedup"] = s
    record["efficiency"] = s / p

    record["karp_flatt"] = (
        (1 / s - 1 / p) / (1 - 1 / p)
        if p > 1 else None
    )

    with open(LOG, "a") as f:
        f.write(json.dumps(record) + "\n")

    print(
        f"{record['mode']:8s} "
        f"p={p} "
        f"chunk={record['chunksize']} "
        f"T={record['wall_seconds']:.3f}s "
        f"S={s:.4f} "
        f"E={s/p:.4f} "
        f"e={record['karp_flatt']}",
        flush=True,
    )


def main():
    os.makedirs("logs", exist_ok=True)

    if os.path.exists(LOG):
        raise SystemExit("Existing log found.")

    m = calibrate()
    tasks = make_workload(m)

    print(f"Calibrated M: {m}", flush=True)

    baseline = []

    for trial in range(2):
        r = benchmark(tasks, 1, "serial")
        r["trial"] = trial + 1
        baseline.append(r)

    t1 = statistics.median(
        r["wall_seconds"] for r in baseline
    )

    expected = baseline[0]["sha256"]

    for r in baseline:
        assert r["sha256"] == expected
        save(r, t1)

    for p in [4, 8]:
        for mode in ["static", "medium", "fine"]:
            r = benchmark(tasks, p, mode)
            r["trial"] = 1

            assert r["sha256"] == expected
            save(r, t1)

    for p in [4, 8]:
        r = benchmark(tasks, p, "medium")
        r["trial"] = 2

        assert r["sha256"] == expected
        save(r, t1)

    print("Task 4 completed.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
