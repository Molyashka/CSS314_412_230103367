
import os
import time
import json
import hashlib
import resource
import statistics
import multiprocessing as mp

LOG = "logs/task2.jsonl"
STEPS = 500
WORKERS = [1, 2, 4, 8]
TRIALS = 3
TARGET = 300


def telemetry():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "pid": os.getpid(),
        "perf_counter_ns": time.perf_counter_ns(),
        "process_time_ns": time.process_time_ns(),
        "voluntary_switches": r.ru_nvcsw,
        "involuntary_switches": r.ru_nivcsw,
    }


def initial_grid(n):
    return bytearray(
        (i * 17 + i // 7 + 31) % 256
        for i in range(n)
    )


def stencil_chunk(args):
    chunk, left, right = args
    output = bytearray(len(chunk))

    for i in range(len(chunk)):
        a = chunk[i - 1] if i > 0 else left
        b = chunk[i]
        c = chunk[i + 1] if i + 1 < len(chunk) else right

        output[i] = (a + 2 * b + c) // 4

    return output


def worker_snapshot(_):
    return telemetry()


def simulate(n, p, steps=STEPS):
    grid = initial_grid(n)

    bounds = [
        (n * i // p, n * (i + 1) // p)
        for i in range(p)
    ]

    before = telemetry()
    start = time.perf_counter_ns()

    with mp.Pool(p) as pool:
        for _ in range(steps):
            jobs = [
                (
                    grid[a:b],
                    grid[(a - 1) % n],
                    grid[b % n],
                )
                for a, b in bounds
            ]

            parts = pool.map(stencil_chunk, jobs)
            grid = bytearray().join(parts)

        workers = pool.map(
            worker_snapshot, range(p * 4), chunksize=1
        )

    elapsed = (time.perf_counter_ns() - start) / 1e9

    return {
        "task": 2,
        "mode": "ipc",
        "p": p,
        "n": n,
        "steps": steps,
        "wall_seconds": elapsed,
        "sha256": hashlib.sha256(grid).hexdigest(),
        "parent_before": before,
        "parent_after": telemetry(),
        "worker_pids": sorted({
            w["pid"] for w in workers
        }),
        "worker_telemetry": workers,
    }


def calibrate():
    sample_n = 50000
    sample_steps = 30

    record = simulate(sample_n, 1, sample_steps)

    estimate = int(
        sample_n * TARGET * sample_steps
        / (record["wall_seconds"] * STEPS)
    )

    return max(8000, estimate)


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
        f"IPC p={p} "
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

    n = calibrate()
    print(f"Calibrated grid size: {n}", flush=True)

    baseline = []

    for trial in range(TRIALS):
        r = simulate(n, 1)
        r["trial"] = trial + 1
        baseline.append(r)

    t1 = statistics.median(
        r["wall_seconds"] for r in baseline
    )

    expected = baseline[0]["sha256"]

    for r in baseline:
        assert r["sha256"] == expected
        save(r, t1)

    for p in [2, 4, 8]:
        for trial in range(TRIALS):
            r = simulate(n, p)
            r["trial"] = trial + 1

            assert r["sha256"] == expected
            save(r, t1)

    print("Task 2 completed.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
