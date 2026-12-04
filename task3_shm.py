
import os
import time
import json
import hashlib
import statistics
import multiprocessing as mp

from multiprocessing.shared_memory import SharedMemory
from task2_ipc import telemetry, initial_grid

LOG = "logs/task3.jsonl"
TRIALS = 3


def worker(name_a, name_b, n, start, end,
           steps, barrier, queue):

    shm_a = SharedMemory(name=name_a)
    shm_b = SharedMemory(name=name_b)

    a = shm_a.buf
    b = shm_b.buf

    before = telemetry()

    try:
        for step in range(steps):
            src, dst = (a, b) if step % 2 == 0 else (b, a)

            for i in range(start, end):
                left = src[(i - 1) % n]
                center = src[i]
                right = src[(i + 1) % n]

                dst[i] = (left + 2 * center + right) // 4

            barrier.wait()

        queue.put({
            "pid": os.getpid(),
            "before": before,
            "after": telemetry(),
        })

    finally:
        del src, dst
        a.release()
        b.release()
        shm_a.close()
        shm_b.close()


def simulate(n, p, steps):
    shm_a = SharedMemory(create=True, size=n)
    shm_b = SharedMemory(create=True, size=n)

    shm_a.buf[:] = initial_grid(n)

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(p)
    queue = ctx.Queue()

    processes = []

    before = telemetry()
    start_time = time.perf_counter_ns()

    try:
        for i in range(p):
            start = n * i // p
            end = n * (i + 1) // p

            proc = ctx.Process(
                target=worker,
                args=(
                    shm_a.name,
                    shm_b.name,
                    n,
                    start,
                    end,
                    steps,
                    barrier,
                    queue,
                ),
            )

            processes.append(proc)
            proc.start()

        workers = [
            queue.get(timeout=1800)
            for _ in processes
        ]

        for proc in processes:
            proc.join()

            if proc.exitcode != 0:
                raise RuntimeError("Worker failed")

        elapsed = (
            time.perf_counter_ns() - start_time
        ) / 1e9

        final = shm_a if steps % 2 == 0 else shm_b
        digest = hashlib.sha256(final.buf).hexdigest()

        return {
            "task": 3,
            "mode": "shared_memory",
            "p": p,
            "n": n,
            "steps": steps,
            "wall_seconds": elapsed,
            "sha256": digest,
            "parent_before": before,
            "parent_after": telemetry(),
            "worker_pids": [
                w["pid"] for w in workers
            ],
            "worker_telemetry": workers,
        }

    finally:
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
                proc.join()

        queue.close()
        shm_a.close()
        shm_b.close()
        shm_a.unlink()
        shm_b.unlink()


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
        f"SHM p={p} "
        f"T={record['wall_seconds']:.3f}s "
        f"S={s:.4f} "
        f"E={s/p:.4f} "
        f"e={record['karp_flatt']}",
        flush=True,
    )


def main():
    if os.path.exists(LOG):
        raise SystemExit("Existing log found.")

    with open("logs/task2.jsonl") as f:
        ipc_records = [json.loads(line) for line in f]

    n = ipc_records[0]["n"]
    steps = ipc_records[0]["steps"]
    expected = ipc_records[0]["sha256"]

    print(f"Grid size: {n}")
    print(f"Steps: {steps}")
    print(f"Expected hash: {expected}")

    baseline = []

    for trial in range(TRIALS):
        r = simulate(n, 1, steps)
        r["trial"] = trial + 1

        assert r["sha256"] == expected
        baseline.append(r)

    t1 = statistics.median(
        r["wall_seconds"] for r in baseline
    )

    for r in baseline:
        save(r, t1)

    for p in [2, 4, 8]:
        for trial in range(TRIALS):
            r = simulate(n, p, steps)
            r["trial"] = trial + 1

            assert r["sha256"] == expected
            save(r, t1)

    print("\nIPC vs Shared Memory")
    print("p     IPC e(p)       SHM e(p)")

    with open(LOG) as f:
        shm_records = [json.loads(line) for line in f]

    for p in [2, 4, 8]:
        ipc_e = statistics.median(
            r["karp_flatt"]
            for r in ipc_records if r["p"] == p
        )

        shm_e = statistics.median(
            r["karp_flatt"]
            for r in shm_records if r["p"] == p
        )

        print(f"{p:<5} {ipc_e:12.6f} {shm_e:12.6f}")

    print("SHA-256 parity: PASSED")
    print("Task 3 completed.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
