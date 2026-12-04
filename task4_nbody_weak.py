
import math
import time
import random
import hashlib
import multiprocessing as mp

from array import array
from pathlib import Path
from multiprocessing.shared_memory import SharedMemory

from common import (
    WORKERS,
    worker_seed,
    telemetry,
    scaling_metrics,
    append_log
)

LOG_PATH = "logs/task4.jsonl"
TARGET_SECONDS = 160
STEPS = 25
DT = 0.0001
SOFTENING = 0.01


def initial_state(n):
    rng = random.Random(worker_seed(0))

    return array("d", (
        rng.uniform(-1.0, 1.0)
        for _ in range(n * 3)
    ))


def bounds(n, p, worker_id):
    return n * worker_id // p, n * (worker_id + 1) // p


def calculate(state, n, start, stop):
    output = array("d")

    for i in range(start, stop):
        x = state[3 * i]
        y = state[3 * i + 1]
        z = state[3 * i + 2]

        ax = ay = az = 0.0

        for j in range(n):
            if i == j:
                continue

            dx = state[3 * j] - x
            dy = state[3 * j + 1] - y
            dz = state[3 * j + 2] - z

            distance = (
                dx * dx + dy * dy + dz * dz + SOFTENING
            )

            force = 1.0 / (distance * math.sqrt(distance))

            ax += dx * force
            ay += dy * force
            az += dz * force

        output.extend((
            x + DT * ax,
            y + DT * ay,
            z + DT * az
        ))

    return output


def ipc_worker(args):
    state, n, start, stop = args

    start_ns = time.perf_counter_ns()
    result = calculate(state, n, start, stop)
    end_ns = time.perf_counter_ns()

    return result, {
        "start_ns": start_ns,
        "end_ns": end_ns,
        "telemetry": telemetry()
    }


def shared_worker(
    worker_id, p, n, name_a, name_b, barrier, queue
):
    shm_a = SharedMemory(name=name_a)
    shm_b = SharedMemory(name=name_b)

    a = shm_a.buf.cast("d")
    b = shm_b.buf.cast("d")

    start, stop = bounds(n, p, worker_id)
    start_ns = time.perf_counter_ns()

    try:
        for step in range(STEPS):
            source = a if step % 2 == 0 else b
            target = b if step % 2 == 0 else a

            result = calculate(source, n, start, stop)

            for index, value in enumerate(result):
                target[start * 3 + index] = value

            barrier.wait(timeout=600)

        end_ns = time.perf_counter_ns()

        queue.put({
            "worker_id": worker_id,
            "start_ns": start_ns,
            "end_ns": end_ns,
            "telemetry": telemetry()
        })

    finally:
        a.release()
        b.release()
        shm_a.close()
        shm_b.close()


def calibrate():
    n = 100

    print("Starting N-body calibration...", flush=True)

    for _ in range(8):
        state = initial_state(n)
        start = time.perf_counter()

        for _ in range(STEPS):
            state = calculate(state, n, 0, n)

        elapsed = time.perf_counter() - start

        print(
            f"N1={n}, elapsed={elapsed:.3f}s",
            flush=True
        )

        if 145 <= elapsed <= 175:
            return n

        n = max(
            2,
            round(n * math.sqrt(
                TARGET_SECONDS / max(elapsed, 0.001)
            ))
        )

    raise RuntimeError("Calibration did not converge.")


def run_ipc(p, n):
    start_ns = time.perf_counter_ns()

    state = initial_state(n)
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(p)

    setup_end = time.perf_counter_ns()
    worker_data = {}

    try:
        for _ in range(STEPS):
            jobs = [
                (state, n, *bounds(n, p, i))
                for i in range(p)
            ]

            results = pool.map(ipc_worker, jobs)

            state = array("d")

            for output, info in results:
                state.extend(output)

                pid = info["telemetry"]["pid"]
                worker_data[pid] = info

        pool.close()
        pool.join()

    except BaseException:
        pool.terminate()
        pool.join()
        raise

    parallel_end = time.perf_counter_ns()

    digest = hashlib.sha256(state.tobytes()).hexdigest()

    end_ns = time.perf_counter_ns()

    return make_record(
        p, n, "ipc",
        start_ns, setup_end, parallel_end, end_ns,
        digest, list(worker_data.values())
    )


def run_shared(p, n):
    start_ns = time.perf_counter_ns()

    state = initial_state(n)
    ctx = mp.get_context("spawn")

    shm_a = SharedMemory(create=True, size=n * 3 * 8)
    shm_b = SharedMemory(create=True, size=n * 3 * 8)

    processes = []
    queue = ctx.Queue()

    try:
        state_bytes = state.tobytes()
        shm_a.buf[:len(state_bytes)] = state_bytes
        barrier = ctx.Barrier(p)

        for i in range(p):
            process = ctx.Process(
                target=shared_worker,
                args=(
                    i, p, n,
                    shm_a.name, shm_b.name,
                    barrier, queue
                )
            )

            processes.append(process)

        setup_end = time.perf_counter_ns()

        for process in processes:
            process.start()

        worker_data = [
            queue.get(timeout=3600)
            for _ in range(p)
        ]

        for process in processes:
            process.join()

            if process.exitcode != 0:
                raise RuntimeError("Shared worker failed.")

        parallel_end = time.perf_counter_ns()

        final_shm = shm_b if STEPS % 2 else shm_a

        digest = hashlib.sha256(
            final_shm.buf[:n * 3 * 8]
            ).hexdigest()

        end_ns = time.perf_counter_ns()

        return make_record(
            p, n, "shared_memory",
            start_ns, setup_end, parallel_end, end_ns,
            digest, worker_data
        )

    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()

        queue.close()
        shm_a.close()
        shm_b.close()
        shm_a.unlink()
        shm_b.unlink()


def make_record(
    p, n, mode, start, setup_end,
    parallel_end, end, digest, workers
):
    return {
        "p": p,
        "mode": mode,
        "particles": n,
        "timesteps": STEPS,
        "start_ns": start,
        "end_ns": end,
        "T_setup": (setup_end - start) / 1e9,
        "T_parallel": (parallel_end - setup_end) / 1e9,
        "T_reduce": (end - parallel_end) / 1e9,
        "T_p": (end - start) / 1e9,
        "digest": digest,
        "parent_telemetry": telemetry(),
        "worker_pids": [
            w["telemetry"]["pid"] for w in workers
        ],
        "worker_telemetry": workers
    }


def main():
    print("=" * 65)
    print("TASK 4: N-BODY WEAK SCALING")
    print("=" * 65)

    if Path(LOG_PATH).exists():
        raise RuntimeError("Task 4 log already exists.")

    n1 = calibrate()
    baselines = {}

    print(f"Calibrated N1={n1}", flush=True)

    for p in WORKERS:
        n = round(math.sqrt(p) * n1)

        print(f"Running IPC: p={p}, N={n}", flush=True)
        ipc = run_ipc(p, n)

        print(
            f"Running SharedMemory: p={p}, N={n}",
            flush=True
        )

        shared = run_shared(p, n)

        if ipc["digest"] != shared["digest"]:
            raise RuntimeError(
                f"Output hash mismatch for p={p}"
            )

        print(f"Hash verification p={p}: PASS", flush=True)

        for record in (ipc, shared):
            mode = record["mode"]

            if p == 1:
                baselines[mode] = record["T_p"]

            record["N1"] = n1
            record["work_ratio"] = (
                n * (n - 1) / (n1 * (n1 - 1))
            )

            record.update(scaling_metrics(
                p,
                baselines[mode],
                record["T_setup"],
                record["T_parallel"],
                record["T_reduce"]
            ))

            append_log(LOG_PATH, record)

            print(
                f"p={p} | "
                f"mode={mode} | "
                f"T={record['T_p']:.3f}s | "
                f"E={record['E_weak']:.6f} | "
                f"S={record['S_scaled']:.6f}",
                flush=True
            )

    print("TASK 4 COMPLETED")
    print(f"Results saved to {LOG_PATH}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
