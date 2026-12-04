import os
import time
import math
import json
import hashlib
import resource
import getpass
import multiprocessing as mp

from concurrent.futures import ProcessPoolExecutor

WORKERS = (1, 2, 4, 8)


def worker_seed(worker_id):
    try:
        username = os.getlogin()
    except OSError:
        username = getpass.getuser()

    identity = f"{os.uname().nodename}:{username}:{worker_id}"

    return int(
        hashlib.sha256(identity.encode()).hexdigest(), 16
    )


def telemetry():
    r = resource.getrusage(resource.RUSAGE_SELF)

    return {
        "pid": os.getpid(),
        "user_time": r.ru_utime,
        "system_time": r.ru_stime,
        "ru_maxrss": r.ru_maxrss,
        "ru_nvcsw": r.ru_nvcsw,
        "ru_nivcsw": r.ru_nivcsw
    }


def scaling_metrics(p, baseline, setup, parallel, reduce):
    total = setup + parallel + reduce
    alpha = (setup + reduce) / total

    return {
        "p": p,
        "T_setup": setup,
        "T_parallel": parallel,
        "T_reduce": reduce,
        "T_p": total,
        "alpha_p": alpha,
        "E_weak": baseline / total,
        "S_scaled": p - alpha * (p - 1)
    }


def append_log(path, result):
    os.makedirs("logs", exist_ok=True)

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")