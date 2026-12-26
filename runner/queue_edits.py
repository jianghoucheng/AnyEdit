"""Schedule local MEMIT runs after the moment and UnKE jobs release the GPUs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import select
import sys
import subprocess
import json
import time

ROOT = Path(__file__).resolve().parent


def wait_for(pids):
    for pid in pids:
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            select.select([fd], [], [])
        finally:
            os.close(fd)


def run(name, *args):
    print(time.time(), name, args, flush=True)
    with (dest / (name + ".log")).open("xb") as log:
        subprocess.run(
            [sys.executable, "-uB", *args],
            cwd=ROOT,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, OMP_NUM_THREADS="8", HF_HUB_OFFLINE="1"),
        )


def combine(model):
    files = ROOT / "moments" / "stats"
    assert all((files / f"{model}-{s:02}.json").exists() for s in range(16))
    run("combine-" + model, "moments.py", "combine", model)


if __name__ == "__main__":
    unke, *stats = map(int, sys.argv[1:])
    dest = ROOT / "edited" / str(time.time_ns())
    dest.mkdir(parents=True)
    print(dest, flush=True)
    wait_for(stats)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(combine, ["llama", "qwen"]))
    wait_for([unke])
    mem = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    assert len(mem.splitlines()) == 8 and min(map(int, mem.splitlines())) >= 65000
    for stage, limit in [("pilot", 2), ("full", 1000)]:
        devices = [f"{g}:llama" for g in range(6)] + ["6:qwen", "7:qwen"]
        run(
            stage,
            "edited.py",
            "--devices",
            *devices,
            "--limit",
            str(limit),
            "--out",
            str(dest / stage),
        )
        scores = json.loads((dest / stage / "scores.json").read_text())
        assert len(scores) == 8
        assert sum(g["n"] for g in scores.values()) == (16 if limit == 2 else 7900)
        print(stage, {k: v["mean"] for k, v in scores.items()}, flush=True)
    print("Complete. Inspect the logs before release.", flush=True)
