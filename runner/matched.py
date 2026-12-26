"""Run two matched UnKEBench comparisons with the same generation settings."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import edited
from pretest import ROOT, SOURCES, hashfile

BASE = ROOT / "edited/1798122325831277094/full"
DEVICES = {"llama": ["0", "1", "2"], "qwen": ["3", "4", "5", "6", "7"]}
edited.JOBS = {"llama": [("unke", "MEMIT")], "qwen": [("unke", "MEMIT_ARE")]}
SCRIPT = Path(__file__).resolve()


def launch():
    old = json.loads((BASE / "config.json").read_text())
    assert old["version"] == hashfile(ROOT / "edited.py")
    assert all(hashfile(ROOT / p) == h for p, h in old["source"].items())
    assert old["inputs"] == {k: hashfile(p) for k, p in SOURCES.items()}
    assert old["limit"] == 1000
    mem = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    assert len(mem.splitlines()) == 8 and min(map(int, mem.splitlines())) >= 65000
    dest = ROOT / "edited" / str(time.time_ns())
    run = dest / "matched"
    run.mkdir(parents=True)
    print(dest, flush=True)
    cfg = dict(
        old,
        models=DEVICES,
        jobs=edited.JOBS,
        launcher=hashfile(SCRIPT),
        reference=BASE.parent.name,
        pretest=hashfile(ROOT / "pretest.py"),
        parameters={
            name: hashfile(ROOT / "code/hparams" / method / (hp + ".json"))
            for name, method, hp in [
                ("llama", "MEMIT", "Llama3-8B-Instruct"),
                ("qwen", "MEMIT_ARE", "Qwen2.5-7B-Instruct"),
            ]
        },
    )
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    procs = []
    for model, gpus in DEVICES.items():
        for rank, gpu in enumerate(gpus):
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=gpu,
                HF_HUB_OFFLINE="1",
                OMP_NUM_THREADS="3",
                HF_HUB_DISABLE_PROGRESS_BARS="1",
                PYTORCH_ALLOC_CONF="expandable_segments:True",
            )
            with (run / f"{gpu}-{dest.name}.log").open("xb") as log:
                procs.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-uB",
                            str(SCRIPT),
                            model,
                            str(run),
                            str(rank),
                        ],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
    codes = [p.wait() for p in procs]
    (run / f"exit-{dest.name}.json").write_text(json.dumps(codes))
    if any(codes):
        raise SystemExit(codes)
    for model, gpus in DEVICES.items():
        for gpu in gpus:
            log = (run / f"{gpu}-{dest.name}.log").read_text()
            assert all(old["moments"][f"{model}-{j}"] in log for j in range(4, 9))
    with (dest / "matched.log").open("xb") as log:
        subprocess.run(
            [sys.executable, "-uB", str(SCRIPT), "score", str(run)],
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                HF_HUB_OFFLINE="1",
                OMP_NUM_THREADS="8",
            ),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    results = json.loads((run / "scores.json").read_text())
    assert len(results) == 4 and all(v["n"] == 1000 for v in results.values())
    print({k: v["mean"] for k, v in results.items()})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if len(sys.argv) == 1:
        launch()
    elif sys.argv[1] == "score":
        edited.report(Path(sys.argv[2]))
    else:
        model, path, rank = sys.argv[1:]
        edited.probe(model, Path(path), int(rank), len(DEVICES[model]), 1000)
