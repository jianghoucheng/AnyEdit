"""Measure MEMIT sensitivity to the residual index in a separate run."""

import csv
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

import edited
from queue_edits import wait_for
from verify_edits import ROOT, FULL, digest, read, check_logs, rescore
from verify_matched import MATCH

SCRIPT = Path(__file__).resolve()
DEVICES = {"llama": ["0", "1", "2", "3"], "qwen": ["4", "5", "6", "7"]}
edited.JOBS = {name: [("unke", "MEMIT")] for name in DEVICES}
LABELS = [f"{name}-unke-MEMIT" for name in DEVICES]
SOURCE = ROOT / "code/memit/memit_main.py"
OLD = "for i in range(len(idxs)):\n            ks_list.append(layer_in_ks[i,idxs[i]])"
NEW = "for row in range(len(idxs)):\n            ks_list.append(layer_in_ks[row,idxs[row]])"


def patched():
    text = SOURCE.read_text()
    assert text.count(OLD) == 1 and "targets / (len(hparams.layers) - i)" in text
    return text.replace(OLD, NEW)


def prepare(dest):
    old = read(FULL / "config.json")
    assert old["version"] == digest(ROOT / "edited.py")
    assert all(digest(ROOT / f) == h for f, h in old["source"].items())
    assert old["inputs"] == {k: digest(v) for k, v in edited.SOURCES.items()}
    assert read(MATCH / "config.json")["pretest"] == digest(ROOT / "pretest.py")
    package = dest / "overlay/memit"
    package.mkdir(parents=True)
    for src in SOURCE.parent.glob("*.py"):
        if src != SOURCE:
            shutil.copyfile(src, package / src.name)
    variant = package / SOURCE.name
    variant.write_text(patched())
    compile(variant.read_bytes(), str(variant), "exec")
    delta = difflib.unified_diff(
        SOURCE.read_text().splitlines(True),
        variant.read_text().splitlines(True),
        "released/memit_main.py",
        "index_control/memit_main.py",
    )
    (dest / "change.diff").write_text("".join(delta))
    cfg = dict(
        old,
        models=DEVICES,
        jobs={name: [list(job) for job in jobs] for name, jobs in edited.JOBS.items()},
        hparams={
            str(p.relative_to(ROOT)): digest(p)
            for p in (ROOT / "code/hparams/MEMIT").glob("*.json")
        },
        variant="MEMIT_index_control",
        overlay={str(p.relative_to(dest)): digest(p) for p in package.glob("*.py")},
        scripts={
            p.name: digest(p)
            for p in [
                SCRIPT,
                ROOT / "queue_edits.py",
                ROOT / "pretest.py",
                ROOT / "verify_edits.py",
                ROOT / "verify_matched.py",
            ]
        },
        reference_runs=[str(p.relative_to(ROOT)) for p in (FULL, MATCH)],
    )
    assert old["limit"] == 1000
    (dest / "config.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def validate(dest):
    cfg = read(dest / "config.json")
    assert cfg["variant"] == "MEMIT_index_control" and cfg["models"] == DEVICES
    assert all(digest(dest / p) == h for p, h in cfg["overlay"].items())
    assert all(digest(ROOT / p) == h for p, h in cfg["scripts"].items())
    assert all(digest(ROOT / p) == h for p, h in cfg["source"].items())
    assert all(digest(ROOT / p) == h for p, h in cfg["hparams"].items())
    assert cfg["version"] == digest(ROOT / "edited.py")
    assert (dest / "overlay/memit/memit_main.py").read_text() == patched()
    for p in (dest / "overlay/memit").glob("*.py"):
        if p.name != SOURCE.name:
            assert digest(p) == digest(SOURCE.parent / p.name)
    return cfg


def worker(dest, model, rank):
    validate(dest)
    os.chdir(ROOT / "code")
    sys.path[:0] = [str(dest / "overlay"), os.getcwd()]
    from memit import memit_main

    loaded = Path(memit_main.__file__).resolve()
    assert loaded == dest / "overlay/memit/memit_main.py"
    print("MEMIT_index_control", digest(loaded), flush=True)
    edited.probe(model, dest, rank, len(DEVICES[model]), 1000)


def verify(dest):
    cfg = validate(dest)
    variant = cfg["overlay"]["overlay/memit/memit_main.py"]
    for gpu in range(8):
        assert ("MEMIT_index_control " + variant) in (
            dest / f"{gpu}-{dest.name}.log"
        ).read_text()
    groups = check_logs(dest, LABELS)
    for label, rows in groups.items():
        original = MATCH if label.startswith("llama") else FULL
        for r in rows:
            old = read(original / f"{label}-{r['index']:04d}.json")
            assert all(
                r[k] == old[k]
                for k in (
                    "seed",
                    "index",
                    "method",
                    "ds",
                    "model",
                    "revision",
                    "input",
                    "params",
                    "answer",
                )
            )
    rescore(groups, dest)
    scores = read(dest / "scores.json")
    previous = read(FULL / "scores.json") | read(MATCH / "scores.json")
    with (dest / "contrast.csv").open("x") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "model",
                "query",
                "metric",
                "n",
                "released_MEMIT",
                "index_control",
                "MEMIT+",
                "control_minus_released",
                "plus_minus_control",
            ]
        )
        for label in LABELS:
            for j, q in enumerate(["original", "paraphrase"]):
                key = f"{label}/{j}"
                base, control, plus = [
                    np.asarray(x["cases"])
                    for x in (previous[key], scores[key], previous[f"{label}_ARE/{j}"])
                ]
                assert base.shape == control.shape == plus.shape == (1000, 2)
                for k, metric in enumerate(["MiniLM", "ROUGE-L"]):
                    out.writerow(
                        [
                            label.split("-")[0],
                            q,
                            metric,
                            len(base),
                            *[
                                v[:, k].mean()
                                for v in (
                                    base,
                                    control,
                                    plus,
                                    control - base,
                                    plus - control,
                                )
                            ],
                        ]
                    )
    print(
        "PASS: 2000 independent index-control edits. Not historical results.",
        flush=True,
    )


def launch(pids):
    dest = ROOT / "residual" / str(time.time_ns())
    dest.mkdir(parents=True, mode=0o700)
    cfg = prepare(dest)
    print("Plan:", dest, "Waiting for matched-run verification.", flush=True)
    wait_for(pids)
    assert any(
        "PASS: 2000 matched edits" in p.read_text()
        for p in MATCH.parent.glob("verify_*.log")
    )
    assert (ROOT / "matched_comparison.csv").is_file()
    validate(dest)
    for model in DEVICES:
        for j in range(4, 9):
            key = f"{model}-{j}"
            assert (
                digest(ROOT / "moments" / f"{key}.safetensors") == cfg["moments"][key]
            )
    free = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    assert len(free.splitlines()) == 8 and min(map(int, free.splitlines())) >= 65000
    workers = []
    for model, gpus in DEVICES.items():
        for rank, gpu in enumerate(gpus):
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=gpu,
                OMP_NUM_THREADS="3",
                MKL_NUM_THREADS="3",
                HF_HUB_DISABLE_PROGRESS_BARS="1",
                PYTORCH_ALLOC_CONF="expandable_segments:True",
            )
            with (dest / f"{gpu}-{dest.name}.log").open("xb") as log:
                workers.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-uB",
                            str(SCRIPT),
                            "worker",
                            str(dest),
                            model,
                            str(rank),
                        ],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
    codes = [p.wait() for p in workers]
    (dest / f"exit-{dest.name}.json").write_text(json.dumps(codes))
    assert codes == [0] * 8, codes
    for task in ("score", "verify"):
        with (dest / f"{task}.log").open("xb") as log:
            subprocess.run(
                [sys.executable, "-uB", str(SCRIPT), task, str(dest)],
                env=dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    OMP_NUM_THREADS="8",
                    MKL_NUM_THREADS="8",
                ),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    for file in [*cfg["scripts"], "edited.py"]:
        shutil.copyfile(ROOT / file, dest / file)
    files = [p for p in sorted(dest.rglob("*")) if p.is_file() and p.suffix != ".lock"]
    target = ROOT / "internal" / f"MEMIT_index_control_{dest.name}.zip"
    temp = target.with_suffix(".part")
    with ZipFile(temp, "x", compression=ZIP_DEFLATED) as z:
        os.chmod(temp, 0o600)
        for file in files:
            z.write(file, file.relative_to(dest))
    with ZipFile(temp) as z:
        assert len(z.namelist()) == len(files)
        assert all(z.read(str(p.relative_to(dest))) == p.read_bytes() for p in files)
    temp.rename(target)
    with target.with_suffix(".sha256").open("x") as f:
        print(digest(target), "", target.name, file=f)
    print((dest / "contrast.csv").read_text(), target)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.setrecursionlimit(2500)
    task, *args = sys.argv[1:]
    if task == "queue":
        launch(list(map(int, args)))
    elif task == "worker":
        worker(Path(args[0]), args[1], int(args[2]))
    elif task == "score":
        edited.report(Path(args[0]))
    elif task == "verify":
        verify(Path(args[0]))
    else:
        raise ValueError(task)
