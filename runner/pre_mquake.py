"""Offline, independent unedited first-rewrite baseline matching the existing BF16 pretest."""

import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import pretest as p

SCRIPT = Path(__file__).resolve()
ROOT = p.ROOT
PLAN = ROOT / "additional/1798168945357878197/plan.json"
DATA = p.DATA / "AKEW/datasets/MQuAKE-CF.json"
DEV = {"llama": [3, 4, 5], "qwen": [6, 7]}
TEX = ROOT / "original/chapter/exp.tex"


def inputs():
    cfg = json.loads(PLAN.read_bytes())
    assert p.hashfile(DATA) == cfg["inputs"]["mquake"]
    assert all(
        p.hashfile(ROOT / f) == cfg["files"][f]
        for f in ["code/dsets/mquake.py", "pretest.py", "original/chapter/exp.tex"]
    )
    return {
        f.name: p.hashfile(f)
        for f in [
            SCRIPT,
            PLAN,
            DATA,
            TEX,
            ROOT / "pretest.py",
            ROOT / "code/dsets/mquake.py",
        ]
    }


def cases(model):
    os.chdir(ROOT / "code")
    sys.path.insert(0, str(ROOT / "code"))
    from dsets.mquake import MQUAKEDataset

    rows = MQUAKEDataset(
        ROOT / "additional" / PLAN.parent.name,
        {"llama": "Llama3-8B-Instruct", "qwen": "Qwen2.5-7B-Instruct"}[model],
    )
    ref = json.loads(DATA.read_bytes())
    assert len(rows) == len(ref) == 354
    for i, row in enumerate(rows):
        target = ref[i]["requested_rewrite"][0]["fact_new_uns"]
        assert row["id"] == i and row["answer"] == target + (
            "<|eot_id|>" if model == "llama" else "<|im_end|>"
        )
        yield f"mquake/{i}/0", row["question"], target


def generate(dest, model, gpu):
    assert inputs() == json.loads((dest / "inputs.json").read_bytes())
    data = list(cases(model))
    devices = DEV[model]
    p.SOURCES = {"mquake": DATA}
    p.cases = lambda name: data[devices.index(gpu) :: len(devices)]
    p.generate(model, dest / str(gpu))


def score(dest):
    import numpy as np
    from rouge import Rouge
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    assert inputs() == json.loads((dest / "inputs.json").read_bytes())
    assert json.loads((dest / "exit.json").read_bytes()) == [0] * 5
    encoder = SentenceTransformer(
        snapshot_download(p.ENC, revision=p.REV, local_files_only=True), device="cpu"
    )
    rouge = Rouge()
    result = []
    for model, devices in DEV.items():
        data = list(cases(model))
        pred = {}
        for i, gpu in enumerate(devices):
            folder = dest / str(gpu)
            cfg = json.loads((folder / "config.json").read_bytes())
            assert cfg["revision"] == p.MODELS[model][1] and cfg["inputs"][
                "mquake"
            ] == p.hashfile(DATA)
            assert (
                cfg["program"] == p.hashfile(ROOT / "pretest.py")
                and cfg["seed"] == 2024
            )
            outputs = folder / "outputs.jsonl"
            assert (
                p.hashfile(outputs)
                == json.loads((folder / "complete.json").read_bytes())["sha256"]
            )
            records = [json.loads(r) for r in outputs.read_text().splitlines()]
            assert [k for k, v in records] == [k for k, _, _ in data[i :: len(devices)]]
            pred.update(records)
        assert len(pred) == 354
        answers = [pred[k] for k, _, _ in data]
        hyps = [s if " " in s else s + " " for s in answers]
        gold = [s for _, _, s in data]
        a, b = [encoder.encode(t, normalize_embeddings=True) for t in (hyps, gold)]
        vals = (
            np.column_stack(
                (
                    (a * b).sum(1),
                    [
                        rouge.get_scores(h, r)[0]["rouge-l"]["r"]
                        if h.strip(" .\n\t")
                        else 0
                        for h, r in zip(hyps, gold, strict=True)
                    ],
                )
            )
            * 100
        )
        assert vals.shape == (354, 2) and np.isfinite(vals).all()
        with (dest / f"{model}_scores.json").open("x") as f:
            json.dump(vals.tolist(), f, allow_nan=False)
        line = TEX.read_text().splitlines()[16 if model == "llama" else 28]
        reported = [float(t) for t in re.findall(r"(\d+\.\d+)\\std", line)]
        assert "Pre-edited" in line and len(reported) == 10
        for metric, v, prior in zip(
            ("MiniLM", "ROUGE-L"), vals.mean(0), reported[-2:], strict=True
        ):
            result.append(
                (
                    model,
                    metric,
                    len(data),
                    prior,
                    v,
                    v - prior,
                    sum(not s.strip() for s in answers),
                )
            )
    with (dest / "comparison.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(["model", "metric", "n", "reported", "new", "delta", "empty"])
        w.writerows(result)
    print("PASS: 708 unedited first-rewrite generations only.", result, flush=True)


def run():
    devices = [gpu for group in DEV.values() for gpu in group]
    free = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()
    assert min(int(free[i]) for i in devices) > 80000
    dest = ROOT / "pre_mquake" / str(time.time_ns())
    dest.mkdir(parents=True)
    print(dest, flush=True)
    (dest / "inputs.json").write_text(json.dumps(inputs(), indent=2))
    pending = []
    until = time.monotonic() + 170
    for model, group in DEV.items():
        for gpu in group:
            folder = dest / str(gpu)
            folder.mkdir()
            with (folder / "generate.log").open("xb") as log:
                pending.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-uB",
                            str(SCRIPT),
                            "generate",
                            str(dest),
                            model,
                            str(gpu),
                        ],
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
    try:
        for proc in pending:
            proc.wait(timeout=max(1, until - time.monotonic()))
    finally:
        for proc in pending:
            if proc.poll() is None:
                proc.terminate()
        exits = [proc.wait() for proc in pending]
        (dest / "exit.json").write_text(json.dumps(exits))
        print("GPU exits", exits, flush=True)
    assert exits == [0] * 5
    with (dest / "score.log").open("xb") as log:
        subprocess.run(
            [sys.executable, "-uB", str(SCRIPT), "score", str(dest)],
            check=True,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8"),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print((dest / "comparison.csv").read_text())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    os.umask(0o077)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    os.environ.setdefault("OMP_NUM_THREADS", "3")
    sys.setrecursionlimit(2500)
    if len(sys.argv) == 1:
        run()
    elif sys.argv[1] == "generate":
        generate(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    elif sys.argv[1] == "score":
        score(Path(sys.argv[2]))
