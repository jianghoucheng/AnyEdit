"""Evaluate additional MEMIT and AnyEdit configurations.

Use only the first rewrite per MQuAKE record (as in dsets/mquake.py).
The first rewrite is evaluated independently of multi-hop reasoning.
"""

import contextlib
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from edited import claim
from pretest import ROOT, DATA, MODELS, REV, ENC
from queue_edits import wait_for
from verify_edits import FULL, digest, read

SCRIPT = Path(__file__).resolve()
COUNTS = {"cf": 975, "mquake": 354}
FILES = {"cf": "CounterFact.json", "mquake": "MQuAKE-CF.json"}
GPUS = {"llama": [0, 1], "qwen": [2, 3, 4, 5, 6, 7]}
HP = {"llama": "Llama3-8B-Instruct", "qwen": "Qwen2.5-7B-Instruct"}
EOS = {"llama": "<|eot_id|>", "qwen": "<|im_end|>"}
LINES = {
    "llama": {"MEMIT": 21, "MEMIT_ARE": 23},
    "qwen": {"MEMIT": 33, "MEMIT_ARE": 35},
}


def groups(model):
    for ds in ["mquake"] if model == "llama" else ["mquake", "cf"]:
        for method in LINES[model]:
            yield ds, method


def plan():
    old = read(FULL / "config.json")
    assert digest(ROOT / "edited.py") == old["version"]
    assert all(digest(ROOT / p) == h for p, h in old["source"].items())
    paths = [
        SCRIPT,
        ROOT / "edited.py",
        ROOT / "pretest.py",
        ROOT / "verify_edits.py",
        ROOT / "queue_edits.py",
        ROOT / "original/chapter/exp.tex",
        ROOT / "code/globals.yml",
    ]
    paths += list((ROOT / "code/dsets").glob("*.py"))
    paths += [
        ROOT / "code/hparams" / method / (HP[m] + ".json")
        for m in GPUS
        for method in LINES[m]
    ]
    data = {k: digest(DATA / "AKEW/datasets" / f) for k, f in FILES.items()}
    assert data["cf"] == old["inputs"]["cf"]
    return dict(
        inputs=data,
        files={str(p.relative_to(ROOT)): digest(p) for p in paths},
        source=old["source"],
        moments=old["moments"],
        models=MODELS,
        groups={m: list(groups(m)) for m in GPUS},
        devices=GPUS,
        counts=COUNTS,
        seed="2024 + dataset index",
        scope="MQuAKE uses requested_rewrite[0] per released loader; CF uses first paraphrase; subqueries averaged per case",
    )


def datasets(dest, model):
    os.chdir(ROOT / "code")
    sys.path.insert(0, os.getcwd())
    from dsets import CounterFactDataset, MQUAKEDataset

    data = {}
    for ds in {d for d, _ in groups(model)}:
        loader = MQUAKEDataset if ds == "mquake" else CounterFactDataset
        items = loader(dest, model_name=HP[model], size=None)
        raw = read(dest / "AKEW" / FILES[ds])
        assert len(raw) == len(items) == COUNTS[ds]
        for i, row in enumerate(raw):
            target = (
                row["requested_rewrite"][0]
                if ds == "mquake"
                else row["requested_rewrite"]
            )
            r = items[i]
            assert r["id"] == i and r["answer"] == target["fact_new_uns"] + EOS[model]
            assert len(r["sub_answer"]) == len(r["sub_question"]) > 0
            assert all(isinstance(x, str) and x.strip() for x in r["sub_answer"])
            assert (ds == "cf") == ("para_question" in r)
        data[ds] = items
    return data


def worker(dest, name, rank):
    assert json.loads(json.dumps(plan())) == read(dest / "plan.json")
    data = datasets(dest, name)
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from safetensors.torch import load_file
    from memit import memit_main as base
    from memit_ARE import memit_ARE_main as plus
    from util import nethook

    model_id, revision = MODELS[name]
    opts = dict(revision=revision, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(model_id, **opts)
    decode = AutoTokenizer.from_pretrained(model_id, padding_side="left", **opts)
    tok.pad_token = tok.eos_token
    if name == "llama":
        decode.pad_token_id = tok.eos_token_id
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float32,
            device_map={"": 0},
            attn_implementation="sdpa",
            **opts,
        )
        .eval()
        .requires_grad_(False)
    )
    print(
        "model",
        model_id,
        revision,
        torch.__version__,
        transformers.__version__,
        model.dtype,
    )
    for j in range(4, 9):
        file = ROOT / "moments" / f"{name}-{j}.safetensors"
        key = (
            model.config._name_or_path.replace("/", "_"),
            f"model.layers.{j}.mlp.down_proj",
        )
        base.COV_CACHE[key] = plus.COV_CACHE[key] = load_file(str(file))["mom2"]
        print("moment", key, digest(file))

    class Trace(nethook.TraceDict):
        def __init__(self, *a, **kw):
            fn = kw["edit_output"]

            def wrap(output, layer):
                return (
                    fn((output,), layer)[0]
                    if torch.is_tensor(output)
                    else fn(output, layer)
                )

            super().__init__(*a, **{**kw, "edit_output": wrap})

        def __exit__(self, *args):
            result = super().__exit__(*args)
            for t in self.values():
                if torch.is_tensor(t.output):
                    t.output = (t.output,)
            return result

    nethook.TraceDict = Trace
    methods = {
        "MEMIT": (base.MEMITHyperParams, base.apply_memit_to_model),
        "MEMIT_ARE": (plus.MEMITAREHyperParams, plus.apply_memit_ARE_to_model),
    }

    @torch.no_grad()
    def generate(prompts):
        x = decode(prompts, padding=True, return_tensors="pt").to("cuda")
        ids = model.generate(
            input_ids=x.input_ids,
            attention_mask=x.attention_mask,
            do_sample=True,
            temperature=0.001,
            max_new_tokens=512,
            pad_token_id=decode.pad_token_id,
        )[:, x.input_ids.size(1) :]
        return {
            "tokens": ids.tolist(),
            "answers": decode.batch_decode(ids, skip_special_tokens=True),
        }

    tasks = [
        (ds, method, i)
        for i in range(975)
        for ds, method in groups(name)
        if i < COUNTS[ds]
    ]
    for ds, method, i, path in claim(dest / "rows", name, tasks, rank, len(GPUS[name])):
        row = data[ds][i]
        cls, apply = methods[method]
        hp = cls.from_json(Path("hparams") / method / (HP[name] + ".json"))
        set_seed(2024 + i)
        qs = [row["question"]] + ([row["para_question"]] if ds == "cf" else [])
        start = time.time()
        with path.with_suffix(".log").open("x") as log, contextlib.redirect_stdout(log):
            saved = apply(model, tok, hp, [dict(row)])
        try:
            with torch.no_grad():
                norms = {
                    k: (nethook.get_parameter(model, k) - v).norm().item()
                    for k, v in saved.items()
                }
                assert len(norms) == 5 and all(
                    math.isfinite(v) and v > 0 for v in norms.values()
                )
            main = generate(qs)
            subs = generate(row["sub_question"])
        finally:
            with torch.no_grad():
                for k, v in saved.items():
                    w = nethook.get_parameter(model, k)
                    w.copy_(v)
                    assert torch.equal(w, v)
            del saved
        record = dict(
            model=name,
            ds=ds,
            method=method,
            index=i,
            seed=2024 + i,
            revision=revision,
            start=start,
            end=time.time(),
            norms=norms,
            restored=True,
            main=main,
            sub=subs,
        )
        tmp = path.with_suffix(".part")
        with tmp.open("x") as f:
            json.dump(record, f, ensure_ascii=False, allow_nan=False)
        tmp.rename(path)
        print("done", path.name, flush=True)


def score(dest):
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer
    from rouge import Rouge

    cfg = read(dest / "plan.json")
    assert cfg == json.loads(json.dumps(plan())) and read(dest / "exit.json") == [0] * 8
    assert not list((dest / "rows").glob("*.part"))
    encoder = SentenceTransformer(
        snapshot_download(ENC, revision=REV, local_files_only=True), device="cpu"
    )
    rouge = Rouge()

    def rl(h, t):
        return (
            100 * rouge.get_scores(h, t)[0]["rouge-l"]["r"]
            if h.strip(" .\n\t")
            else 0.0
        )

    main_table = (ROOT / "original/chapter/exp.tex").read_text().splitlines()
    results = []
    cases = {}
    for name, devices in GPUS.items():
        names = []
        for gpu in devices:
            text = (dest / f"gpu{gpu}.log").read_text()
            assert "Traceback" not in text and MODELS[name][1] in text
            assert all(cfg["moments"][f"{name}-{j}"] in text for j in range(4, 9))
            names.extend(re.findall(r"^done (\S+\.json)$", text, re.M))
        remaining = set(names)
        assert len(remaining) == len(names)
        data = datasets(dest, name)
        tok = AutoTokenizer.from_pretrained(
            MODELS[name][0], revision=MODELS[name][1], local_files_only=True
        )
        for ds, method in groups(name):
            refs = []
            hyps = []
            subscores = []
            group = f"{name}-{ds}-{method}"
            for i in range(COUNTS[ds]):
                path = dest / "rows" / f"{group}-{i:04d}.json"
                remaining.remove(path.name)
                row = read(path)
                src = data[ds][i]
                assert (
                    row["model"],
                    row["ds"],
                    row["method"],
                    row["index"],
                    row["seed"],
                ) == (name, ds, method, i, 2024 + i)
                assert (
                    row["restored"]
                    and row["revision"] == MODELS[name][1]
                    and row["end"] >= row["start"]
                )
                assert (
                    len(row["norms"]) == 5
                    and path.with_suffix(".log").read_text().count("upd norm") == 5
                )
                for key in ("main", "sub"):
                    assert (
                        tok.batch_decode(row[key]["tokens"], skip_special_tokens=True)
                        == row[key]["answers"]
                    )
                assert len(row["main"]["answers"]) == (2 if ds == "cf" else 1)
                refs.append(src["answer"][: -len(EOS[name])])
                hyps.append(row["main"]["answers"])
                subscores.append(
                    np.mean(
                        [
                            rl(h, t)
                            for h, t in zip(
                                row["sub"]["answers"], src["sub_answer"], strict=True
                            )
                        ]
                    )
                )
            gold = encoder.encode(refs, normalize_embeddings=True)
            line = LINES[name][method]
            printed = [
                float(v) for v in re.findall(r"(\d+\.\d+)\\std", main_table[line - 1])
            ]
            assert len(printed) == 10
            for j, preds in enumerate(zip(*hyps, strict=True)):
                vectors = encoder.encode(
                    [s if " " in s else s + " " for s in preds],
                    normalize_embeddings=True,
                )
                vals = np.column_stack(
                    [
                        (vectors * gold).sum(1) * 100,
                        [rl(h, t) for h, t in zip(preds, refs, strict=True)],
                    ]
                )
                assert np.isfinite(vals).all()
                cases[f"{group}/{j}"] = vals.tolist()
                for k, metric in enumerate(("MiniLM", "ROUGE-L")):
                    result = float(vals[:, k].mean())
                    original = printed[(8 if ds == "mquake" else 4) + 2 * j + k]
                    results.append(
                        [
                            group,
                            ("original", "paraphrase")[j],
                            metric,
                            len(refs),
                            line,
                            original,
                            result,
                            result - original,
                        ]
                    )
            cases[group + "/sub"] = subscores
            results.append(
                [
                    group,
                    "sub",
                    "ROUGE-L",
                    len(refs),
                    "",
                    "",
                    float(np.mean(subscores)),
                    "",
                ]
            )
        assert not remaining
    assert len(results) == 22
    with (dest / "cases.json").open("x") as f:
        json.dump(cases, f, allow_nan=False)
    with (dest / "metrics.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "group",
                "query",
                "metric",
                "n",
                "main_line",
                "main",
                "new",
                "new_minus_main",
            ]
        )
        w.writerows(results)
    print("PASS: 3366 edits; all rows, tokens, update logs and scores checked.")


def launch(pid):
    os.umask(0o077)
    dest = ROOT / "additional" / str(time.time_ns())
    dest.mkdir(parents=True)
    print(dest, flush=True)
    (dest / "rows").mkdir()
    (dest / "AKEW").symlink_to(DATA / "AKEW/datasets", target_is_directory=True)
    cfg = plan()
    with (dest / "plan.json").open("x") as f:
        json.dump(cfg, f, indent=2)
    for name in GPUS:
        data = datasets(dest, name)
        print(name, {k: len(v) for k, v in data.items()}, flush=True)
    print("Preflight done; waiting for RePolicy to release GPUs.", flush=True)
    wait_for([pid])
    assert plan() == cfg
    assert all(
        digest(ROOT / "moments" / f"{k}.safetensors") == h
        for k, h in cfg["moments"].items()
    )
    mem = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    assert len(mem.splitlines()) == 8 and min(map(int, mem.splitlines())) > 65000
    workers = []
    for name, gpus in GPUS.items():
        for rank, gpu in enumerate(gpus):
            with (dest / f"gpu{gpu}.log").open("xb") as log:
                workers.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-uB",
                            str(SCRIPT),
                            "worker",
                            str(dest),
                            name,
                            str(rank),
                        ],
                        env=dict(
                            os.environ,
                            CUDA_VISIBLE_DEVICES=str(gpu),
                            OMP_NUM_THREADS="3",
                            HF_HUB_DISABLE_PROGRESS_BARS="1",
                            PYTORCH_ALLOC_CONF="expandable_segments:True",
                        ),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
    codes = [p.wait() for p in workers]
    with (dest / "exit.json").open("x") as f:
        json.dump(codes, f)
    assert codes == [0] * 8, codes
    with (dest / "score.log").open("xb") as log:
        subprocess.run(
            [sys.executable, "-uB", str(SCRIPT), "score", str(dest)],
            check=True,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8"),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    files = {
        f: str(f.relative_to(dest))
        for folder in (dest, dest / "rows")
        for f in folder.glob("*")
        if f.is_file() and f.suffix != ".lock"
    }
    files.update({ROOT / p: "sources/" + p for p in cfg["files"] | cfg["source"]})
    target = ROOT / "internal" / f"additional_{dest.name}.zip"
    tmp = target.with_suffix(".part")
    with ZipFile(tmp, "x", compression=ZIP_DEFLATED) as z:
        for f, k in files.items():
            z.write(f, k)
    with ZipFile(tmp) as z:
        assert len(z.namelist()) == len(files) and all(
            z.read(k) == f.read_bytes() for f, k in files.items()
        )
    tmp.rename(target)
    with target.with_suffix(".sha256").open("x") as f:
        print(digest(target), "", target.name, file=f)
    print(target, (dest / "metrics.csv").read_text())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.setrecursionlimit(2500)
    task, *args = sys.argv[1:]
    if task == "queue":
        launch(int(args[0]))
    elif task == "worker":
        worker(Path(args[0]), args[1], int(args[2]))
    elif task == "score":
        score(Path(args[0]))
    else:
        raise ValueError(task)
