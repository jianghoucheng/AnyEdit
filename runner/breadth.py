"""Independent, matched item probes. The cohorts are drawn before reading predictions."""

import contextlib
import csv
import json
import os
from pathlib import Path
import random
import select
import subprocess
import sys
import time
from statistics import mean

from pretest import ROOT, DATA, MODELS, ENC, REV
from project_moments import digest, load, save

CODE = ROOT / "code"
HP = {"llama": "Llama3-8B-Instruct", "qwen": "Qwen2.5-7B-Instruct"}
EOS = {"llama": "<|eot_id|>", "qwen": "<|im_end|>"}
N = {"unke": 1000, "cf": 975, "mquake": 354, "editevery": 552}
METHODS = ["unke", "unke_ARE", "AlphaEdit", "AlphaEdit_ARE", "MEMIT", "MEMIT_ARE"]
SEED = 20261225
SCRIPT = Path(__file__).resolve()


def snapshot(model):
    repo, rev = MODELS[model]
    return (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + repo.replace("/", "--"))
        / "snapshots"
        / rev
    )


def plan(projectors):
    paths = [
        SCRIPT,
        ROOT / "pretest.py",
        ROOT / "project_moments.py",
        CODE / "globals.yml",
        CODE / "experiments/evaluate_uns.py",
        CODE / "experiments/summarize_uns.py",
    ]
    for folder in ["dsets", "util", "memit", "memit_ARE", *METHODS[:4]]:
        paths.extend(sorted((CODE / folder).glob("*.py")))
    paths.extend(sorted((CODE / "hparams").glob("*/*.json")))
    inputs = [
        DATA / "UnKE/data/final_data_v3.json",
        DATA / "AKEW/datasets/CounterFact.json",
        DATA / "AKEW/datasets/MQuAKE-CF.json",
        CODE / "data/editevery.json",
        CODE / "data/alpaca_data.json",
    ]
    order = {
        d: random.Random(SEED + k).sample(range(n), 64)
        for k, (d, n) in enumerate(N.items())
    }
    cfg = load(projectors / "plan.json")
    blobs = {}
    for model in HP:
        snap = snapshot(model)
        blobs[model] = {
            p.name: p.resolve(strict=True).name for p in snap.glob("*.safetensors")
        }
        assert len(blobs[model]) == 4
    return dict(
        source={str(p.relative_to(ROOT)): digest(p) for p in paths},
        inputs={p.name: digest(p) for p in inputs},
        models=json.loads(json.dumps(MODELS)),
        weight_blobs=blobs,
        projectors=projectors.name,
        projector_plan=digest(projectors / "plan.json"),
        moments=cfg["moments"],
        indices=order,
        sample_seed=SEED,
        methods=METHODS,
        auxiliary="20 Alpaca records per edit, random.Random(2024) in dataset order",
        generation="one edit then reset, FP32, sample temperature 0.001, max_new_tokens=512, seed 2024+row",
        snapshot=subprocess.check_output(
            ["git", "-C", CODE, "rev-parse", "HEAD"], text=True
        ).strip(),
    )


def inputs(folder, model):
    os.chdir(CODE)
    sys.path.insert(0, str(CODE))
    import dsets
    from dsets.unke import get_llama_without_answer, get_qwen_without_answer
    from unke import unkeHyperParams, apply_unke_to_model
    from unke_ARE import unkeAREHyperParams, apply_unke_ARE_to_model
    from AlphaEdit import AlphaEditHyperParams, apply_AlphaEdit_to_model
    from AlphaEdit_ARE import AlphaEditAREHyperParams, apply_AlphaEdit_ARE_to_model
    from memit import MEMITHyperParams, apply_memit_to_model
    from memit_ARE import MEMITAREHyperParams, apply_memit_ARE_to_model

    pairs = [
        (unkeHyperParams, apply_unke_to_model),
        (unkeAREHyperParams, apply_unke_ARE_to_model),
        (AlphaEditHyperParams, apply_AlphaEdit_to_model),
        (AlphaEditAREHyperParams, apply_AlphaEdit_ARE_to_model),
        (MEMITHyperParams, apply_memit_to_model),
        (MEMITAREHyperParams, apply_memit_ARE_to_model),
    ]
    methods = {}
    for method, (cls, fn) in zip(METHODS, pairs, strict=True):
        hp = cls.from_json(CODE / "hparams" / method / (HP[model] + ".json"))
        assert hp.model_name == HP[model]
        methods[method] = (hp, fn)
    datasets = {}
    for ds, cls in zip(
        N,
        [
            dsets.UnKEDataset,
            dsets.CounterFactDataset,
            dsets.MQUAKEDataset,
            dsets.EditeveryDataset,
        ],
        strict=True,
    ):
        dataset = cls(
            folder if ds != "editevery" else CODE / "data",
            model_name=HP[model],
            size=None,
        )
        assert len(dataset) == N[ds]
        assert all(
            row["answer"].endswith(EOS[model]) and bool(row["question"])
            for row in dataset
        )
        datasets[ds] = dataset
    aux = load(CODE / "data/alpaca_data.json")
    fmt = get_llama_without_answer if model == "llama" else get_qwen_without_answer
    text = [fmt(a["instruction"] + a["input"]) + a["output"] for a in aux]
    rng = random.Random(2024)
    return datasets, methods, [rng.sample(text, 20) for _ in range(max(N.values()))]


def jobs(plan, start, stop):
    for pos in range(start, stop):
        for model in HP:
            for ds in N:
                for method in METHODS if ds == "editevery" else METHODS[:4]:
                    i = plan["indices"][ds][pos]
                    yield model, ds, method, i, f"{model}-{ds}-{method}-{i:04}"


def worker(dest, rank):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from safetensors.torch import load_file

    root = dest.parent
    cfg = load(root / "plan.json")
    batch = load(dest / "batch.json")
    model = ("llama", "qwen")[rank // 4]
    datasets, methods, aux = inputs(root, model)
    from memit import memit_main
    from memit_ARE import memit_ARE_main

    assert transformers.__version__ == "4.44.2" and torch.cuda.device_count() == 1
    assert digest(SCRIPT) == cfg["source"][SCRIPT.name]
    snap = snapshot(model)
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    gen = AutoTokenizer.from_pretrained(
        snap, local_files_only=True, padding_side="left"
    )
    tok.pad_token = tok.eos_token
    if model == "llama":
        gen.pad_token_id = tok.eos_token_id
    net = (
        AutoModelForCausalLM.from_pretrained(snap, local_files_only=True).eval().cuda()
    )
    assert net.dtype == torch.float32
    print(
        "start",
        rank,
        time.time(),
        model,
        MODELS[model][1],
        torch.__version__,
        transformers.__version__,
        torch.cuda.get_device_name(),
        flush=True,
    )
    projection = []
    for layer in range(4, 9):
        group = f"{model}-{layer}"
        proj = ROOT / "projectors" / cfg["projectors"] / (group + ".safetensors")
        projection.append(load_file(str(proj))["projection"])
        k = (
            net.config._name_or_path.replace("/", "_"),
            f"model.layers.{layer}.mlp.down_proj",
        )
        mat = load_file(str(ROOT / "moments" / (group + ".safetensors")))["mom2"]
        memit_main.COV_CACHE[k] = memit_ARE_main.COV_CACHE[k] = mat
    projection = torch.stack(projection)
    params = dict(net.named_parameters())
    flags = {k: v.requires_grad for k, v in params.items()}
    all_jobs = list(jobs(cfg, batch["start"], batch["stop"]))
    assigned = [r for r in all_jobs if r[0] == model][rank % 4 :: 4]
    with (dest / f"events-{rank}.jsonl").open("x") as events:
        for _, ds, method, i, key in assigned:
            hp, apply = methods[method]
            row = datasets[ds][i]
            version = {k: v._version for k, v in params.items()}
            set_seed(2024 + i)
            torch.cuda.reset_peak_memory_stats()
            start = time.time()
            log = dest / "private" / (key + ".log")
            kw = (
                dict(ex_data=aux[i])
                if method.startswith("unke")
                else dict(P=projection)
                if method.startswith("AlphaEdit")
                else {}
            )
            print("begin", key, start, flush=True)
            with log.open("x") as f, contextlib.redirect_stdout(f):
                saved = apply(net, tok, hp, [dict(row)], **kw)
            try:
                with torch.no_grad():
                    norms = {k: float((params[k] - v).norm()) for k, v in saved.items()}
                    assert (
                        all(torch.isfinite(torch.tensor(list(norms.values()))))
                        and max(norms.values()) > 0
                    )
                    assert all(
                        k in saved or v._version == version[k]
                        for k, v in params.items()
                    )
                    edit_end = time.time()
                    prompts = [row["question"]] + (
                        [row["para_question"]] if ds in ("cf", "unke") else []
                    )
                    gen_inputs = gen(prompts, return_tensors="pt", padding=True).to(
                        "cuda"
                    )
                    ids = net.generate(
                        input_ids=gen_inputs.input_ids,
                        attention_mask=gen_inputs.attention_mask,
                        do_sample=True,
                        temperature=0.001,
                        max_new_tokens=512,
                    )[:, gen_inputs.input_ids.size(1) :]
                    predictions = gen.batch_decode(ids, skip_special_tokens=True)
            finally:
                with torch.no_grad():
                    for k, v in saved.items():
                        params[k].copy_(v)
                        assert torch.equal(params[k], v)
                    net.zero_grad(set_to_none=True)
                    for k, v in params.items():
                        v.requires_grad_(flags[k])
                del saved
            out = dest / "private" / (key + ".json")
            save(
                out,
                dict(
                    key=key,
                    answer=row["answer"].removesuffix(EOS[model]),
                    tokens=ids.tolist(),
                    predictions=predictions,
                ),
            )
            entry = dict(
                key=key,
                model=model,
                ds=ds,
                method=method,
                index=i,
                seed=2024 + i,
                start=start,
                edit_end=edit_end,
                end=time.time(),
                restored=True,
                norms=norms,
                record_sha256=digest(out),
                log_sha256=digest(log),
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
            print(json.dumps(entry, allow_nan=False), file=events, flush=True)
            print("done", key, entry["record_sha256"], flush=True)
            torch.cuda.empty_cache()


def score(dest):
    from sentence_transformers import SentenceTransformer
    from huggingface_hub import snapshot_download
    from rouge import Rouge

    encoder = SentenceTransformer(
        snapshot_download(ENC, revision=REV, local_files_only=True), device="cpu"
    )
    rouge = Rouge()
    assert load(dest / "exit.json") == [0] * 8
    cfg = load(dest.parent / "plan.json")
    batch = load(dest / "batch.json")
    events = {}
    for rank in range(8):
        for line in (dest / f"events-{rank}.jsonl").read_text().splitlines():
            e = json.loads(line)
            assert (
                e["restored"]
                and e["key"] not in events
                and e["end"] >= e["edit_end"] >= e["start"]
            )
            events[e["key"]] = e
    rows = []
    for model, ds, method, i, key in jobs(cfg, batch["start"], batch["stop"]):
        e = events.pop(key)
        f = dest / "private" / (key + ".json")
        assert (
            digest(f) == e["record_sha256"]
            and digest(f.with_suffix(".log")) == e["log_sha256"]
        )
        item = load(f)
        assert item["key"] == key and len(item["predictions"]) == (
            2 if ds in ("cf", "unke") else 1
        )
        for j, p in enumerate(item["predictions"]):
            rows.append(
                (model, ds, method, i, j, item["answer"], p if " " in p else p + " ")
            )
    assert not events
    a, b = [
        encoder.encode([r[j] for r in rows], normalize_embeddings=True) for j in (5, 6)
    ]
    groups = {}
    with (dest / "per_item.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "dataset",
                "method",
                "index",
                "query",
                "MiniLM",
                "ROUGE-L",
                "empty",
            ]
        )
        for (model, ds, method, i, j, gold, p), sim in zip(
            rows, (a * b).sum(1) * 100, strict=True
        ):
            rl = (
                100 * rouge.get_scores(p, gold)[0]["rouge-l"]["r"]
                if p.strip(" .\n\t")
                else 0
            )
            w.writerow([model, ds, method, i, j, float(sim), rl, int(not p.strip())])
            groups.setdefault((model, ds, method, j), []).append((float(sim), rl))
    assert len(groups) == 52
    with (dest / "means.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(["model", "dataset", "method", "query", "n", "MiniLM", "ROUGE-L"])
        for key, data in groups.items():
            assert len(data) == batch["stop"] - batch["start"]
            w.writerow([*key, len(data), *map(mean, zip(*data, strict=True))])
    print(
        "PASS: matched exploratory cohort only;",
        len(rows),
        "responses; 52 query groups.",
    )


def wait(pid):
    if not pid:
        return
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        select.select([fd], [], [])
    finally:
        os.close(fd)


def launch(projectors, gpu_pid, cpu_pid):
    root = ROOT / "breadth_runs" / str(time.time_ns())
    root.mkdir(parents=True)
    print(root, flush=True)
    (root / "UnKE").symlink_to(DATA / "UnKE/data")
    (root / "AKEW").symlink_to(DATA / "AKEW/datasets")
    cfg = plan(projectors)
    save(root / "plan.json", cfg)
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        PYTHONPATH=os.environ["EDIT_TRANSFORMERS"],
        OMP_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
        PYTHONHASHSEED="2024",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
    )
    with (root / "preflight.log").open("xb") as f:
        subprocess.run(
            [sys.executable, "-uB", SCRIPT, "preflight", root],
            env=dict(env, CUDA_VISIBLE_DEVICES=""),
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    print(
        "Inputs frozen; CPU preflight passed. Waiting for moments and previous GPU runs.",
        flush=True,
    )
    wait(cpu_pid)
    assert list(load(projectors / "exit.json").values()) == [0] * 10
    for key, v in cfg["moments"].items():
        assert digest(ROOT / "moments" / (key + ".safetensors")) == v
        assert (
            digest(projectors / (key + ".safetensors"))
            == load(projectors / (key + ".json"))["sha256"]
        )
    wait(gpu_pid)
    for start, stop in [(0, 8), (8, 32), (32, 64)]:
        assert cfg == plan(projectors)
        mem = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        assert len(mem.splitlines()) == 8 and min(map(int, mem.splitlines())) > 75000
        dest = root / f"rows_{start}_{stop}"
        (dest / "private").mkdir(parents=True)
        save(
            dest / "batch.json",
            dict(
                start=start,
                stop=stop,
                plan_sha256=digest(root / "plan.json"),
                time=time.time(),
            ),
        )
        processes = []
        for rank in range(8):
            with (dest / f"gpu{rank}.log").open("xb") as f:
                processes.append(
                    subprocess.Popen(
                        [sys.executable, "-uB", SCRIPT, "worker", dest, str(rank)],
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        env=dict(env, CUDA_VISIBLE_DEVICES=str(rank)),
                    )
                )
        codes = [p.wait() for p in processes]
        save(dest / "exit.json", codes)
        print(dest, codes, flush=True)
        assert codes == [0] * 8
        with (dest / "score.log").open("xb") as f:
            subprocess.run(
                [sys.executable, "-uB", SCRIPT, "score", dest],
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
                env=dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    OMP_NUM_THREADS="8",
                    HF_HUB_OFFLINE="1",
                ),
            )
        print("PASS", dest.name, digest(dest / "means.csv"), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    os.umask(0o077)
    sys.setrecursionlimit(4000)
    mode, folder, *args = sys.argv[1:]
    path = Path(folder).resolve()
    if mode == "queue":
        launch(path, *map(int, args))
    elif mode == "preflight":
        from transformers import AutoTokenizer

        for model in HP:
            data, methods, aux = inputs(path, model)
            tok = AutoTokenizer.from_pretrained(snapshot(model), local_files_only=True)
            print(model, len(data), list(methods), len(aux), len(tok))
        cfg = load(path / "plan.json")
        assert len(set(k[-1] for k in jobs(cfg, 0, 64))) == 2304
        print("PASS: 36 combinations, matched draw, no scores used.")
    elif mode == "worker":
        worker(path, int(args[0]))
    elif mode == "score":
        score(path)
    else:
        raise ValueError(mode)
