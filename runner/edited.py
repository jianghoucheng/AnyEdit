"""Run MEMIT and MEMIT+ using the released weight-update functions.

Use a fixed prefix of the dataset in file order, including both queries for each ID.
One process per GPU. Each sample starts from identical weights. The prefix length
and stopping rule are fixed before generation.
"""

from pathlib import Path
import sys
import json
import os
import time
import hashlib
import argparse
import subprocess
import contextlib
import fcntl

from pretest import MODELS, ROOT, REV, ENC, SOURCES, hashfile, cases

JOBS = {
    "llama": [("unke", "MEMIT_ARE"), ("cf", "MEMIT_ARE"), ("cf", "MEMIT")],
    "qwen": [("unke", "MEMIT")],
}


def claim(folder, name, tasks, rank, world):
    # Static assignment first, then help with unclaimed cases on slower workers.
    for ds, method, i in tasks[rank::world] + tasks:
        path = folder / f"{name}-{ds}-{method}-{i:04}.json"
        if path.exists():
            continue
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not path.exists():
                yield ds, method, i, path


def probe(name, folder, rank, world, limit):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from safetensors.torch import load_file

    os.chdir(ROOT / "code")
    sys.path.insert(0, os.getcwd())
    from memit import memit_main as base
    from memit_ARE import memit_ARE_main as plus
    from util import nethook

    model_id, revision = MODELS[name]
    options = dict(local_files_only=True, revision=revision)
    tok = AutoTokenizer.from_pretrained(model_id, **options)
    decode = AutoTokenizer.from_pretrained(model_id, padding_side="left", **options)
    tok.pad_token = tok.eos_token
    if name == "llama":
        decode.pad_token_id = tok.eos_token_id
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float32,
            device_map={"": 0},
            attn_implementation="sdpa",
            **options,
        )
        .eval()
        .requires_grad_(False)
    )
    print(
        "model",
        model_id,
        revision,
        "dtype",
        model.dtype,
        transformers.__version__,
        torch.__version__,
    )
    for layer in range(4, 9):
        file = ROOT / "moments" / f"{name}-{layer}.safetensors"
        matrix = load_file(str(file))["mom2"]
        key = (
            model.config._name_or_path.replace("/", "_"),
            f"model.layers.{layer}.mlp.down_proj",
        )
        base.COV_CACHE[key] = plus.COV_CACHE[key] = matrix
        print("moment", key, hashfile(file))
    # New Transformers returns tensors instead of tuples. Wrap only during
    # compute_z's TraceDict callbacks; do not change tensors or loss functions.
    old = nethook.TraceDict

    class CompatibleTrace(old):
        def __init__(self, *args, **kwargs):
            edit = kwargs["edit_output"]

            def wrap(output, layer):
                if not torch.is_tensor(output):
                    return edit(output, layer)
                return edit((output,), layer)[0]

            kwargs["edit_output"] = wrap
            super().__init__(*args, **kwargs)

        def __exit__(self, *args):
            result = super().__exit__(*args)
            for tr in self.values():
                if torch.is_tensor(tr.output):
                    tr.output = (tr.output,)
            return result

    nethook.TraceDict = CompatibleTrace
    rows = {k: (q, r) for k, q, r in cases(name)}
    model_name = "Llama3-8B-Instruct" if name == "llama" else "Qwen2.5-7B-Instruct"
    eos = "<|eot_id|>" if name == "llama" else "<|im_end|>"
    methods = {
        "MEMIT": (base.MEMITHyperParams, base.apply_memit_to_model),
        "MEMIT_ARE": (plus.MEMITAREHyperParams, plus.apply_memit_ARE_to_model),
    }
    tasks = [
        (ds, method, i)
        for i in range(limit)
        for ds, method in JOBS[name]
        if i < (975 if ds == "cf" else 1000)
    ]
    for ds, method, i, path in claim(folder, name, tasks, rank, world):
        cls, edit = methods[method]
        hp = Path("hparams") / method / (model_name + ".json")
        cfg = cls.from_json(hp)
        q, answer = rows[f"{ds}/{i}/0"]
        para, _ = rows[f"{ds}/{i}/1"]
        sample = dict(question=q, para_question=para, answer=answer + eos)
        started = time.time()
        set_seed(2024 + i)
        with (
            path.with_suffix(f".{time.time_ns()}.log").open("x") as detail,
            contextlib.redirect_stdout(detail),
        ):
            saved = edit(model, tok, cfg, [sample])
        assert len(saved) == 5
        try:
            with torch.no_grad():
                norms = {
                    k: (nethook.get_parameter(model, k) - v).norm().item()
                    for k, v in saved.items()
                }
                assert all(0 < val < float("inf") for val in norms.values())
                inp = decode([q, para], padding=True, return_tensors="pt").to("cuda")
                y = model.generate(
                    input_ids=inp.input_ids,
                    attention_mask=inp.attention_mask,
                    do_sample=True,
                    temperature=0.001,
                    max_new_tokens=512,
                    pad_token_id=decode.pad_token_id,
                )
                texts = decode.batch_decode(
                    y[:, inp.input_ids.size(1) :], skip_special_tokens=True
                )
        finally:
            with torch.no_grad():
                for k, v in saved.items():
                    w = nethook.get_parameter(model, k)
                    w.copy_(v)
                    assert torch.equal(w, v)
            del saved
        output = dict(
            model=name,
            ds=ds,
            method=method,
            index=i,
            revision=revision,
            seed=2024 + i,
            log=Path(detail.name).name,
            input=hashfile(SOURCES[ds]),
            params=hashfile(hp),
            start=started,
            end=time.time(),
            norms=norms,
            restored=True,
            predictions=texts,
            answer=answer,
        )
        tmp = path.with_suffix(f".{time.time_ns()}.part")
        with tmp.open("x") as f:
            json.dump(output, f, ensure_ascii=False, allow_nan=False)
        tmp.rename(path)
        print("done", path.name, time.time() - started, flush=True)


def report(folder):
    import numpy as np
    from rouge import Rouge
    from sentence_transformers import SentenceTransformer
    from huggingface_hub import snapshot_download

    encoder = SentenceTransformer(
        snapshot_download(ENC, revision=REV, local_files_only=True), device="cpu"
    )
    rouge = Rouge()
    summary = {}
    config = json.loads((folder / "config.json").read_text())
    for name in config["models"]:
        refs = {k: ref for k, _, ref in cases(name)}
        model_name = "Llama3-8B-Instruct" if name == "llama" else "Qwen2.5-7B-Instruct"
        for ds, method in JOBS[name]:
            count = min(config["limit"], 975 if ds == "cf" else 1000)
            label = f"{name}-{ds}-{method}"
            rows = [
                json.loads((folder / f"{label}-{i:04}.json").read_text())
                for i in range(count)
            ]
            hp = ROOT / "code" / "hparams" / method / (model_name + ".json")
            params, dataset = hashfile(hp), hashfile(SOURCES[ds])
            assert all(
                r["index"] == i
                and r["restored"]
                and r["model"] == name
                and r["revision"] == MODELS[name][1]
                and r["ds"] == ds
                and r["method"] == method
                and r["params"] == params
                and r["input"] == dataset
                and r["seed"] == 2024 + i
                and r["answer"] == refs[f"{ds}/{i}/0"]
                and len(r["predictions"]) == 2
                and len(r["norms"]) == 5
                and (folder / r["log"]).stat().st_size > 0
                for i, r in enumerate(rows)
            )
            gold = [r["answer"] for r in rows]
            encoded = encoder.encode(gold, normalize_embeddings=True)
            for j in range(2):
                hyps = [r["predictions"][j] for r in rows]
                hyps = [p if " " in p else p + " " for p in hyps]
                sim = (encoder.encode(hyps, normalize_embeddings=True) * encoded).sum(1)
                rl = [
                    rouge.get_scores(h, t)[0]["rouge-l"]["r"]
                    if h.strip(" .\n\t")
                    else 0.0
                    for h, t in zip(hyps, gold)
                ]
                vals = np.stack([sim, rl], axis=1) * 100
                assert np.isfinite(vals).all()
                summary[label + "/" + str(j)] = dict(
                    n=count, mean=vals.mean(0).tolist(), cases=vals.tolist()
                )
                print(label, j, count, vals.mean(0), flush=True)
    with (folder / "scores.json").open("x") as f:
        json.dump(summary, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--devices", nargs="+")
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--worker", nargs=4)
    p.add_argument("--report", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.report:
        report(args.report)
    elif args.worker:
        name, folder, rank, world = args.worker
        probe(name, Path(folder), int(rank), int(world), args.limit)
    else:
        assert 1 <= args.limit <= 1000 and args.devices
        run = (
            args.resume or args.out or ROOT / "edited" / str(time.time_ns())
        ).resolve()
        groups = {}
        for spec in args.devices:
            gpu, name = spec.split(":")
            groups.setdefault(name, []).append(gpu)
        print(run, flush=True)
        config = dict(
            models=groups,
            limit=args.limit,
            version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            inputs={k: hashfile(v) for k, v in SOURCES.items()},
            moments={
                f"{m}-{j}": hashfile(ROOT / "moments" / f"{m}-{j}.safetensors")
                for m in groups
                for j in range(4, 9)
            },
            source={
                str(p.relative_to(ROOT)): hashfile(p)
                for d in ("memit", "memit_ARE", "util")
                for p in (ROOT / "code" / d).glob("*.py")
            },
        )
        if args.resume:
            assert not (run / "scores.json").exists()
            assert json.loads((run / "config.json").read_text()) == config
        else:
            run.mkdir(parents=True)
            (run / "config.json").write_text(json.dumps(config, indent=2))
        attempt = str(time.time_ns())
        jobs = []
        for name, devices in groups.items():
            for rank, gpu in enumerate(devices):
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=gpu,
                    HF_HUB_OFFLINE="1",
                    OMP_NUM_THREADS="3",
                    HF_HUB_DISABLE_PROGRESS_BARS="1",
                    PYTORCH_ALLOC_CONF="expandable_segments:True",
                )
                cmd = [
                    sys.executable,
                    "-u",
                    __file__,
                    "--worker",
                    name,
                    str(run),
                    str(rank),
                    str(len(devices)),
                    "--limit",
                    str(args.limit),
                ]
                with (run / f"{gpu}-{attempt}.log").open("xb") as out:
                    jobs.append(
                        subprocess.Popen(
                            cmd, env=env, stdout=out, stderr=subprocess.STDOUT
                        )
                    )
        codes = [p.wait() for p in jobs]
        (run / f"exit-{attempt}.json").write_text(json.dumps(codes))
        if any(codes):
            raise SystemExit(codes)
        report(run)
