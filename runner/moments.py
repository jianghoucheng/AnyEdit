"""Compute MEMIT second moments on the original seed-1 population in resumable shards.

One forward through layers 0..8 accumulates the five *uncentered* sums X^T X
at down-projection inputs. Store token counts, not equal weights per shard.
Compute new shards with FP32 matrix products and BF16 model forward passes.
"""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from pretest import MODELS
from wiki import folder

SHARDS = 16
FILES = folder / "stats"
LAYER_IDS = list(range(4, 9))


def run(name):
    model_id, rev = MODELS[name]
    meta = json.loads((folder / "sample.json").read_text())
    with (folder / "wikipedia.jsonl").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"]
    params = dict(revision=rev, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(model_id, **params)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
            **params,
        )
        .eval()
        .requires_grad_(False)
    )
    model.model.layers = model.model.layers[:9]
    # Lower memory use for parallel generation; only the decoder is needed.
    model.lm_head = None
    torch.cuda.empty_cache()
    cap = 4096 if name == "qwen" else model.config.max_position_embeddings
    width = model.config.intermediate_size
    torch.set_float32_matmul_precision("highest")
    print(name, rev, "cap", cap, "dim", width, "time", time.time(), flush=True)
    accum = {
        str(i): torch.zeros((width, width), dtype=torch.float32, device="cuda")
        for i in LAYER_IDS
    }

    def record(k):
        def hook(module, inputs):
            values = inputs[0][mask].float()
            accum[k].addmm_(values.T, values)

        return hook

    for i in LAYER_IDS:
        model.model.layers[i].mlp.down_proj.register_forward_pre_hook(record(str(i)))
    for s in range(SHARDS):
        path = FILES / f"{name}-{s:02}"
        if path.with_suffix(".json").exists():
            continue
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if path.with_suffix(".json").exists():
                continue
            rows, indices = [], []
            with (folder / "wikipedia.jsonl").open() as f:
                for j, line in enumerate(f):
                    if j % SHARDS == s:
                        i, _, text = json.loads(line)
                        assert i == meta["indices"][j]
                        rows.append(text)
                        indices.append(i)
            assert len(rows) == 6250
            ids = tok(
                rows, truncation=True, max_length=cap, return_attention_mask=False
            )["input_ids"]
            del rows
            ids.sort(key=len, reverse=True)
            assert len(ids[-1]) > 0
            for x in accum.values():
                x.zero_()
            start = count = 0
            threshold = 0
            with torch.no_grad():
                while start < len(ids):
                    size = len(ids[start])
                    batch = ids[start : start + min(128, max(1, 8192 // size))]
                    data = torch.nn.utils.rnn.pad_sequence(
                        [torch.tensor(r) for r in batch],
                        batch_first=True,
                        padding_value=-1,
                    ).to("cuda")
                    mask = data.ge(0)
                    model.model(
                        input_ids=data.clamp_min(0),
                        attention_mask=mask.long(),
                        use_cache=False,
                    )
                    count += sum(map(len, batch))
                    start += len(batch)
                    if start >= threshold:
                        torch.cuda.synchronize()
                        print(
                            "shard",
                            s,
                            "docs",
                            start,
                            "tokens",
                            count,
                            "time",
                            time.time(),
                            flush=True,
                        )
                        threshold += 500
            assert count == sum(map(len, ids)) and all(
                torch.isfinite(x).all() for x in accum.values()
            )
            out = path.with_suffix(".safetensors")
            save_file(accum, str(out))
            with out.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            report = dict(
                model=model_id,
                revision=rev,
                shard=s,
                docs=len(indices),
                tokens=count,
                sha256=digest,
                input=meta["sha256"],
                end=time.time(),
            )
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(report))
            tmp.replace(path.with_suffix(".json"))
            print("done", report, flush=True)


def combine(name):
    import safetensors

    paths = [FILES / f"{name}-{s:02}" for s in range(SHARDS)]
    meta = json.loads((folder / "sample.json").read_text())
    reports = [json.loads(p.with_suffix(".json").read_text()) for p in paths]
    for j, (p, r) in enumerate(zip(paths, reports)):
        assert (
            j == r["shard"]
            and r["input"] == meta["sha256"]
            and r["revision"] == MODELS[name][1]
        )
        with p.with_suffix(".safetensors").open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == r["sha256"]
    assert sum(r["docs"] for r in reports) == 100000
    n = sum(r["tokens"] for r in reports)
    for i in LAYER_IDS:
        total = None
        for p in paths:
            with safetensors.safe_open(
                str(p.with_suffix(".safetensors")), framework="pt"
            ) as f:
                x = f.get_tensor(str(i))
                if total is None:
                    total = x.double()
                else:
                    total.add_(x)
        result = total.div_(n).float()
        assert torch.isfinite(result).all() and (result.diag() >= 0).all()
        save_file(
            {"mom2": result},
            str(folder / f"{name}-{i}.safetensors"),
            metadata={"count": str(n)},
        )
        print(name, i, n, flush=True)


if __name__ == "__main__":
    FILES.mkdir(exist_ok=True, parents=True)
    if sys.argv[1] == "worker":
        run(sys.argv[2])
    elif sys.argv[1] == "combine":
        combine(sys.argv[2])
    else:
        log = folder / str(time.time_ns())
        log.mkdir()
        procs = []
        print(log, flush=True)
        for spec in sys.argv[1:]:
            gpu, name = spec.split(":")
            assert name in MODELS
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=gpu,
                HF_HUB_OFFLINE="1",
                HF_HUB_DISABLE_PROGRESS_BARS="1",
                OMP_NUM_THREADS="3",
                RAYON_NUM_THREADS="3",
                PYTORCH_ALLOC_CONF="expandable_segments:True",
            )
            with (log / f"{gpu}-{name}.log").open("xb") as f:
                procs.append(
                    subprocess.Popen(
                        [sys.executable, "-u", __file__, "worker", name],
                        env=env,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                    )
                )
        codes = [p.wait() for p in procs]
        (log / "exit.json").write_text(json.dumps(codes))
        if any(codes):
            raise SystemExit(codes)
