"""Offline, one independent edit per example. Run from baseline/: python -B run.py first8."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata as md
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
CODE = ROOT.parent / "code"
DATA = ROOT.parents[2] / "anyedit"
CF = DATA / "AKEW/datasets/CounterFact.json"
ALPACA = DATA / "UnKE/data/alpaca_data.json"
HP = CODE / "hparams/unke/Llama3-8B-Instruct.json"
LLAMA = Path.home() / ".cache/huggingface/hub/models--NousResearch--Meta-Llama-3-8B-Instruct/snapshots/53346005fb0ef11d3b6a83b12c895cca40156b6c"
DEPS = "/tmp/anyedit_baseline_1224_t4442"
LIMIT = 49_000_000_000  # bytes of PyTorch reserved memory, with headroom for the CUDA context
SEED = 2024


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def launch(out, start, stop):
    out.mkdir()
    (out / "AKEW").symlink_to(CF.parent, target_is_directory=True)
    raw = json.loads(CF.read_text())
    alpaca = json.loads(ALPACA.read_text())
    assert 0 <= start < stop <= len(raw)
    rng = random.Random(SEED)
    samples = []
    for i, row in enumerate(raw[:stop]):
        aux = rng.sample(range(len(alpaca)), 20)
        if i >= start:
            samples.append(dict(id=i, case_id=row["case_id"], pararel_idx=row["pararel_idx"],
                                gpu=i % 4, alpaca_indices=aux))
    inputs = [CF, ALPACA, HP, Path(__file__), CODE / "dsets/counterfact.py",
              CODE / "unke/unke_main.py", CODE / "unke/compute_z.py", CODE / "util/nethook.py",
              CODE / "experiments/evaluate_uns.py", CODE / "experiments/summarize_uns.py",
              LLAMA / "config.json", LLAMA / "generation_config.json", LLAMA / "tokenizer.json"]
    plan = dict(created_utc=stamp(), source_rows=len(raw), selection="ordered [start,stop)",
                start=start, stop=stop, seed=SEED, samples=samples, llama=str(LLAMA),
                weight_blobs={p.name: p.resolve(strict=True).name for p in LLAMA.glob("*.safetensors")},
                code_commit=subprocess.check_output(["git", "-C", CODE, "rev-parse", "HEAD"], text=True).strip(),
                sha256={str(p): digest(p) for p in inputs}, hparams=json.loads(HP.read_text()),
                torch_limit_bytes=LIMIT, command=sys.argv)
    write(out / "plan.json", plan)
    print(stamp(), "FIXED", [(s["id"], s["case_id"]) for s in samples], flush=True)
    workers = {}
    for gpu in sorted({s["gpu"] for s in samples}):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONHASHSEED=str(SEED),
                   PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=DEPS, OMP_NUM_THREADS="4",
                   HF_HOME=f"{DEPS}/hf", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                   TOKENIZERS_PARALLELISM="false", CUDA_CACHE_DISABLE="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        with (out / f"gpu{gpu}.log").open("x") as log:
            p = subprocess.Popen([sys.executable, "-uB", __file__, out.name, "--worker", str(gpu)],
                                 env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        workers[gpu] = p
        print(stamp(), gpu, "pid", p.pid, flush=True)
    status = {gpu: p.wait() for gpu, p in workers.items()}
    print(stamp(), "exit codes", status, flush=True)
    write(out / "status.json", dict(finished_utc=stamp(), exits=status))
    if any(status.values()):
        raise SystemExit(1)


def worker(out, gpu):
    assert gpu in range(4) and os.environ["CUDA_VISIBLE_DEVICES"] == str(gpu)
    plan = json.loads((out / "plan.json").read_text())
    sys.path.insert(0, str(CODE))
    os.chdir(CODE)  # util.globals reads globals.yml relative to cwd
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from dsets.counterfact import CounterFactDataset, get_llama_without_answer
    from unke import unkeHyperParams, apply_unke_to_model
    os.chdir(ROOT)

    assert torch.cuda.device_count() == 1 and md.version("transformers") == "4.44.2"
    free, total = torch.cuda.mem_get_info()
    print(stamp(), "start", os.getpid(), gpu, torch.cuda.get_device_name(), free, total)
    if free < LIMIT + 4_000_000_000:
        raise RuntimeError("Not enough free VRAM; do not disturb existing jobs")
    torch.cuda.set_per_process_memory_fraction(LIMIT / total)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(sys.version, torch.version.cuda, {p: md.version(p) for p in
          ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy", "safetensors", "accelerate", "pyyaml")})
    hp = unkeHyperParams.from_json(HP)
    assert hp.layers == [7] and hp.ex_data_num == 20
    ds = CounterFactDataset(out, model_name=hp.model_name, size=plan["stop"])
    alpaca = json.loads(ALPACA.read_text())
    tok = AutoTokenizer.from_pretrained(LLAMA, local_files_only=True)
    tok.pad_token = tok.eos_token
    gen = AutoTokenizer.from_pretrained(LLAMA, local_files_only=True, padding_side="left")
    gen.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(LLAMA, local_files_only=True).cuda()
    assert model.dtype == torch.float32 and not model.training
    print(stamp(), "loaded", model.dtype, model.config._attn_implementation, model.generation_config)
    params = dict(model.named_parameters())
    edit_names = {k for k in params if k.startswith("model.layers.7.")}
    versions = {k: v._version for k, v in params.items() if k not in edit_names}
    flags = {k: v.requires_grad for k, v in params.items()}
    original = {k: params[k].detach().cpu() for k in edit_names}
    for s in plan["samples"]:
        if s["gpu"] != gpu:
            continue
        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        row = ds[s["id"]]
        assert row["id"] == s["id"] and row["answer"].endswith("<|eot_id|>")
        aux = [alpaca[j] for j in s["alpaca_indices"]]
        ex = [get_llama_without_answer(a["instruction"] + a["input"]) + a["output"] for a in aux]
        print(stamp(), "BEGIN", s, "aux_max_len", max(map(len, tok(ex).input_ids)))
        backup = apply_unke_to_model(model, tok, hp, [row], ex_data=ex)
        try:
            assert set(backup) == edit_names
            assert all(torch.equal(v.cpu(), original[k]) for k, v in backup.items())
            changed = sorted(k for k, v in backup.items() if not torch.equal(v, params[k]))
            assert changed
            t1 = time.monotonic()
            q = gen([row["question"], row["para_question"]], return_tensors="pt", padding=True)
            with torch.no_grad():
                ids = model.generate(input_ids=q.input_ids.cuda(), attention_mask=q.attention_mask.cuda(),
                                     do_sample=True, temperature=0.001, max_new_tokens=512)
            new = ids[:, q.input_ids.shape[1]:].cpu()
            pred = gen.batch_decode(new, skip_special_tokens=True)
            print(stamp(), "OUTPUT", row["id"], repr(pred))
        finally:
            with torch.no_grad():
                for k, v in backup.items():
                    params[k].copy_(v)
                model.zero_grad(set_to_none=True)
                for k, p in params.items():
                    p.requires_grad_(flags[k])
            assert all(torch.equal(params[k].detach().cpu(), v) for k, v in original.items())
            assert all(params[k]._version == n for k, n in versions.items())
            assert all(p.grad is None and p.requires_grad == flags[k] for k, p in params.items())
            del backup
        result = dict(**s, question=row["question"], para_question=row["para_question"],
                      answer=row["answer"].removesuffix("<|eot_id|>"),
                      original_prediction=pred[0], para_prediction=pred[1],
                      gen_input_ids=q.input_ids.tolist(), new_token_ids=new.tolist(),
                      edited_parameters=changed, backed_up=sorted(edit_names),
                      verified_other_parameters=len(versions), reset_exact=True,
                      edit_seconds=t1-t0, total_seconds=time.monotonic()-t0, finished_utc=stamp(),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
        write(out / f"row_{s['id']:04d}.json", result)
        print(stamp(), "RESET_OK", s["id"], result["total_seconds"], result["peak_reserved_bytes"])
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=8)
    parser.add_argument("--worker", type=int, choices=range(4))
    args = parser.parse_args()
    assert args.name.isidentifier()
    if args.worker is None:
        launch(ROOT / args.name, args.start, args.stop)
    else:
        worker(ROOT / args.name, args.worker)
