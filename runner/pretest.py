"""Measure the independent pre-edit baseline.

Each invocation has its own immutable run directory. Decoding is batched and
uses the model defaults plus the three flags from experiments/evaluate_uns.py.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent.parent / "anyedit"
MODELS = {
    "llama": (
        "NousResearch/Meta-Llama-3-8B-Instruct",
        "53346005fb0ef11d3b6a83b12c895cca40156b6c",
    ),
    "qwen": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
}
ENC = "sentence-transformers/all-MiniLM-L6-v2"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SOURCES = {
    "unke": DATA / "UnKE/data/final_data_v3.json",
    "cf": DATA / "AKEW/datasets/CounterFact.json",
}


def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cases(model):
    for ds, path in SOURCES.items():
        rows = json.loads(path.read_text())
        assert len(rows) == {"unke": 1000, "cf": 975}[ds]
        for i, r in enumerate(rows):
            if ds == "cf":
                req = r["requested_rewrite"]
                qs = req["prompt_full"], r["paraphrase_prompts"][0]
                ref = req["fact_new_uns"]
            else:
                qs = r["question"], r["para_question"]
                ref = r["answer"]
            for j, q in enumerate(qs):
                if model == "llama":
                    prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{q}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                else:
                    prompt = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
                yield f"{ds}/{i}/{j}", prompt, ref


def generate(name, folder):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    model_id, rev = MODELS[name]
    params = dict(revision=rev, local_files_only=True)
    set_seed(2024)
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left", **params)
    if name == "llama":
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        **params,
    ).eval()
    settings = dict(
        do_sample=True,
        temperature=0.001,
        max_new_tokens=512,
        pad_token_id=tok.pad_token_id,
    )
    batch = 96
    meta = dict(
        model=model_id,
        revision=rev,
        seed=2024,
        batch=batch,
        settings=settings,
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        dtype=str(model.dtype),
        start=time.time(),
        generation=model.generation_config.to_dict(),
        inputs={ds: hashfile(p) for ds, p in SOURCES.items()},
        program=hashfile(Path(__file__)),
    )
    (folder / "config.json").write_text(json.dumps(meta, indent=2))
    records = list(cases(name))
    with torch.inference_mode(), (folder / "outputs.jsonl").open("x") as f:
        for start in range(0, len(records), batch):
            group = records[start : start + batch]
            tokens = tok(
                [q for _, q, _ in group], return_tensors="pt", padding=True
            ).to("cuda")
            output = model.generate(
                input_ids=tokens.input_ids,
                attention_mask=tokens.attention_mask,
                **settings,
            )
            y = output[:, tokens.input_ids.size(1) :].cpu()
            decoded = tok.batch_decode(y, skip_special_tokens=True)
            for (key, _, _), pred in zip(group, decoded, strict=True):
                print(json.dumps([key, pred], ensure_ascii=False), file=f)
            f.flush()
            print(name, start, len(group), y.size(1), time.time(), flush=True)
    (folder / "complete.json").write_text(
        json.dumps(dict(end=time.time(), sha256=hashfile(folder / "outputs.jsonl")))
    )


def score(name, folder):
    import torch
    from rouge import Rouge
    from sentence_transformers import SentenceTransformer
    from huggingface_hub import snapshot_download

    assert (
        hashfile(folder / "outputs.jsonl")
        == json.loads((folder / "complete.json").read_text())["sha256"]
    )
    outputs = [
        json.loads(line) for line in (folder / "outputs.jsonl").read_text().splitlines()
    ]
    data = list(cases(name))
    assert [x[0] for x in outputs] == [x[0] for x in data] and len(data) == 3950
    encoder = SentenceTransformer(
        snapshot_download(ENC, revision=REV, local_files_only=True), device="cuda"
    )
    predictions = [p if " " in p else p + " " for _, p in outputs]
    refs = [r for _, _, r in data]
    opts = dict(
        batch_size=128,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    sim = (
        (encoder.encode(predictions, **opts) * encoder.encode(refs, **opts))
        .sum(1)
        .cpu()
        .numpy()
    )
    assert np.isfinite(sim).all()
    rouge = Rouge()
    metrics = {}
    for (key, pred), hyp, ref, s in zip(outputs, predictions, refs, sim, strict=True):
        # Empty predictions count as misses, never silently drop rows.
        r = (
            rouge.get_scores(hyp, ref)[0]["rouge-l"]["r"]
            if hyp.strip(" .\n\t")
            else 0.0
        )
        metrics[key] = [float(s), r]
    summary = {}
    for ds in SOURCES:
        for j in range(2):
            rows = [
                v
                for k, v in metrics.items()
                if k.startswith(ds + "/") and k.endswith("/" + str(j))
            ]
            summary[f"{ds}/{j}"] = dict(
                n=len(rows), sim_rl=(100 * np.mean(rows, axis=0)).tolist()
            )
    summary["empty"] = sum(not p.strip() for k, p in outputs)
    summary["encoder"] = [ENC, REV, encoder.max_seq_length]
    summary["torch"] = torch.__version__
    (folder / "per_case.json").write_text(json.dumps(metrics))
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(name, summary)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        action, name, directory = sys.argv[1:]
        {"generate": generate, "score": score}[action](name, Path(directory))
    else:
        run = ROOT / "pretest" / str(time.time_ns())
        run.mkdir(parents=True)
        print(run, flush=True)
        for action in ["generate", "score"]:
            jobs = []
            for gpu, name in enumerate(MODELS, 4):
                folder = run / name
                folder.mkdir(exist_ok=True)
                with (folder / f"{action}.log").open("xb") as f:
                    env = dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=str(gpu),
                        HF_HUB_OFFLINE="1",
                        OMP_NUM_THREADS="3",
                        HF_HUB_DISABLE_PROGRESS_BARS="1",
                        PYTORCH_ALLOC_CONF="expandable_segments:True",
                    )
                    jobs.append(
                        subprocess.Popen(
                            [sys.executable, "-u", __file__, action, name, str(folder)],
                            env=env,
                            stdout=f,
                            stderr=subprocess.STDOUT,
                        )
                    )
            codes = [j.wait() for j in jobs]
            print(action, codes, flush=True)
            if any(codes):
                raise SystemExit(1)
