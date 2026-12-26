"""Verify the archived 975-case run with the generation and scoring environments separated."""

import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path

from run import ALPACA, CF, CODE, DEPS, LLAMA, ROOT, SEED

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4")
RUN = ROOT / "all975"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows():
    score = json.loads((ROOT / "scores_975.json").read_text())
    assert score["summary"]["n"] == 975 and score["summary"]["runs"] == ["all975"]
    assert not any(json.loads((RUN / "status.json").read_text())["exits"].values())
    plan = json.loads((RUN / "plan.json").read_text())
    assert all(digest(Path(p)) == v for p, v in plan["sha256"].items())
    rng = random.Random(SEED)
    alpaca = json.loads(ALPACA.read_text())
    data = json.loads(CF.read_text())
    assert len(data) == len(plan["samples"]) == 975
    for i, (s, source) in enumerate(zip(plan["samples"], data, strict=True)):
        p = RUN / f"row_{i:04d}.json"
        assert digest(p) == score["source_sha256"][str(p.relative_to(ROOT))]
        r = json.loads(p.read_text())
        assert all(r[k] == v for k, v in s.items())
        assert r["id"] == i and r["case_id"] == source["case_id"]
        assert (
            r["reset_exact"] and r["peak_reserved_bytes"] <= plan["torch_limit_bytes"]
        )
        assert r["alpaca_indices"] == rng.sample(range(len(alpaca)), 20)
        assert r["answer"] == source["requested_rewrite"]["fact_new_uns"]
        for key, q in [
            ("question", source["requested_rewrite"]["prompt_full"]),
            ("para_question", source["paraphrase_prompts"][0]),
        ]:
            assert r[key] == (
                "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
                + q
                + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        yield r


def tokens():
    import transformers

    assert transformers.__version__ == "4.44.2"
    tok = transformers.AutoTokenizer.from_pretrained(
        LLAMA, local_files_only=True, padding_side="left"
    )
    tok.pad_token = tok.eos_token
    for r in rows():
        assert (
            tok([r["question"], r["para_question"]], padding=True).input_ids
            == r["gen_input_ids"]
        )
        assert tok.batch_decode(r["new_token_ids"], skip_special_tokens=True) == [
            r["original_prediction"],
            r["para_prediction"],
        ], r["id"]
    print("4.44.2: 975 input pairs and 1950 decoded answers match.")


def metrics():
    from score import MINILM
    import transformers

    score = json.loads((ROOT / "scores_975.json").read_text())
    assert digest(MINILM / "model.safetensors") == score["minilm_sha256"]
    assert digest(ROOT / "score.py") == score["scorer_sha256"]
    spec = importlib.util.spec_from_file_location(
        "public", CODE / "experiments/summarize_uns.py"
    )
    public = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(public)
    encoder = public.SentenceTransformer
    public.SentenceTransformer = lambda path, device: encoder(
        path, device="cpu", local_files_only=True
    )
    public.args = SimpleNamespace(model_path=str(MINILM), device=0)
    data = list(rows())
    print(
        "Scoring:",
        transformers.__version__,
        "Exact matches:",
        sum(r["answer"] == r["original_prediction"] for r in data),
    )
    for key in ["original_prediction", "para_prediction"]:
        values = public.calculate_metrics(
            [dict(answer=r["answer"], original_prediction=r[key]) for r in data]
        )
        print(key, values)
        if key == "original_prediction":
            assert abs(values["ROUGE-L"] - score["summary"]["rouge_l_recall"]) < 1e-10
            assert abs(values["Bert Score"] - score["summary"]["minilm_cosine"]) < 1e-6
    print("PASS")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    if sys.argv[1:] == ["tokens"]:
        tokens()
    else:
        subprocess.run(
            [sys.executable, "-B", __file__, "tokens"],
            env=dict(os.environ, PYTHONPATH=DEPS),
            check=True,
        )
        metrics()
