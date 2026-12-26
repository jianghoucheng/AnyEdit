"""Score a complete, contiguous prefix. Use system Python, not the edit-time PYTHONPATH."""
import os
import sys
import json
from pathlib import Path
from hashlib import sha256
from importlib.metadata import version
from statistics import stdev
from datetime import datetime, timezone

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
sys.setrecursionlimit(2000)

from rouge import Rouge
from sentence_transformers import SentenceTransformer, util

ROOT = Path(__file__).resolve().parent
MINILM = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SOURCE = ROOT.parents[2] / "anyedit/AKEW/datasets/CounterFact.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main(runs):
    raw = json.loads(SOURCE.read_text())
    hashes, rows = {}, []
    for name in runs:
        assert name.isidentifier()
        folder = ROOT / name
        plan = json.loads((folder / "plan.json").read_text())
        assert plan["sha256"][str(SOURCE)] == digest(SOURCE)
        assert plan["start"] == len(rows)
        assert not any(json.loads((folder / "status.json").read_text())["exits"].values())
        for s in plan["samples"]:
            i = len(rows)
            p = folder / f"row_{i:04d}.json"
            x = json.loads(p.read_text())
            assert all(x[k] == v for k, v in s.items())
            assert x["id"] == i and x["case_id"] == raw[i]["case_id"]
            assert x["answer"] == raw[i]["requested_rewrite"]["fact_new_uns"]
            assert x["reset_exact"] and x["edited_parameters"]
            hashes[str(p.relative_to(ROOT))] = digest(p)
            rows.append(x)
        assert len(rows) == plan["stop"]
    refs = [r["answer"] for r in rows]
    preds = [r["original_prediction"] for r in rows]
    preds = [s if " " in s else s + " " for s in preds]  # experiments/summarize_uns.py
    rouge = Rouge()
    rl = [rouge.get_scores(pred, ref)[0]["rouge-l"]["r"] for pred, ref in zip(preds, refs)]
    print("ROUGE-L recall", sum(rl)/len(rows), flush=True)
    model = SentenceTransformer(str(MINILM), device="cpu", local_files_only=True)
    print(model)
    e1 = model.encode(refs, convert_to_tensor=True)
    e2 = model.encode(preds, convert_to_tensor=True)
    sims = util.cos_sim(e1, e2).diagonal()
    scores = [dict(id=r["id"], case_id=r["case_id"], rouge_l_recall=l, minilm_cosine=c,
                   ref_wordpieces=len(model.tokenizer(ref).input_ids),
                   prediction_wordpieces=len(model.tokenizer(pred).input_ids))
              for r, l, c, ref, pred in zip(rows, rl, sims.tolist(), refs, preds)]
    summary = dict(n=len(rows), runs=runs, rouge_l_recall=sum(rl)/len(rows),
                   minilm_cosine=sims.mean().item(), sample_sd_rouge=stdev(rl),
                   sample_sd_cosine=stdev(sims.tolist()), max_seq_length=model.max_seq_length,
                   reset_verified=sum(r["reset_exact"] for r in rows),
                   max_reserved_bytes=max(r["peak_reserved_bytes"] for r in rows))
    result = dict(summary=summary, scores=scores, source_sha256=hashes,
                  recorded_utc=datetime.now(timezone.utc).isoformat(), minilm=str(MINILM),
                  minilm_sha256=digest(MINILM / "model.safetensors"), scorer_sha256=digest(Path(__file__)),
                  device="cpu", python=sys.version, packages={p: version(p) for p in
                  ("sentence-transformers", "torch", "transformers", "tokenizers", "huggingface-hub", "rouge", "numpy")})
    print(json.dumps(result, indent=2))
    with (ROOT / f"scores_{len(rows)}.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])
