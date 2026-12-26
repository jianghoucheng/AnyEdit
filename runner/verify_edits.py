"""Read-only replay of scoring from saved answers. No model editing or network access."""

import ast
import csv
import hashlib
import json
import math
import os
import re
import sys

import numpy as np
from pretest import ROOT, MODELS, SOURCES, REV, ENC, cases

FULL = ROOT / "edited/1798122325831277094/full"
GROUPS = {
    ("0", "0", "MEMIT+"): "llama-unke-MEMIT_ARE",
    ("0", "1", "MEMIT+"): "llama-cf-MEMIT_ARE",
    ("0", "1", "MEMIT"): "llama-cf-MEMIT",
    ("1", "0", "MEMIT"): "qwen-unke-MEMIT",
}


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_logs(folder=FULL, labels=GROUPS.values()):
    cfg = read(folder / "config.json")
    count = sum(975 if "-cf-" in name else 1000 for name in labels)
    assert cfg["version"] == digest(ROOT / "edited.py")
    assert all(digest(ROOT / f) == h for f, h in cfg["source"].items())
    assert cfg["inputs"] == {ds: digest(p) for ds, p in SOURCES.items()}
    (exit_file,) = folder.glob("exit-*.json")
    assert read(exit_file) == [0] * 8 and not list(folder.glob("*.part"))
    names = set()
    for model, gpus in cfg["models"].items():
        for gpu in gpus:
            (path,) = folder.glob(f"{gpu}-*.log")
            log = path.read_text()
            assert "Traceback" not in log and MODELS[model][1] in log
            assert all(cfg["moments"][f"{model}-{j}"] in log for j in range(4, 9))
            for file in re.findall(r"^done (\S+\.json) ", log, re.M):
                assert file not in names and file.startswith(model + "-")
                names.add(file)
    assert len(names) == count
    groups = {}
    logs = set()
    for label in labels:
        model, ds, method = label.split("-")
        refs = {k: ref for k, _, ref in cases(model)}
        hp = "Llama3-8B-Instruct" if model == "llama" else "Qwen2.5-7B-Instruct"
        params = digest(ROOT / "code/hparams" / method / (hp + ".json"))
        rows = []
        for i in range(975 if ds == "cf" else 1000):
            name = f"{label}-{i:04d}.json"
            names.remove(name)
            r = read(folder / name)
            assert (r["model"], r["ds"], r["method"], r["index"]) == (
                model,
                ds,
                method,
                i,
            )
            assert (
                r["answer"] == refs[f"{ds}/{i}/0"] and r["revision"] == MODELS[model][1]
            )
            assert (
                r["seed"] == 2024 + i
                and r["input"] == cfg["inputs"][ds]
                and r["params"] == params
            )
            assert (
                r["restored"] and r["end"] >= r["start"] and len(r["predictions"]) == 2
            )
            assert set(r["norms"]) == {
                f"model.layers.{j}.mlp.down_proj.weight" for j in range(4, 9)
            }
            assert all(math.isfinite(v) and v > 0 for v in r["norms"].values())
            detail = r["log"]
            assert detail.startswith(name[:-5] + ".") and detail not in logs
            logs.add(detail)
            log = (folder / detail).read_text()
            assert log.count("upd norm") == 5 and "Traceback" not in log, detail
            rows.append(r)
        groups[label] = rows
    assert not names and len(logs) == count
    print(f"Verified {count} case logs, completion events and restoration flags.")
    return groups


def rescore(groups, folder=FULL):
    import torch
    from rouge import Rouge
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(
        snapshot_download(ENC, revision=REV, local_files_only=True), device="cpu"
    )
    rouge = Rouge()
    saved = read(folder / "scores.json")
    assert len(saved) == 2 * len(groups)
    result = {}
    for label, rows in groups.items():
        gold = [r["answer"] for r in rows]
        refs = encoder.encode(gold, convert_to_tensor=True, show_progress_bar=False)
        values = []
        for j in range(2):
            pred = [r["predictions"][j] for r in rows]
            hyp = [v if " " in v else v + " " for v in pred]
            enc = encoder.encode(hyp, convert_to_tensor=True, show_progress_bar=False)
            sim = torch.nn.functional.cosine_similarity(refs, enc).numpy()
            rl = [
                rouge.get_scores(p, t)[0]["rouge-l"]["r"] if p.strip(" .\n\t") else 0
                for p, t in zip(hyp, gold, strict=True)
            ]
            scores = np.column_stack((sim, rl)) * 100
            record = saved[f"{label}/{j}"]
            assert record["n"] == len(rows) and np.isfinite(scores).all()
            np.testing.assert_allclose(scores, record["cases"], rtol=0, atol=1e-4)
            np.testing.assert_allclose(
                scores.mean(0), record["mean"], rtol=0, atol=1e-5
            )
            values.extend(record["mean"])
            print(
                label,
                j,
                len(rows),
                record["mean"],
                "empty",
                sum(not s.strip() for s in hyp),
            )
        result[label] = values
    return result


def compare(result):
    baseline = (ROOT / "baseline/verify_full_975.log").read_text()
    assert baseline.strip().endswith("PASS")
    values = []
    for key in ["original_prediction", "para_prediction"]:
        (line,) = [s for s in baseline.splitlines() if s.startswith(key + " ")]
        metrics = ast.literal_eval(line.split(" ", 1)[1])
        values.extend([100 * metrics["Bert Score"], 100 * metrics["ROUGE-L"]])
    result["llama-cf-UnKE"] = values
    labels = {**GROUPS, ("0", "1", "UnKE"): "llama-cf-UnKE"}
    output = []
    with (ROOT / "overlap.csv").open() as f:
        for r in list(csv.reader(f))[1:]:
            label = labels.get(tuple(r[:3]))
            if not label:
                continue
            j = int(r[3])
            new = result[label][j]
            main, app = map(float, r[6:8])
            output.append(
                [
                    label,
                    ("original", "paraphrase")[j // 2],
                    ("MiniLM", "ROUGE-L")[j % 2],
                    *r[4:8],
                    new,
                    new - main,
                    new - app,
                    int(main != app),
                ]
            )
    assert len(output) == 20 and sum(r[-1] for r in output) == 7
    with (ROOT / "edited_comparison.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            "group,query,metric,main_line,appendix_line,main,appendix,new,new_minus_main,new_minus_appendix,conflict".split(
                ","
            )
        )
        w.writerows(output)
    print("PASS: 20 comparisons, including all seven conflicting pairs")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    sys.setrecursionlimit(2500)
    compare(rescore(check_logs()))
