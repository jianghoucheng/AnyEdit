"""Compare both implementations on the exact same 1,000 UnKEBench cases per model."""

import csv
import os
import sys

import numpy as np
from verify_edits import FULL, ROOT, check_logs, digest, read, rescore

MATCH = ROOT / "edited/1798166637467620781/matched"
LABELS = ["llama-unke-MEMIT", "qwen-unke-MEMIT_ARE"]


def verify():
    old = read(FULL / "config.json")
    new = read(MATCH / "config.json")
    assert all(
        old[k] == new[k] for k in ("limit", "version", "source", "inputs", "moments")
    )
    assert new["launcher"] == digest(ROOT / "matched.py")
    assert new["pretest"] == digest(ROOT / "pretest.py")
    runs = check_logs(MATCH, LABELS)
    other = check_logs(FULL)
    for label, rows in runs.items():
        control = other[
            label.removesuffix("_ARE") if label.endswith("_ARE") else label + "_ARE"
        ]
        for left, right in zip(rows, control, strict=True):
            assert all(
                left[k] == right[k]
                for k in ("index", "seed", "input", "revision", "answer", "model", "ds")
            )
            assert left["params"] == new["parameters"][left["model"]]
    rescore(runs, MATCH)
    scores = read(FULL / "scores.json") | read(MATCH / "scores.json")
    output = []
    for model in ("llama", "qwen"):
        for j, query in enumerate(("original", "paraphrase")):
            base, plus = [
                np.asarray(scores[f"{model}-unke-{method}/{j}"]["cases"])
                for method in ("MEMIT", "MEMIT_ARE")
            ]
            assert base.shape == plus.shape == (1000, 2)
            for k, metric in enumerate(("MiniLM", "ROUGE-L")):
                diff = plus[:, k] - base[:, k]
                output.append(
                    [
                        model,
                        query,
                        metric,
                        len(diff),
                        base[:, k].mean(),
                        plus[:, k].mean(),
                        diff.mean(),
                    ]
                )
    with (ROOT / "matched_comparison.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(
            ["model", "query", "metric", "n", "MEMIT", "MEMIT+", "paired_difference"]
        )
        w.writerows(output)
    print(
        "PASS: 2000 matched edits. Paired differences are between released implementations."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    sys.setrecursionlimit(2500)
    verify()
