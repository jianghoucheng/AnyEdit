"""Compute per-example metrics from saved predictions in a separate CPU process."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import time

from pretest import ROOT, MODELS, ENC, REV, cases
from project_moments import digest, load, save

FULL = ROOT / "edited/1798122325831277094/full"
PAIR = ROOT / "edited/1798166637467620781/matched"
UNKE = ROOT / "baseline/all975"
PRE = ROOT / "pretest/1798120114453682112"
MQ = ROOT / "pre_mquake/1798170932801441755"
SIZES = {"unke": 1000, "cf": 975, "mquake": 354}


def h(text):
    return hashlib.sha256(text.encode()).hexdigest()


def pre(model, dirs, refs, expected):
    found = {}
    for d in dirs:
        cfg = load(d / "config.json")
        assert cfg["revision"] == MODELS[model][1] and cfg["program"] == digest(
            ROOT / "pretest.py"
        )
        assert digest(d / "outputs.jsonl") == load(d / "complete.json")["sha256"]
        for line in (d / "outputs.jsonl").read_text().splitlines():
            k, p = json.loads(line)
            assert k not in found
            found[k] = p
    assert found.keys() == expected.keys()
    for ds in sorted({key.split("/")[0] for key in found}):
        for j in range(1 if ds == "mquake" else 2):
            keys = [f"{ds}/{i}/{j}" for i in range(SIZES[ds])]
            yield (
                f"{model}-{ds}-Pre/{j}",
                [(refs[k], found[k], expected[k]) for k in keys],
            )


def collect(dest):
    import pre_mquake
    from verify_edits import check_logs
    from verify_matched import LABELS

    for m in MODELS:
        refs = {k: r for k, _, r in cases(m)}
        d = PRE / m
        yield from pre(
            m,
            [d],
            refs,
            {k: [100 * x for x in v] for k, v in load(d / "per_case.json").items()},
        )
        refs = {k: r for k, _, r in pre_mquake.cases(m)}
        yield from pre(
            m,
            [MQ / str(i) for i in pre_mquake.DEV[m]],
            refs,
            dict(zip(refs, load(MQ / (m + "_scores.json")), strict=True)),
        )
    for d in (FULL, PAIR):
        data = check_logs(d, LABELS) if d == PAIR else check_logs(d)
        score = load(d / "scores.json")
        with (dest / (d.name + "_events.csv")).open("x") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "group",
                    "index",
                    "seed",
                    "start",
                    "end",
                    "restored",
                    "parameter_sha256",
                    "log_sha256",
                    "record_sha256",
                    "update_norms",
                ]
            )
            for label, rows in data.items():
                for r in rows:
                    p = d / f"{label}-{r['index']:04d}.json"
                    w.writerow(
                        [
                            label,
                            r["index"],
                            r["seed"],
                            r["start"],
                            r["end"],
                            r["restored"],
                            r["params"],
                            digest(d / r["log"]),
                            digest(p),
                            json.dumps(r["norms"], sort_keys=True),
                        ]
                    )
                for j in (0, 1):
                    key = f"{label}/{j}"
                    yield (
                        key,
                        [
                            (r["answer"], r["predictions"][j], v)
                            for r, v in zip(rows, score[key]["cases"], strict=True)
                        ],
                    )
    records = load(ROOT / "baseline/scores_975.json")
    assert len(records["source_sha256"]) == 975 and not any(
        load(UNKE / "status.json")["exits"].values()
    )
    rows = []
    with (dest / "unke_events.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "index",
                "gpu",
                "finished_utc",
                "edit_seconds",
                "total_seconds",
                "reset_exact",
                "record_sha256",
            ]
        )
        for i, s in enumerate(records["scores"]):
            p = UNKE / f"row_{i:04d}.json"
            r = load(p)
            sha = digest(p)
            assert sha == records["source_sha256"]["all975/" + p.name]
            assert r["id"] == s["id"] == i and r["reset_exact"]
            w.writerow(
                [
                    i,
                    r["gpu"],
                    r["finished_utc"],
                    r["edit_seconds"],
                    r["total_seconds"],
                    r["reset_exact"],
                    sha,
                ]
            )
            rows.append(
                (
                    r["answer"],
                    r["original_prediction"],
                    r["para_prediction"],
                    [s["minilm_cosine"] * 100, s["rouge_l_recall"] * 100],
                )
            )
    for j in (0, 1):
        yield (
            f"llama-cf-UnKE/{j}",
            [(row[0], row[j + 1], row[3] if not j else None) for row in rows],
        )


def score(dest):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from huggingface_hub import snapshot_download
    from rouge import Rouge
    from nltk.translate.bleu_score import sentence_bleu

    encoder = SentenceTransformer(
        snapshot_download(ENC, revision=REV, local_files_only=True), device="cpu"
    )
    rouge = Rouge()
    report = {}
    count = 0
    vectors = {}
    for key, rows in collect(dest):
        name, idx = key.split("/")
        _, ds, _ = name.split("-")
        assert len(rows) == SIZES[ds] and key not in report
        gold, raw, old = zip(*rows, strict=True)
        preds = [p if " " in p else p + " " for p in raw]
        opts = dict(normalize_embeddings=True, show_progress_bar=False, batch_size=64)
        if (ds, idx) not in vectors:
            vectors[ds, idx] = (gold, encoder.encode(list(gold), **opts))
        saved, ref = vectors[ds, idx]
        assert gold == saved
        hyp = encoder.encode(preds, **opts)
        sims = (ref * hyp).sum(1)
        results = []
        for g, p, s in zip(gold, preds, sims, strict=True):
            if p.strip(" .\t\n"):
                r = rouge.get_scores(p, g)[0]
                values = [
                    float(s),
                    r["rouge-l"]["r"],
                    sentence_bleu([g], p),
                    r["rouge-1"]["r"],
                    r["rouge-2"]["r"],
                ]
            else:
                values = [float(s), 0, 0, 0, 0]
            results.append([v * 100 for v in values])
        array = np.asarray(results)
        assert np.isfinite(array).all() and array.shape == (len(rows), 5)
        if old[0] is not None:
            diff = np.max(np.abs(array[:, :2] - np.array(old)), axis=0)
            print(key, "max absolute deviation from saved item scores", diff)
            assert diff[0] < 0.005 and diff[1] < 1e-8, (key, diff)
        else:
            assert key == "llama-cf-UnKE/1"
            assert np.allclose(
                array.mean(0)[:2], [59.05355811119, 32.55977285069], rtol=0, atol=0.0001
            )
        file = dest / (key.replace("/", "_") + ".json")
        save(file, results)
        count += len(rows)
        report[key] = dict(
            file=file.name,
            sha256=digest(file),
            n=len(rows),
            empty=sum(not p.strip() for p in raw),
            target_sha256=h(json.dumps(gold)),
            prediction_sha256=h(json.dumps(raw)),
            means=array.mean(0).tolist(),
            item_se=(array.std(0, ddof=1) / math.sqrt(len(rows))).tolist(),
        )
        print(
            key,
            len(rows),
            report[key]["means"],
            "empty",
            report[key]["empty"],
            flush=True,
        )
    assert count == 8608 + 2 * 6925 and len(report) == 24
    save(dest / "results.json", report)
    print(
        "PASS:",
        count,
        "answers, 24 groups, 5 metrics (MiniLM cosine, ROUGE-L recall, character BLEU, ROUGE-1/2 recall).",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    sys.setrecursionlimit(4000)
    os.umask(0o077)
    if len(sys.argv) > 1:
        score(Path(sys.argv[1]))
    else:
        dest = ROOT / "confirmation" / str(time.time_ns())
        dest.mkdir(parents=True)
        print(dest, flush=True)
        save(
            dest / "plan.json",
            dict(
                program=digest(Path(__file__)),
                encoder=ENC,
                revision=REV,
                models=MODELS,
                sources=[str(d.relative_to(ROOT)) for d in (FULL, PAIR, UNKE, PRE, MQ)],
                start=time.time(),
                scope="re-score saved responses, not new model inference",
            ),
        )
        with (dest / "rescore.log").open("xb") as f:
            status = subprocess.call(
                [sys.executable, "-uB", __file__, str(dest)],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    HF_HUB_OFFLINE="1",
                    OMP_NUM_THREADS="10",
                    MKL_NUM_THREADS="10",
                    OPENBLAS_NUM_THREADS="1",
                    TOKENIZERS_PARALLELISM="false",
                ),
            )
        save(
            dest / "exit.json",
            dict(code=status, end=time.time(), log_sha256=digest(dest / "rescore.log")),
        )
        sys.exit(status)
