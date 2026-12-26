"""Derive portable integer ROUGE-L counts for every independently rescored answer."""

import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from confirm_runs import ROOT, collect, digest, h, load, save

CONFIRM = ROOT / "confirmation/1798174606286491864"


def export(dest):
    from rouge import Rouge

    scorer = Rouge(metrics=["rouge-l"], raw_results=True, exclusive=True)
    records = load(CONFIRM / "results.json")
    print("rouge", version("rouge"), "exclusive=True, raw_results=True")
    with TemporaryDirectory() as tmp, (dest / "counts.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(["key", "index", "ref", "hyp", "overlap"])
        count = 0
        for key, rows in collect(Path(tmp)):
            meta = records.pop(key)
            gold, preds, _ = zip(*rows, strict=True)
            assert meta["target_sha256"] == h(json.dumps(gold))
            assert meta["prediction_sha256"] == h(json.dumps(preds))
            path = CONFIRM / meta["file"]
            assert meta["sha256"] == digest(path)
            recalls = []
            for i, (g, p, v) in enumerate(zip(gold, preds, load(path), strict=True)):
                if not p.strip(" .\t\n"):
                    n = scorer.get_scores(g, g)[0]["rouge-l"]["ref"]
                    m = overlap = 0
                else:
                    a = scorer.get_scores(p if " " in p else p + " ", g)[0]["rouge-l"]
                    n, m, overlap = a["ref"], a["hyp"], a["overlap"]
                assert n > 0 and 0 <= overlap <= min(n, m)
                recall = 100 * overlap / n
                assert abs(recall - v[1]) < 1e-8
                recalls.append(recall)
                w.writerow([key, i, n, m, overlap])
                count += 1
            print(key, len(rows), "recall", sum(recalls) / len(rows), flush=True)
        assert count == 22458 and not records
        for name in ("full", "matched", "unke"):
            file = name + "_events.csv"
            assert digest(Path(tmp) / file) == digest(CONFIRM / file)
    print("PASS: 22,458 item recalls from raw overlap and two denominators", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    os.umask(0o077)
    if len(sys.argv) > 1:
        export(Path(sys.argv[1]))
    else:
        dest = ROOT / "overlaps" / str(time.time_ns())
        dest.mkdir(parents=True)
        print(dest, flush=True)
        save(
            dest / "plan.json",
            dict(
                program=digest(Path(__file__)),
                confirm=digest(CONFIRM / "results.json"),
                rouge=version("rouge"),
            ),
        )
        with (dest / "run.log").open("xb") as log:
            rc = subprocess.call(
                [sys.executable, "-uB", __file__, dest],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        save(
            dest / "exit.json",
            dict(code=rc, sha256={p.name: digest(p) for p in dest.iterdir()}),
        )
        sys.exit(rc)
