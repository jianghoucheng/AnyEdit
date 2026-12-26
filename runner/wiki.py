"""Rebuild the population and seed-1 sample used by util.layer_stats, without executing Hub code."""

import hashlib
import json
from pathlib import Path
import random
import time
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

here = Path(__file__).resolve().parent
revision = "97a0b052c326b45fb68593a14972d9eed884cd17"
folder = here / "moments"
folder.mkdir(exist_ok=True)


def prepare():
    cached = Path(
        snapshot_download(
            "wikipedia", repo_type="dataset", revision=revision, local_files_only=True
        )
    )
    parts = [
        cached / "data/20220301.en" / f"train-{i:05}-of-00041.parquet"
        for i in range(41)
    ]
    nrows = [pq.ParquetFile(f).metadata.num_rows for f in parts]
    population = sum(nrows)
    print("population", population, flush=True)
    positions = list(range(population))
    random.Random(1).shuffle(positions)
    keep = positions[:100000]
    recorded = set(keep)
    assert len(recorded) == 100000
    del positions
    records = {}
    start = 0
    for f, n in zip(parts, nrows, strict=True):
        t = time.time()
        for b in pq.ParquetFile(f).iter_batches(
            columns=["id", "text"], batch_size=10000
        ):
            indices = [i for i in range(len(b)) if i + start in recorded]
            if indices:
                for i, r in zip(indices, b.take(indices).to_pylist(), strict=True):
                    records[start + i] = [r["id"], r["text"]]
            start += len(b)
        print(f.name, n, len(records), time.time() - t, flush=True)
    assert len(records) == 100000 and start == population
    dst = folder / "wikipedia.jsonl"
    with dst.with_suffix(".part").open("w") as out:
        for i in keep:
            print(json.dumps([i, *records[i]], ensure_ascii=False), file=out)
    dst.with_suffix(".part").replace(dst)
    with dst.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    (folder / "sample.json").write_text(
        json.dumps(
            dict(
                seed=1,
                revision=revision,
                rows=nrows,
                sha256=digest,
                indices=keep,
                blobs=[f.resolve().name for f in parts],
            )
        )
    )
    print("prepared", digest)


if __name__ == "__main__":
    prepare()
