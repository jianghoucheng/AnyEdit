"""CPU-only AlphaEdit projection from the 100k Wikipedia moment matrices."""

from concurrent.futures import ThreadPoolExecutor
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def save(p, record):
    with p.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)


def project(dest, group):
    import torch
    from safetensors.torch import load_file, save_file
    from types import SimpleNamespace

    model, layer = group.split("-")
    cfg = load(dest / "plan.json")
    assert cfg["script"] == digest(Path(__file__))
    src = ROOT / "code/experiments/evaluate_uns.py"
    assert cfg["entry"] == digest(src)
    tree = ast.parse(src.read_bytes())
    (function,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "get_project"
    ]
    moment = ROOT / "moments" / (group + ".safetensors")
    assert digest(moment) == cfg["moments"][group]
    matrix = load_file(str(moment))["mom2"]
    assert matrix.dtype == torch.float32 and torch.isfinite(matrix).all()
    params = SimpleNamespace(**cfg["parameters"][model])
    assert int(layer) in params.layers and params.mom2_n_samples == 100000
    print(
        "start",
        group,
        time.time(),
        torch.__version__,
        matrix.shape,
        cfg["moments"][group],
        flush=True,
    )

    # Execute the checkout's get_project directly. Only replace the cache loader.
    def cached(_, tok, module, ds, n, dtype, force_recompute):
        assert module == params.rewrite_module_tmp.format(layer)
        assert (
            ds == "wikipedia"
            and n == 100000
            and dtype == "float32"
            and not force_recompute
        )
        return matrix

    scope = {"torch": torch, "get_cov": cached}
    exec(compile(ast.Module(body=[function], type_ignores=[]), src.name, "exec"), scope)
    p = scope["get_project"](None, None, int(layer), params)
    assert torch.isfinite(p).all() and p.shape == matrix.shape
    rank = round(float(p.diagonal().double().sum()))
    sample = torch.randn(len(p), 16, generator=torch.Generator().manual_seed(2024))
    projected = p @ sample
    err = float((p @ projected - projected).norm() / projected.norm())
    assert 0 < rank <= len(p) and err < 0.001
    file = dest / (group + ".safetensors")
    save_file({"projection": p.contiguous()}, str(file))
    record = dict(
        group=group,
        rank=rank,
        dimension=len(p),
        relative_projection_error=err,
        sha256=digest(file),
        end=time.time(),
    )
    save(dest / (group + ".json"), record)
    print("PASS", record, flush=True)


def launch():
    dest = ROOT / "projectors" / str(time.time_ns())
    dest.mkdir(parents=True)
    print(dest, flush=True)
    params = {}
    for model, hp in [("llama", "Llama3-8B-Instruct"), ("qwen", "Qwen2.5-7B-Instruct")]:
        p, q = [
            load(ROOT / "code/hparams" / method / (hp + ".json"))
            for method in ("AlphaEdit", "AlphaEdit_ARE")
        ]
        assert all(
            p[k] == q[k]
            for k in (
                "layers",
                "nullspace_threshold",
                "mom2_dataset",
                "mom2_n_samples",
                "mom2_dtype",
                "rewrite_module_tmp",
            )
        )
        params[model] = p
    moments = load(ROOT / "edited/1798122325831277094/full/config.json")["moments"]
    save(
        dest / "plan.json",
        dict(
            script=digest(Path(__file__)),
            entry=digest(ROOT / "code/experiments/evaluate_uns.py"),
            moments=moments,
            parameters=params,
        ),
    )

    def one(group):
        with (dest / (group + ".log")).open("xb") as f:
            code = subprocess.call(
                [sys.executable, "-uB", __file__, str(dest), group],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    OMP_NUM_THREADS="12",
                    MKL_NUM_THREADS="12",
                    OPENBLAS_NUM_THREADS="1",
                ),
            )
        print(group, code, flush=True)
        return code

    with ThreadPoolExecutor(5) as pool:
        results = dict(zip(moments, pool.map(one, moments), strict=True))
    save(dest / "exit.json", results)
    assert len(results) == 10 and not any(results.values())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    os.umask(0o077)
    if len(sys.argv) == 1:
        launch()
    else:
        project(Path(sys.argv[1]), sys.argv[2])
