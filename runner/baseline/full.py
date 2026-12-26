"""Launch a separate 975-case evaluation. Do not reuse or overwrite the 16-case pilot."""

from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
original = (root / "run.py").read_text()
program = (
    original.replace("49_000_000_000", "69_000_000_000")
    .replace("range(4)", "range(8)")
    .replace("gpu=i % 4", "gpu=i % 8")
)
assert program.count("range(8)") == 2 and program.count("gpu=i % 8") == 1
target = root / "run_all.py"
if not target.exists():
    with target.open("x") as f:
        f.write(program)
assert target.read_text() == program
subprocess.run(
    [sys.executable, "-uB", target.name, "all975", "--stop", "975"],
    cwd=root,
    check=True,
)
with (root / "all975" / "score.log").open("x") as log:
    subprocess.run(
        [sys.executable, "-uB", "score.py", "all975"],
        cwd=root,
        check=True,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
