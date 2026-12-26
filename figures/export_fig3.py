"""Export Figure 3 centers and item-level standard errors by token length."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def curves(path):
    with np.load(path, allow_pickle=False) as source:
        ids = source["ids"]
        win = source["win"].astype(np.float64)
        delta = source["delta"].astype(np.float64)
    if ids.ndim != 1 or len(set(ids)) != len(ids) or len(ids) < 2:
        raise ValueError("expected distinct item IDs and at least two items")
    if win.ndim != 2 or win.shape[0] != len(ids) or not win.shape[1] or not np.isin(win, [0, 1]).all():
        raise ValueError("win must contain one binary decision per item and length")
    if delta.ndim != 3 or not delta.shape[1] or delta.shape[::2] != win.shape or not np.isfinite(delta).all():
        raise ValueError("delta must have finite item x draw x length measurements")
    effect = np.abs(delta).mean(axis=1)
    n = len(ids)
    for token, (w, e) in enumerate(zip(win.T, effect.T, strict=True), 1):
        yield (token, n, delta.shape[1], int(w.sum()), 100*w.mean(),
               100*w.std(ddof=1)/np.sqrt(n), e.mean(), e.std(ddof=1)/np.sqrt(n))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1]/"logs"/"fig3_anyedit_real_200.npz")
    rows = list(curves(parser.parse_args().input))
    writer = csv.writer(sys.stdout)
    writer.writerow(("tokens", "n_items", "draws_per_item", "wins", "efficacy_pct",
                     "efficacy_se_pp", "mean_abs_shift", "shift_se"))
    writer.writerows(rows)
