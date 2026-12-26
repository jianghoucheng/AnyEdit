"""Summarize ROUGE-L counts and, optionally, paired ROUGE-1 and ROUGE-L recalls."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import csv
import argparse
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parent / "logs"


def summarize(root=ROOT, *, paired=False):
    meta = json.loads((root / 'confirmed/results.json').read_text())
    groups = defaultdict(dict)
    with (root / 'overlaps/counts.csv').open(encoding="utf-8-sig") as src:
        for row in csv.DictReader(src):
            k, i = row['key'], int(row['index'])
            ref, hyp, match = [int(row[v]) for v in ('ref', 'hyp', 'overlap')]
            if i in groups[k] or i < 0 or ref < 1 or not 0 <= match <= min(ref, hyp):
                raise ValueError(f'invalid counts or duplicate index in {k}/{i}')
            groups[k][i] = 100 * match / ref
    if groups.keys() != meta.keys():
        raise ValueError('inconsistent group coverage')
    for k in sorted(groups):
        desc = meta[k]
        raw = (root / 'confirmed' / desc['file']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != desc['sha256']:
            raise ValueError('item file does not match the run manifest: ' + k)
        rows = json.loads(raw)
        n = len(rows)
        if n < 2 or n != desc['n'] or set(groups[k]) != set(range(n)):
            raise ValueError('missing or unexpected items: ' + k)
        vals = [groups[k][i] for i in range(n)]
        for i, row in enumerate(rows):
            if not math.isclose(vals[i], float(row[1]), abs_tol=1e-6):
                raise ValueError(f'count and stored recall differ at {k}/{i}')
        if paired:
            # confirm_runs.py encodes each item as MiniLM, ROUGE-L, BLEU, ROUGE-1, ROUGE-2.
            if any(not isinstance(r, list) or len(r) != 5 for r in rows):
                raise ValueError('expected five scores per item in ' + k)
            r1 = [float(r[3]) for r in rows]
            if any(not 0 <= v <= 100 for v in r1):
                raise ValueError('invalid ROUGE-1 percentage in ' + k)
            for col, series in ((1, vals), (3, r1)):
                if not math.isclose(mean(series), float(desc['means'][col]), abs_tol=1e-6):
                    raise ValueError('run summary and paired data differ in ' + k)
            pairs = list(zip(r1, vals, strict=True))
            eq = sum(abs(a - b) <= 1e-8 for a, b in pairs)
            gt = sum(b - a > 1e-8 for a, b in pairs)
            yield [k, n, f'{mean(r1):.6f}', f'{mean(vals):.6f}', n - eq - gt, eq, gt]
        else:
            yield [k,n,f'{mean(vals):.6f}',f'{mean(vals):.2f}',f'{stdev(vals)/math.sqrt(n):.6f}']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT,
                        help="independent experiment directory with confirmed/ and overlaps/")
    parser.add_argument('--paired', action='store_true',
                        help='report ROUGE-1 and ROUGE-L on exactly the same examples')
    args = parser.parse_args()
    if not (args.root/'confirmed/results.json').is_file():
        parser.error("pass a separate run directory with confirmed/results.json and overlaps/counts.csv")
    dest = csv.writer(sys.stdout)
    if args.paired:
        dest.writerow(['run_group', 'n', 'rouge1_recall_pct', 'rougel_recall_pct',
                       'rougel_lt_rouge1', 'rougel_eq_rouge1', 'rougel_gt_rouge1'])
    else:
        dest.writerow(['run_group','n','mean_recall_percent','display','item_se'])
    dest.writerows(summarize(args.root, paired=args.paired))
