#!/usr/bin/env python3
"""Rebuild summary and category tables from committed per-task observations."""
import argparse
import csv
import random
import statistics as st
from pathlib import Path


def interval(rows):
    values = [float(r['quality']) for r in sorted(rows, key=lambda r: r['id'])]
    rng = random.Random(731)
    samples = sorted(st.mean(rng.choices(values, k=len(values))) for _ in range(2000))
    def percentile(q):
        x = (len(samples) - 1) * q
        i = int(x)
        return samples[i] + (samples[min(i + 1, len(samples) - 1)] - samples[i]) * (x - i)
    return percentile(.025), percentile(.975)


def mean(rows, key):
    return st.mean(float(r[key]) for r in rows)


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parent / 'results/full/per-task.csv')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(newline='') as f:
        data = list(csv.DictReader(f))
    strategies = list(dict.fromkeys(r['strategy'] for r in data))
    groups = {s: [r for r in data if r['strategy'] == s] for s in strategies}
    weak = mean(groups['always-cheap'], 'quality')
    strong = mean(groups['always-strong'], 'quality')
    summary, categories = [], []
    for name, rows in groups.items():
        q = mean(rows, 'quality')
        lo, hi = interval(rows)
        summary.append(dict(strategy=name, n=len(rows), quality=q, ci_low=lo, ci_high=hi,
            strong_call_pct=100 * mean(rows, 'strong_fraction'),
            **{k: mean(rows, k) for k in ('seconds', 'tokens', 'usd_per_1k_tasks')},
            PGR=(q-weak)/(strong-weak) if strong != weak else None))
        for category in sorted({r['category'] for r in rows}):
            subset = [r for r in rows if r['category'] == category]
            lo, hi = interval(subset)
            categories.append(dict(strategy=name, category=category, n=len(subset),
                quality=mean(subset, 'quality'), ci_low=lo, ci_high=hi,
                strong_call_pct=100 * mean(subset, 'strong_fraction')))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write(args.output_dir / 'summary.csv', summary)
    write(args.output_dir / 'categories.csv', categories)


if __name__ == '__main__':
    main()
