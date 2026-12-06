"""Shared I/O and plotting; inference and grading come from the external harness."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
HARNESS_DIR = os.environ.get('EVAL_HARNESS_DIR')
if not HARNESS_DIR or not (Path(HARNESS_DIR) / 'harness').is_dir():
    raise SystemExit('Set EVAL_HARNESS_DIR to the evaluation harness directory containing harness/ and tasks/.')
sys.path.insert(0, str(Path(HARNESS_DIR).resolve()))
from harness.client import DEFAULT_BACKENDS, ModelClient, fingerprint
from harness.results import write_json, write_results
from harness.tasks import CATEGORIES, build_messages, load_tasks, select_tasks
from harness.verifiers import strip_thinking
os.environ['MPLCONFIGDIR'] = str(ROOT / 'results/.matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def arguments(description: str, directory: Path) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--limit', type=int, help='Smoke mode: cap paired tasks')
    for model in DEFAULT_BACKENDS:
        p.add_argument(f'--{model}-input', type=Path, required=True)
        p.add_argument(f'--{model}-url', default=DEFAULT_BACKENDS[model]['base_url'])
        p.add_argument(f'--{model}-model', default=DEFAULT_BACKENDS[model]['model'])
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--charts-dir', type=Path)
    p.add_argument('--cache', type=Path, default=directory / 'results/cache.jsonl')
    return p


def paths(args: argparse.Namespace, directory: Path) -> tuple[Path, Path]:
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive')
    suffix = 'smoke' if args.limit else 'full'
    return (args.output_dir or directory / 'results' / suffix,
            args.charts_dir or directory / 'charts' / suffix)


def inputs(args: argparse.Namespace) -> tuple[list[dict], dict, dict]:
    """Read atomic input snapshots, never open their caches or mutate their files."""
    suite = select_tasks(load_tasks(), list(CATEGORIES), None)
    expected = {t['id'] for t in suite}
    runs, provenance = {}, {}
    for model in ('cheap', 'strong'):
        directory = getattr(args, model + '_input').resolve()
        if not (directory / 'manifest.json').exists() or not (directory / 'results.json').exists():
            if not args.limit:
                raise ValueError(f'Missing greedy input: {directory}')
            runs[model], provenance[model] = {}, {'directory': str(directory), 'missing': True}
            continue
        manifest = json.loads((directory / 'manifest.json').read_text())
        rows = json.loads((directory / 'results.json').read_text())
        config = manifest['config']
        if config['temperature'] != 0 or config['repeats'] != 1 or config['model'] != model:
            raise ValueError(f'Not single-repeat greedy {model}: {directory}')
        configured_tasks = [t for t in suite if t['id'] in config['task_ids']]
        if fingerprint(configured_tasks) != config['suite_hash']:
            raise ValueError(f'Suite mismatch: {directory}')
        ids = [r['id'] for r in rows]
        if len(ids) != len(set(ids)) or not set(ids) <= expected:
            raise ValueError('Duplicate or unknown task rows')
        for r in rows:
            if r['temperature'] != 0 or r['repeat'] != 0 or r['model'] != model or r['run_id'] != manifest['run_id']:
                raise ValueError('Mixed or invalid greedy rows')
        if not args.limit and (not manifest['complete'] or manifest.get('smoke') or set(ids) != expected
                               or set(config['task_ids']) != expected or manifest['expected_rows'] != len(suite)):
            raise ValueError(f'Full mode requires complete {len(suite)}-task greedy run: {directory}')
        runs[model] = {r['id']: r for r in rows}
        provenance[model] = {'directory': str(directory), 'manifest': manifest, 'rows_hash': fingerprint(rows), 'available_rows': len(rows)}
    paired = [t for t in suite if all(t['id'] in runs[m] for m in runs)]
    selected = paired[:args.limit] if args.limit else paired
    if not selected:
        raise ValueError('No paired greedy tasks yet; retry smoke after both runs write a task')
    return selected, runs, provenance


def answer(row: dict) -> str:
    return json.loads(Path(row['raw_output_path']).read_text())['output']


def client(args: argparse.Namespace, model: str) -> ModelClient:
    return ModelClient(getattr(args, model + '_url'), getattr(args, model + '_model'), args.cache)


def call(model_client: ModelClient, model: str, messages: list[dict], max_tokens: int,
         temperature: float = 0, seed: int = 20261110) -> dict:
    params = dict(max_tokens=max_tokens, temperature=temperature, seed=seed)
    if model == 'cheap':
        params['chat_template_kwargs'] = {'enable_thinking': False}
    return model_client.complete(messages, params)


def costs(record: dict) -> tuple[float, int, int]:
    usage = record.get('response', {}).get('usage', record)
    values = (record['latency_s'], usage.get('prompt_tokens'), usage.get('completion_tokens'))
    if any(v is None for v in values):
        raise ValueError('Missing measured latency/token usage; cannot report complete costs')
    return values


def save(directory: Path, name: str, rows: list[dict]) -> None:
    """Use harness atomic writers for both CSV and JSON tables."""
    staging = directory / name
    write_results(staging, rows, {'rows': len(rows)})
    for ext in ('json', 'csv'):
        (staging / f'results.{ext}').replace(directory / f'{name}.{ext}')
    (staging / 'manifest.json').unlink()
    staging.rmdir()


def figure(directory: Path, name: str, title: str, subtitle: str):
    directory.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    fig.suptitle(title, fontsize=20)
    ax.set_title(subtitle, fontsize=11, pad=15)
    return fig, ax


def finish(fig, directory: Path, name: str) -> None:
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(directory / f'{name}.png')
    plt.close(fig)


def table_figure(directory: Path, name: str, title: str, subtitle: str, row_count: int):
    """Give each table row fixed space, with only enough room for its headings."""
    directory.mkdir(parents=True, exist_ok=True)
    body_height = .36 * (row_count + 1)
    heading_height = .75 + .2 * subtitle.count('\n')
    height = body_height + heading_height + .15
    fig = plt.figure(figsize=(16, height), dpi=150)
    ax = fig.add_axes([.02, .08 / height, .96, body_height / height])
    fig.suptitle(title, fontsize=20, y=1 - .06 / height)
    ax.set_title(subtitle, fontsize=12, pad=12)
    return fig, ax


def finish_table(fig, directory: Path, name: str) -> None:
    fig.savefig(directory / f'{name}.png', bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def table(directory: Path, name: str, rows: list[dict], columns: list[str], title: str, subtitle: str) -> None:
    fig, ax = table_figure(directory, name, title, subtitle, len(rows))
    ax.axis('off')
    def fmt(value):
        return 'N/A' if value is None else f'{value:.4g}' if isinstance(value, float) else str(value)
    tab = ax.table(cellText=[[fmt(r.get(c)) for c in columns] for r in rows], colLabels=columns,
                   cellLoc='center', bbox=[0, 0, 1, 1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(12)
    tab.auto_set_column_width(list(range(len(columns))))
    finish_table(fig, directory, name)
