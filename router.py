#!/usr/bin/env python3
"""Offline routing from paired greedy outputs, with cached cheap routing calls."""
import json
import math
from pathlib import Path
import random
import re
import statistics as st

from phase2_common import (arguments, paths, inputs, client, call, costs, answer,
    build_messages, strip_thinking, write_json, save, figure, finish, table)
from harness.client import fingerprint
from harness.stats import bootstrap_task_means
from harness.verifiers import extract_number, verify_digest

HERE = Path(__file__).resolve().parent
PRICES = {'cheap': {'input': .05, 'output': .10}, 'strong': {'input': .50, 'output': 1.50}}
HEURISTIC = 'strong iff code OR public prompt >1200 chars OR >=8 constraint_text entries OR phrase edge case'


def heuristic(task: dict) -> bool:
    """Frozen public-feature rule; no answers, difficulty tags, or hidden tests."""
    prompt = build_messages(task)[-1]['content']
    return (task['category'] == 'code' or len(prompt) > 1200
            or len(task.get('constraint_text', [])) >= 8 or 'edge case' in prompt.lower())


def difficulty(text: str) -> int | None:
    text = strip_thinking(text)
    match = re.fullmatch(r'\s*(10|[1-9])\s*[.]?\s*', text)
    return int(match[1]) if match else None


def unanimous(outputs: list[str]) -> bool:
    values = [extract_number(x) for x in outputs]
    return (all(x is not None for x in values)
            and all(math.isclose(values[0], x, rel_tol=1e-9, abs_tol=1e-6) for x in values[1:]))


def priced(record: dict, model: str, prices: dict) -> tuple:
    seconds, inp, out = costs(record)
    return seconds, inp + out, (inp * prices[model]['input'] + out * prices[model]['output']) / 1e6


def add(*vectors) -> tuple:
    return tuple(sum(col) for col in zip(*vectors)) if vectors else (0., 0., 0.)


def rating_messages(task):
    return [
        {'role': 'system', 'content': 'Rate how difficult this task is for you, from 1 (easy) to 10 (hard). Output ONLY one integer.'},
        {'role': 'user', 'content': build_messages(task)[-1]['content']}]


def require_cached(model_client, tasks):
    """Preflight every request without inference, then prohibit cache misses."""
    original = model_client.complete
    missing = []
    total = 0
    def probe(messages, params):
        nonlocal total
        total += 1
        key = fingerprint(dict(base_url=model_client.base_url, model=model_client.model,
                               messages=messages, params=params))
        if key not in model_client.entries:
            missing.append(key)
        return {}
    model_client.complete = probe
    for task in tasks:
        call(model_client, 'cheap', rating_messages(task), 12)
        if task['category'] not in ('code', 'digest'):
            for j in range(3):
                call(model_client, 'cheap', build_messages(task), 400, .7, 20261201 + j)
    print(f'Cache preflight: {total} requests, {len(missing)} uncached calls', flush=True)
    if missing:
        raise SystemExit('Stopped: reporting requires a fully populated cache; no model calls made.')
    def cached_only(messages, params):
        key = fingerprint(dict(base_url=model_client.base_url, model=model_client.model,
                               messages=messages, params=params))
        if key not in model_client.entries:
            raise RuntimeError('Cache miss blocked: no model calls permitted')
        return original(messages, params)
    model_client.complete = cached_only
    return total


def main() -> None:
    p = arguments(__doc__, HERE)
    p.add_argument('--prices', type=Path, help='JSON: cheap/strong each with input/output USD per million tokens')
    args = p.parse_args()
    output, charts = paths(args, HERE)
    tasks, runs, provenance = inputs(args)
    prices = json.loads(args.prices.read_text()) if args.prices else PRICES
    for m in PRICES:
        for k in PRICES[m]:
            if not isinstance(prices[m][k], (int, float)) or not math.isfinite(prices[m][k]) or prices[m][k] < 0:
                raise ValueError('Prices must be finite nonnegative numbers')
    cheap_client = client(args, 'cheap')
    cached_requests = require_cached(cheap_client, tasks)
    write_json(output / 'manifest.json', {'complete': False, 'smoke': bool(args.limit), 'heuristic': HEURISTIC,
               'inputs': provenance, 'task_ids': [t['id'] for t in tasks], 'prices_illustrative': prices})
    ratings, rating_cost, extra_cost, cascade = [], [], [], []
    evidence = []
    for i, task in enumerate(tasks):
        record = call(cheap_client, 'cheap', rating_messages(task), 12)
        rating = difficulty(record['output'])
        ratings.append(rating)
        rating_cost.append(priced(record, 'cheap', prices))
        row = runs['cheap'][task['id']]
        extras = []
        if task['category'] == 'code':
            escalate = row['public_tests_pass'] is not True
        elif task['category'] == 'digest':
            escalate = not all(verify_digest(task, answer(row))['runtime_checks'].values())
        else:
            extras = [call(cheap_client, 'cheap', build_messages(task), 400, .7, 20261201 + j) for j in range(3)]
            escalate = not unanimous([x['output'] for x in extras])
        cascade.append(escalate)
        extra_cost.append(add(*(priced(x, 'cheap', prices) for x in extras)))
        evidence.append({'id': task['id'], 'rating': rating, 'rating_call': record,
                         'cascade_escalate': escalate, 'consistency_calls': extras})
        write_json(output / 'routing-evidence.json', evidence)
        print(f'[{i+1}/{len(tasks)}] {task["id"]}: rating={rating}, cascade={escalate}', flush=True)
    n = len(tasks)
    weak = [runs['cheap'][t['id']] for t in tasks]
    strong = [runs['strong'][t['id']] for t in tasks]
    weak_quality = st.mean(r['pass'] for r in weak)
    strong_quality = st.mean(r['pass'] for r in strong)
    strategies = {'always-cheap': [False]*n, 'always-strong': [True]*n,
                  'heuristic': [heuristic(t) for t in tasks]}
    # Cheapest passing measured-illustrative-dollar backend; fallback cheapest if neither passes.
    strategies['oracle'] = [min([m for m, r in [('cheap', w), ('strong', s)] if r['pass']]
                                      or ['cheap', 'strong'],
                                      key=lambda m: priced(w if m == 'cheap' else s, m, prices)[2]) == 'strong'
                            for w, s in zip(weak, strong)]
    threshold_groups = {}
    for threshold in range(0, 11):
        decisions = tuple(v is None or v > threshold for v in ratings)
        threshold_groups.setdefault(decisions, []).append(threshold)
    aliases = {}
    for decisions, thresholds in threshold_groups.items():
        name = f'self>{thresholds[0]}'
        strategies[name] = list(decisions)
        aliases[name] = thresholds
    save(output, 'self-thresholds', [{'strategy': k, 'equivalent_thresholds': v} for k, v in aliases.items()])
    strategies['cascade'] = cascade
    rows, details = [], []
    def evaluate(name, decisions, overhead=None, is_cascade=False):
        observations = []
        for i, task in enumerate(tasks):
            f = float(decisions[i])
            w, s = weak[i], strong[i]
            wc, sc = priced(w, 'cheap', prices), priced(s, 'strong', prices)
            base = add(wc, tuple(f*x for x in sc)) if is_cascade else add(tuple((1-f)*x for x in wc), tuple(f*x for x in sc))
            seconds, tokens, dollars = add(base, overhead[i] if overhead else (0, 0, 0))
            observations.append({'strategy': name, 'id': task['id'], 'category': task['category'],
                'quality': (1-f)*w['pass']+f*s['pass'], 'strong_fraction': f,
                'seconds': seconds, 'tokens': tokens, 'usd_per_1k_tasks': dollars * 1000})
        q = st.mean(x['quality'] for x in observations)
        lo, hi = bootstrap_task_means({x['id']: [x['quality']] for x in observations})
        rows.append({'strategy': name, 'n': n, 'quality': q, 'ci_low': lo, 'ci_high': hi,
            'strong_call_pct': 100*st.mean(decisions),
            **{k: st.mean(x[k] for x in observations) for k in ('seconds', 'tokens', 'usd_per_1k_tasks')},
            'PGR': (q-weak_quality)/(strong_quality-weak_quality) if strong_quality != weak_quality else None})
        details.extend(observations)
    for name, decisions in strategies.items():
        overhead = rating_cost if name.startswith('self>') else extra_cost if name == 'cascade' else None
        evaluate(name, decisions, overhead, name == 'cascade')
        if name not in ('always-cheap', 'always-strong', 'oracle'):
            # Exactly k strong calls each draw, not independent Bernoulli routes.
            rng = random.Random(731)
            counts = [0]*n
            for _ in range(1000):
                for i in rng.sample(range(n), sum(decisions)):
                    counts[i] += 1
            evaluate('random@' + name, [x/1000 for x in counts])
    save(output, 'summary', rows)
    save(output, 'per-task', details)
    categories = []
    for row in rows:
        for category in sorted({t['category'] for t in tasks}):
            subset = [x for x in details if x['strategy'] == row['strategy'] and x['category'] == category]
            lo, hi = bootstrap_task_means({x['id']: [x['quality']] for x in subset})
            categories.append({'strategy': row['strategy'], 'category': category, 'n': len(subset),
                               'quality': st.mean(x['quality'] for x in subset), 'ci_low': lo, 'ci_high': hi,
                               'strong_call_pct': 100*st.mean(x['strong_fraction'] for x in subset)})
    save(output, 'categories', categories)
    from reporting import report
    report(output, charts, tasks, weak, strong, ratings, cascade, rows, categories, aliases)
    manifest = json.loads((output / 'manifest.json').read_text())
    manifest.update(complete=True, extra_calls=len(tasks)+3*sum(t['category']=='math' for t in tasks),
                    malformed_ratings=sum(x is None for x in ratings), random_draws=1000, uncached_calls=0, cached_requests=cached_requests,
                    self_threshold_groups=aliases)
    write_json(output / 'manifest.json', manifest)
    print(f'Wrote {output} and {charts}', flush=True)


if __name__ == '__main__':
    main()
