# Does routing buy quality efficiently?

This experiment compares local language-model routing strategies using paired, deterministically graded answers and cached routing evidence.

**Write-up:** *Can a Tiny LLM Know When to Call a Bigger One?* (draft, not yet published) on [Tech in General](https://nandigamharikrishna.substack.com).

## Question

Can a cheap model, simple prompt rules, or runtime checks decide when to use a stronger model and recover quality efficiently?

## Setup

The experiment used Qwen3-0.6B Q8_0 and Qwen3-4B-Instruct-2507 Q4_K_M, served locally with llama.cpp on a shared CPU machine. The original hand-authored suite has 60 tasks: 20 each in math, Python code, and constrained JSON digests. Each model produced one greedy answer per task at temperature 0; deterministic verifiers graded the answers. Math consistency checks used three additional cheap samples at temperature 0.7. See [the draft](blog/DRAFT.md) and [the full manifest](results/full/manifest.json) for settings.

The heuristic uses public prompt features. The self-router rates difficulty; invalid ratings escalate. The cascade checks public code examples, digest format, and math consistency. The oracle uses known outcomes and is a hindsight bound. Random baselines match each router's strong-call count. Costs include routing overhead; dollar figures use illustrative prices rather than actual billing.

## Results

The following values are copied from [results/full/summary.csv](results/full/summary.csv); seconds and tokens are means per task. PGR is the fraction of the quality gap recovered relative to the always-cheap and always-strong baselines.

| Strategy | Pass fraction | Strong calls % | Seconds/task | Tokens/task | PGR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always cheap | 0.21666666666666667 | 0 | 4.268223999117011 | 242.5 | 0.0 |
| Always strong | 0.7333333333333333 | 100 | 29.185934978482933 | 342.26666666666665 | 1.0 |
| Heuristic | 0.4166666666666667 | 33.33333333333333 | 13.026530631250232 | 289.06666666666666 | 0.38709677419354843 |
| Matched random for heuristic | 0.3906833333333333 | 33.33333333333333 | 12.524322694300647 | 275.41285 | 0.33680645161290323 |
| Cascade | 0.65 | 66.66666666666666 | 28.234179009684038 | 647.2666666666667 | 0.838709677419355 |
| Matched random for cascade | 0.56175 | 66.66666666666667 | 20.849034269246427 | 308.7819 | 0.6679032258064517 |
| Oracle | 0.7666666666666667 | 55.00000000000001 | 15.537301700100336 | 307.6166666666667 | 1.0645161290322582 |

## Reproduce

From a fresh clone, rebuild the summary and category CSV tables from the committed per-task observations with Python; this is CPU-only and uses the standard library:

```sh
python3 rebuild_summary.py --output-dir rebuilt
```

Compare `rebuilt/summary.csv` and `rebuilt/categories.csv` with the corresponding files under `results/full/`. The rebuild does not recreate the original model answers, routing decisions, other reports, or charts.

The original routing replay needs the separate evaluation harness, its task suite, paired greedy input runs with their raw outputs, and the committed routing cache. Those inputs and the harness are not included here. Install the dependencies with `python3 -m pip install -r requirements.txt`, then set `EVAL_HARNESS_DIR` to the harness directory and run:

```sh
export EVAL_HARNESS_DIR='<local path to evaluation harness>'
./run_all.sh --cheap-input '<local path to cheap run>' --strong-input '<local path to strong run>' --output-dir rebuilt-router --charts-dir rebuilt-charts
python3 -m unittest discover -s tests -v
```

The replay preflights the cache and refuses missing requests; it does not generate missing model calls. Recreating the original inputs or missing cache entries requires the external harness and locally served models, and may use a GPU depending on the chosen setup. The recorded run used CPU; no paid API is required for local inference. Backend identifiers must match the cache. The harness and input paths must be supplied by the user; this repository alone cannot reproduce inference or grading.

## Repository layout

- `router.py`, `phase2_common.py`, `reporting.py`: routing replay and reports.
- `rebuild_summary.py`: standalone table rebuild from observations.
- `results/`: committed per-task data, summaries, routing evidence, and cache.
- `charts/`: generated figures; `blog/`: write-up draft; `tests/`: replay tests.

## Licences

Code is under the [MIT licence](LICENSE). The model cards for [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) state Apache-2.0; check the terms of the specific quantized distributions. The task suite is original and hand-authored; no external dataset was used. Its licence is not specified here and needs confirmation from its owner. Model weights, the task suite, original paired answer runs, and external inference software are not redistributed in this repository.

## Caveats

The suite is small and hand-authored, with one greedy answer per model and task; results need not generalize. The self-routing threshold sweep has no held-out calibration set, and malformed ratings were escalated. The heuristic was fixed before aggregate analysis, but initial schema inspection exposed three cheap rows. The cascade's format checks do not cover all digest constraints, and unanimous math samples can still be wrong. The oracle uses hindsight. CPU contention affects latency, and illustrative prices are not billing data. The original suite and paired runs are unavailable here, so the end-to-end inference and grading results cannot be independently reconstructed from this repository alone.

The strict rating parser rejects responses that contain anything beyond a single integer; many invalid responses began answering the task. The random-baseline intervals describe uncertainty across tasks for the average of the random draws, not the variability between draws. Cached latency reflects the original requests, not replay time.
