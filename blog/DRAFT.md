# Can a Tiny LLM Know When to Call a Bigger One?
### I tested rules, self-ratings, and a FrugalGPT-style cascade across 60 verified tasks. Routing helped, but confidence and cheap checks were weaker signals than I expected.

Every request to an AI application picks a model, whether the application admits it or not.

The simplest policy is to send everything to one model. A router makes the choice explicit. It can send an easy request to a small, cheap model and reserve a larger model for the cases that need it.

That gives us an attractive promise: try cheap first, detect failure, then escalate. We should get most of the larger model's quality at a fraction of its cost.

I wanted to see how well that promise held up in a small experiment I could audit end to end. I ran two local models, built deterministic graders, and compared several routing strategies without using an LLM as judge.

The result was mixed. Routing did improve the quality-cost trade-off. But the small model was bad at rating its own difficulty, and a cascade that looked economical in model calls saved surprisingly little wall-clock time on my CPU box.

## The setup

I used `llama.cpp` to serve two models locally on CPU:

- Qwen3-0.6B Q8_0 as the cheap model.
- Qwen3-4B-Instruct-2507 Q4_K_M as the strong model.

I evaluated them on 60 original tasks: 20 math problems, 20 Python coding tasks, and 20 constrained “daily digest” tasks.

The math tasks required a single numeric answer. The code tasks included two public examples, but grading used at least five hidden cases, including edge cases. The digest tasks asked for JSON output under deterministic constraints such as exact keys, bullet counts, word limits, required mentions, and exclusions.

All answers used greedy decoding at temperature 0. The generation caps were 400 tokens for math, 600 for code, and 500 for digest. The two model runs used the same task suite and one response per task.

The graders were deliberately plain. Math used numeric extraction and tolerance checks. Code ran in a subprocess against hidden tests. Digest output went through strict JSON and constraint checks. A task passed only when it satisfied the full contract. There was no LLM judge.

This matters because routing is only as measurable as the outcome. If the grader is another model with fuzzy preferences, it becomes difficult to tell whether a router found genuinely easier work or merely found work the judge liked.

## The routers

I started with three baselines.

**Always-cheap** sent every task to the 0.6B model. **Always-strong** sent every task to the 4B model. **Oracle** used hindsight to choose the cheaper passing answer, or the cheaper model when neither passed. Oracle cannot be deployed; it is an upper bound that shows what perfect routing could recover from these two fixed answer sets.

I then tested three practical ideas.

The **heuristic router** used prompt features fixed before the aggregate analysis. It chose strong for code, prompts longer than 1,200 characters, tasks with at least eight listed constraints, or prompts containing “edge case.” It did not see model answers, references, hidden tests, or observed outcomes.

For every practical router, I also computed a **random baseline** with the same strong-call percentage. Each baseline averaged 1,000 seeded draws that chose exactly the same number of strong calls. This is a useful check: a router should beat random allocation, not merely improve because it spends more strong-model calls.

The **self-router** asked the cheap model to rate task difficulty from 1 to 10, then swept the escalation threshold. The rating call was included in its time, token, and illustrative-dollar cost. Malformed ratings escalated conservatively.

Finally, I built a **FrugalGPT-style cascade**. It always generated the cheap answer first and then used checks available at runtime:

- For code, it escalated when the cheap answer failed the public examples.
- For digest, it escalated on invalid JSON or the wrong bullet count.
- For math, it generated three additional cheap samples at temperature 0.7 and escalated unless their extracted answers agreed.

Those checks never saw hidden tests or the expected answer. The final response was either the original greedy cheap answer or the recorded greedy strong answer. The extra math samples were routing evidence only.

## Measuring recovered quality

I report pass rate with a 95% task-bootstrap confidence interval. Each strategy has n=60; category results have n=20. The bootstrap used 2,000 draws.

I also use Performance Gap Recovered, or PGR:

`PGR = (router quality - cheap quality) / (strong quality - cheap quality)`

Always-cheap passed 13 of 60 tasks (21.7%). Always-strong passed 44 of 60 (73.3%). The heuristic passed 25 of 60 (41.7%). Its PGR was therefore `(41.7 - 21.7) / (73.3 - 21.7) = 0.39`.

In plain English, that router recovered about 38.7% of the quality gap between the two fixed baselines. PGR can exceed 1: the oracle reached 1.06 because it sometimes kept a cheap answer when the strong answer failed.

## What happened

The headline table is the most compact view of the experiment.

![Router quality and cost table](../charts/full/headline.png)

Always-cheap passed 21.7% of tasks (95% CI 11.7%–31.7%, n=60). Always-strong passed 73.3% (61.7%–85.0%, n=60). That is a large enough gap to make routing meaningful.

The heuristic sent 33.3% of tasks to strong and passed 41.7% (30.0%–53.3%, n=60). Random routing at the same 33.3% strong-call rate passed 39.1% (30.7%–47.5%, n=60). The heuristic's edge was small, and its confidence interval overlapped the matched random baseline heavily.

Its category behaviour explains why. The rules sent all code tasks to strong and no math or digest tasks to strong. That produced 75.0% code quality (55.0%–90.0%, n=20), but only 25.0% in both digest (9.9%–45.0%, n=20) and math (10.0%–45.0%, n=20).

![Strong-model calls by task category](../charts/full/strong-calls-by-category.png)

The cascade was stronger. It sent 66.7% of tasks to the strong model and passed 65.0% (53.3%–76.7%, n=60), for a PGR of 0.84. The matched random router passed 56.2% (47.2%–64.7%, n=60).

But the cost chart changes the story.

![Observed wall time versus quality](../charts/full/seconds.png)

Always-strong averaged 29.2 seconds per task. The cascade averaged 28.2 seconds. It reduced strong calls by 33.3 percentage points, yet saved little observed wall time because it always paid for the greedy cheap answer and, for math, three extra consistency samples. It also consumed 647 tokens per task versus 342 for always-strong.

The dashed line in the chart is the naive alternative: mix the two fixed baselines in proportion. On the seconds axis, the cascade and the self>3–4 router both land below that line (both at 65%, versus roughly 71% and 73% for the line at their respective seconds). Measured in wall-clock time on this box, they bought less quality per second than simply flipping a weighted coin between the two models. Their advantage over random routing only shows up when you count strong calls rather than total compute.

The dollar view was kinder to the cascade, but it is hypothetical. Under the made-up price table in the experiment, the cascade cost $0.29 per 1,000 tasks versus $0.36 for always-strong. Those figures are an accounting illustration, not a bill or a claim about any provider.

The oracle shows that the underlying pair still contained routing headroom. It passed 76.7% (65.0%–86.7%, n=60) with 55.0% strong calls. Its advantage over always-strong came from choosing cheap on cases where cheap passed and strong failed. Again, this is hindsight, not a practical method.

## What did not work

The self-rating experiment mostly collapsed.

![Cheap-model difficulty ratings](../charts/full/self-ratings.png)

The cheap model returned a rating of 5 for most parseable tasks, while 19 of 60 ratings were invalid. All 20 code ratings were 5, regardless of whether the strong model was needed. Among digest tasks, ratings were limited to 1, 3, and 5. In math, 19 of 20 ratings were invalid (the model typically wrote a number, often 5, and then started solving the problem, so the strict one-integer parser rejected it), and invalid ratings escalated to strong. So most of the self-router's apparent math quality came from that conservative fallback, not from the model knowing its limits. In the raw outputs I spot-checked, a lenient parser that took the leading number would have read a 5, which keeps math on the cheap model at the higher thresholds.

As a result, many nominal thresholds produced exactly the same routes. Thresholds 1 and 2 were equivalent; 3 and 4 were equivalent; and 5 through 10 were equivalent. At `self>5`, the router escalated 31.7% of tasks and passed 41.7% (30.0%–53.3%, n=60). That was only modestly above matched random at 38.2% (29.8%–46.6%, n=60), while paying for a rating call on every task.

The cascade checks also had blind spots.

![Cascade escalation analysis](../charts/full/escalation-analysis.png)

For code, public tests worked well as a gate: the cascade escalated 17 of 20 tasks, and none of the three non-escalated cheap answers failed. But this was also an expensive gate because it routed 85.0% of code to strong.

For digest, it escalated 9 of 20. Of the 11 it kept cheap, six failed, and the strong answer could have rescued three. Valid JSON and the correct bullet count did not imply that the other lexical and semantic constraints were satisfied.

For math, it escalated 14 of 20. Four of the six non-escalated cheap answers failed, and strong could have rescued all four. The sampled answers could be unanimous and wrong. Self-consistency measures agreement, not truth.

That is the main practical lesson from this run: a cheap check is useful only when it correlates with the failure you care about. Syntax is a good detector for syntax failure. It is not a general detector for bad answers.

## Caveats

This is a small experiment: n=60, with one greedy response from each answer model. Greedy decoding makes the paired comparison reproducible, but it says nothing about variation across seeds.

Wall-clock time was measured on a shared, contended CPU box. The seconds include observed waiting and retries and should not be treated as clean hardware benchmarks or predicted parallel latency.

The dollar figures come from a made-up table: cheap input/output at $0.05/$0.10 per million tokens and strong input/output at $0.50/$1.50. They are illustrative, not real billing.

These are small local models, not frontier APIs. The tasks are my own and may favour some behaviours. I also wrote the heuristic rules and the tasks. Although I fixed the rules before aggregate outcome analysis, this is not a fully blind preregistration. The self-rating threshold sweep used the evaluation set itself, not a held-out calibration set.

The confidence intervals describe uncertainty over this task sample. For random baselines, they describe task uncertainty in the 1,000-draw average, not Monte Carlo variation across routing draws.

## What I would do in a real system

My checklist after this experiment is short:

1. Start with verified baselines. If cheap and strong perform similarly, routing has little gap to recover.
2. Compare every router with random routing at the same strong-call rate.
3. Charge the router for all of its work: ratings, probes, failed cheap attempts, tokens, and latency.
4. Prefer runtime checks that directly test the contract, such as schema validation or executable public tests.
5. Treat self-confidence as a feature to validate, not a calibrated probability.
6. Measure missed escalations by category. Aggregate quality can hide a broken gate.
7. Tune thresholds on a separate calibration set, then report the untouched test set.
8. Keep an oracle bound. It distinguishes a weak router from a model pair with little useful complementarity.

I would also optimize for the resource that matters in deployment. A cascade can reduce expensive calls while increasing tokens or barely changing serial latency. “Cheaper” is not one metric.

## Reproduce it

See the repository README for the available reproduction steps and their limitations.
