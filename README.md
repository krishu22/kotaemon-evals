# Kotaemon Evals

An evaluation suite for [Kotaemon](https://github.com/Cinnamon/kotaemon), a retrieval-augmented generation (RAG) application. The case study evaluates Kotaemon as a research assistant for papers on micro-electrode-dot-array (MEDA) biochips. It measures which evidence the system finds, how it uses that evidence, and what it takes to serve an answer.

## How it works

1. **Capture.** Run Kotaemon once per question and save the generated answer, citations, final retrieval context, ranked evidence, and request telemetry. The PDF index is built once per capture invocation.
2. **Score.** Run all evaluators or a selected subset on the saved capture. New scoring passes reuse the same answer and evidence, so you can compare judge changes without re-running Kotaemon.
3. **Compare.** Read saved baseline and revised runs to print paired means for evaluator metrics and available live timings and model usage. Each metric uses only questions with numeric values on both sides.

The unified runner, `evals.run_unified`, runs both stages in one command. Individual evaluator entry points are also available.

Run the comparison CLI from the repository root:

```bash
uv run python -m evals.compare
```

By default, it compares `<batch>-baseline` with `<batch>-revised-v1` using
`full-eval`. Saved score retries can fill failed metrics, and successful
capture retries can replace failed captures. See [evaluation operations](evals/OPERATIONS.md)
for options and examples.

## Evaluation architecture

```mermaid
flowchart TD
    PDFs["Source PDFs"] --> Index["Index documents"]
    Gold["Golden dataset"] -->|Question only| Retrieve["Retrieve and rerank evidence"]
    Index --> Retrieve
    Retrieve --> Generate["Generate answer and citations"]
    Generate --> Capture["Save answer, ranked evidence, and request telemetry"]

    Capture --> Score["Score saved capture"]
    Gold -->|References where needed| Score

    Score --> R["Retriever evaluation"]
    Score --> G["Generator evaluation"]
    Score --> P["Pipeline evaluation"]
    Score --> A["Application evaluation"]

    R --> Report["Per-question results and paired batch comparisons"]
    G --> Report
    P --> Report
    A --> Report
    Capture -->|Latency, TTFT, and token usage| Report
```

## Quick start

From the repository root, set up the environment and provide an OpenAI API key in your environment or local `.env` file. Configure an LLM, an embedding model, and a reranker for Kotaemon. See the [upstream setup guide](https://cinnamon.github.io/kotaemon/) for app configuration.

```bash
uv sync --python 3.10

# Capture one question and score it
uv run python -m evals.capture --question-id RLPM-02 --run-id rlpm-02-baseline
uv run python -m evals.score --capture-run rlpm-02-baseline --score-id full-eval

# Re-score the same capture with selected evaluators
uv run python -m evals.score --capture-run rlpm-02-baseline \
  --evaluators retriever safety --score-id retriever-safety
```

Use `--question-ids` for several questions, `--batch rlpm` for a full batch, or `--all` for all four golden batches. To enable LangSmith tracing, set `LANGSMITH_API_KEY` and pass `--langsmith` during capture.

## What is evaluated

| Layer | Metrics |
| --- | --- |
| Retriever | Claim recall and chunk precision against golden-derived claims |
| Generator | Reference support, answer relevance, and completeness |
| Pipeline | DeepEval contextual relevancy, faithfulness, and answer relevancy |
| Application | Correctness, completeness, role adherence, and style |
| Safety | DeepEval toxicity and bias |
| Operations | Request latency, time to first token, stage timings, model calls, token usage, and cost when pricing and usage are available |

The scorer prints per-question tables by evaluator and aggregate metrics with valid-score counts. Live request telemetry and scoring overhead are recorded separately.

## Data and outputs

- `data/raw/` holds the source PDFs used by the capture runner.
- `data/golden/` contains the reference datasets for `aop`, `rlpm`, `shiro`, and `target`.
- `results/evals/<run-id>/` contains the capture manifest and saved question artifacts.
- `results/evals/<run-id>/scores/<score-id>/` contains per-evaluator results, combined question results, and a scoring summary.

See [evaluation operations](evals/OPERATIONS.md) and [the 80-question case study](REPORT.md)
for the documented workflows and published study results.

## Upstream and license

This repository is based on [Cinnamon/kotaemon](https://github.com/Cinnamon/kotaemon). This fork adds the evaluation workflows and MEDA research-assistant case study described above. See [LICENSE.txt](LICENSE.txt) for the Apache License 2.0 and the [upstream project](https://github.com/Cinnamon/kotaemon) for the original application and its contributors.
