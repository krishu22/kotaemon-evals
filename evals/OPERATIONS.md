# Evaluation operations

Live pipeline and application results include an `operations` object. Saved-answer
evaluators preserve source-run measurements under `operations.originating_run` and
record their own evaluation time and calls separately.

## Timing boundaries

- `application_request` uses a monotonic clock from execution of Kotaemon's
  top-level pipeline stream, after indexing and runner setup, until the final
  answer stream is exhausted. Failed requests retain elapsed time when the
  request had started.
- `pipeline` starts at the first retrieval-stage entry and ends when the final
  answer stream is exhausted. It can be slightly shorter than request latency.
- `application_ttft` starts at that same boundary and ends at the first
  non-empty `chat`-channel answer chunk. `generator_ttft` starts at the answer
  model stream and ends at the first such chunk. Internal reasoning and
  citation-model output are not answer tokens.
- `retrieval`, `query_embedding`, `search`, `reranking`, `evidence_preparation`,
  `answer_generation`, `answer_stream`, and `citation_processing` are component
  timings. Nested or parallel stages can overlap; do not sum them to derive
  request latency.
- `evaluation`, `result_serialization`, `trace_upload_wait`, and
  `langsmith_usage_fetch` are separate overhead fields, not part of request
  latency. Setup indexing is stored once in batch summaries under
  `operations.setup_accounted_once`.

## Model usage and cost

Calls are recorded at locally observed OpenAI SDK leaf endpoints, tagged with a
component, purpose, transport, model, provider-reported usage, retry coverage,
and failure/timeout state. Parent/child LangSmith spans are not added as
additional calls. Streaming usage is recorded when the provider returns usage
chunks. LangSmith leaf usage, when enabled, is kept separately as
`langsmith_trace_usage_non_additive`.

The `application` and `pipeline` component totals are rollups of the leaf
retriever, generator, and application calls. They are non-additive with those
leaf totals.

No token or cost estimates are substituted for missing provider data. Missing
usage and pricing remain `null` and are reflected in coverage fields. Reranking
provider cost is reported separately when exposed; otherwise it is unavailable.
Calculated costs require explicit per-million-token rates:

```sh
export KOTAEMON_EVAL_PRICING_CURRENCY=USD
export KOTAEMON_EVAL_PRICING_JSON='{"gpt-4o-mini":{"input_per_1m":0,"output_per_1m":0},"text-embedding-3-large":{"input_per_1m":0}}'
```

Replace the example rates with the rates applicable to the deployment. The JSON
records the configured rates and source; no default price is assumed.

## Batch and timing checks

```sh
uv run python -m evals.pipeline.run_eval \
  --dataset data/golden/rlpm.json \
  --question-id RLPM-39 \
  --output-dir results/output/operations/live_rlpm39

uv run python -m evals.pipeline.run_eval \
  --dataset data/golden/rlpm.json \
  --question-ids RLPM-01 RLPM-02 \
  --output-dir results/output/operations/rlpm_small_batch

uv run python -m pytest -q tests/test_evals_operations.py
```

The focused test inserts a delay after request completion and verifies that it
increases evaluation duration without changing application request latency.

## Separate capture and scoring

`evals.capture` initializes Kotaemon and indexes PDFs once per invocation. It
makes one live request per selected question and does not call evaluators or
judges. Each artifact snapshots the golden record, answer, citations, exact
final context, ranked evidence, settings, and live operations. The retriever
limit `--k` is applied later by scoring, not during capture.

```sh
# One question, or several (qualify duplicate IDs with batch:)
uv run python -m evals.capture --question-id RLPM-39
uv run python -m evals.capture --question-ids aop:AOP-01 rlpm:RLPM-39

# A batch or all golden questions
uv run python -m evals.capture --batch rlpm
uv run python -m evals.capture --all
```

`evals.score` reads only the selected capture run and scores all captured
questions by default. It does not initialize Kotaemon, index PDFs, or regenerate
answers. Each invocation gets its own score directory; `--evaluators` lets you
rerun selected evaluators independently.

```sh
uv run python -m evals.score --capture-run <run-id>
uv run python -m evals.score --capture-run <run-id> --evaluators retriever --k 5
uv run python -m evals.score --capture-run <run-id> --batch rlpm
```

`--capture-run` accepts a run ID under `results/evals/` or a path to a capture
directory. Set `--score-id` to name a scoring pass. Add `--langsmith` to capture
to save trace IDs and URLs; `evals.score --langsmith-feedback` opts into pipeline
metric feedback uploads using those saved trace IDs.

`evals.run_unified` remains a one-command wrapper over capture and scoring:

```sh
uv run python -m evals.run_unified --question-id RLPM-39
uv run python -m evals.run_unified --all --langsmith
```

Output layout:

```text
results/evals/<run-id>/
├── manifest.json
├── questions/
│   └── rlpm/
│       └── RLPM-39_result.json
└── scores/
    └── <score-id>/
        ├── summary.json
        └── questions/
            └── rlpm/
                └── RLPM-39/
                    ├── combined.json
                    └── evaluators/
                        ├── retriever.json
                        ├── generator.json
                        ├── pipeline.json
                        ├── application.json
                        ├── role.json
                        ├── style.json
                        └── safety.json
```

The captured `<question-id>_result.json` remains compatible with standalone
generator/application evaluators and can be selected with
`--results-dir results/evals/<run-id>/questions/<batch>`. Capture operations,
including indexing once per run, remain separate from per-score judge
operations.

Example scoring summary:

```text
Questions: 1 success, 1 partial, 0 failure, 0 skipped
  rlpm/RLPM-39: success
  aop/AOP-01: partial (evaluator:generator.completeness)
Metric means (valid scores):
  retriever.claim_recall_at_k: 0.75 (2)
  generator.completeness: 0.5 (1)
  application.completeness: 0.75 (2)
Scoring operations: evaluation=... ms, model_calls=..., tokens=..., cost=N/A
Output directory: results/evals/<run-id>/scores/<score-id>
```
