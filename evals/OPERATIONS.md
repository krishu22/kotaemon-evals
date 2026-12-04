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

## CLI workflow

The supported evaluation workflow separates live capture, saved-answer
scoring, reporting, and paired saved-run comparison. Capture and scoring are
intentionally separate: capture can call Kotaemon, while score and report only
read saved artifacts.

### 1. Capture a live run

`evals.capture` initializes Kotaemon, indexes the PDFs once, and makes one live
request per selected question. It does not call evaluators or judges.

Selection is required and mutually exclusive:

```sh
# One question (qualify duplicate IDs with batch:)
uv run python -m evals.capture --question-id RLPM-39
uv run python -m evals.capture --question-id rlpm:RLPM-39

# Several questions
uv run python -m evals.capture \
  --question-ids aop:AOP-01 rlpm:RLPM-39

# A batch or every golden question
uv run python -m evals.capture --batch rlpm --run-id rlpm-capture
uv run python -m evals.capture --all --run-id full-capture
```

Capture options:

```text
--question-id ID
--question-ids ID [ID ...]
--batch {aop,rlpm,shiro,target}
--all
--run-id RUN_ID
--langsmith
--user-id USER_ID
--output-root PATH
```

`--output-root` defaults to `results/evals`. The default run ID is generated
when `--run-id` is omitted. `--langsmith` saves trace IDs and URLs for later
pipeline-metric feedback.

Each capture snapshots the answer, citations, exact final context, ranked
evidence, golden record, settings, and live operations. The retriever cutoff
`--k` is applied later during scoring, not during capture.

### 2. Score a saved capture

`evals.score` reads the selected capture run and scores all captured questions
by default. It does not initialize Kotaemon, index PDFs, or regenerate answers.

```sh
uv run python -m evals.score \
  --capture-run rlpm-capture \
  --score-id full-eval

uv run python -m evals.score \
  --capture-run rlpm-capture \
  --batch rlpm \
  --evaluators retriever generator pipeline application \
  --k 5 \
  --score-id retriever-generator-pipeline-application
```

Score options:

```text
--capture-run RUN_ID_OR_PATH
--question-id ID
--question-ids ID [ID ...]
--batch {aop,rlpm,shiro,target}
--evaluators {retriever,generator,pipeline,application,role,style,safety} [NAME ...]
--k POSITIVE_INTEGER
--model MODEL
--score-id SCORE_ID
--requirements-file PATH
--langsmith-feedback
```

`--capture-run` accepts a run ID under `results/evals/` or a direct capture
directory path. Question selection is optional and mutually exclusive between
`--question-id`, `--question-ids`, and `--batch`. Omit `--evaluators` to score
all evaluators. `--k` controls retrieval scoring only; it must be positive.
`--langsmith-feedback` uploads pipeline-metric feedback for saved trace IDs.

#### Fixed completeness requirements

Use `--requirements-file` with application or generator scoring to replace
per-question requirement derivation with a frozen, explicit requirement list.
The file is a JSON object keyed by selected question ID:

```json
{
  "RLPM-39": [
    {
      "requirement_id": "1",
      "requirement": "States the key result reported in the source."
    },
    {
      "requirement_id": "2",
      "requirement": "Reports the relevant units and attribution."
    }
  ]
}
```

Every selected question must have a non-empty list. Requirement IDs must be
unique and requirement text must be non-empty and unique within that question.

```sh
uv run python -m evals.score \
  --capture-run rlpm-capture \
  --question-ids RLPM-39 RLPM-24 \
  --evaluators application generator \
  --requirements-file fixed_requirements.json \
  --score-id fixed-completeness
```

### 3. Report a saved score

`evals.report` reads a capture and a named score directory and prints the
per-question and aggregate results. It never reruns Kotaemon or evaluators.

```sh
uv run python -m evals.report \
  --capture-run rlpm-capture \
  --score-id full-eval
```

Report options:

```text
--capture-run RUN_ID_OR_PATH
--score-id SCORE_ID
--fill-from SCORE_ID
```

Repeat `--fill-from SCORE_ID` to supply multiple saved retry score runs. It
fills only metrics already recorded as failed; it does not replace successful
metrics or scores.

### 4. Compare saved baseline and revised runs

`evals.compare` reads saved captures and prints paired means for each batch.
It never reruns Kotaemon or calls evaluators.

```sh
uv run python -m evals.compare --score-id full-eval
```

Compare options:

```text
--results-root PATH
--score-id SCORE_ID
--before-suffix SUFFIX
--after-suffix SUFFIX
--batch {aop,rlpm,shiro,target} [--batch ...]
--before-fill-from BATCH=SCORE_ID
--after-fill-from BATCH=SCORE_ID
--before-capture-retry BATCH=RUN_ID
--after-capture-retry BATCH=RUN_ID
```

The defaults are:

- `--results-root results/evals`
- `--score-id full-eval`
- `--before-suffix baseline`
- `--after-suffix revised-v1`

Questions are matched by batch and question ID. For every metric, each mean uses
only questions with numeric values on both sides. Real zero values are retained.
Missing values are excluded from both means for that metric; they are not
counted as zero. The change is the after mean minus the before mean.

Fill-from options use saved score IDs to recover metrics recorded as failed.
Capture-retry options supply successful capture run IDs for primary captures
that failed; a retry replaces a failed primary capture only when the retry
question is complete. Batch values can be repeated.

For example:

```sh
uv run python -m evals.compare \
  --score-id full-eval \
  --before-fill-from rlpm=<baseline-score-id> \
  --after-fill-from rlpm=<revised-score-id> \
  --after-capture-retry rlpm=<revised-capture-retry-run-id>
```

### Unified capture and scoring

`evals.run_unified` is an optional one-command wrapper over capture and scoring.

```sh
uv run python -m evals.run_unified \
  --batch rlpm \
  --run-id rlpm-capture \
  --score-id full-eval

uv run python -m evals.run_unified \
  --all \
  --langsmith
```

Unified options include:

```text
--question-id ID
--question-ids ID [ID ...]
--batch {aop,rlpm,shiro,target}
--all
--run-id RUN_ID
--score-id SCORE_ID
--evaluators {retriever,generator,pipeline,application,role,style,safety} [NAME ...]
--k POSITIVE_INTEGER
--model MODEL
--user-id USER_ID
--langsmith
--output-root PATH
```

## Artifact layout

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
