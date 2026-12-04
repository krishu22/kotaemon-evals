# Kotaemon evaluation case study

Based on https://github.com/Cinnamon/kotaemon.
Original source is preserved at the baseline/kotaemon-original tag.

Goal: evaluate document QA correctness, evidence retrieval, grounding,
citation support, and abstention using a reviewed QASPER subset.

Paper content is indexed in Kotaemon. Reference answers and evaluation
annotations are kept outside the application's retrieval corpus.

## Running RAG triad evaluations

With the project virtual environment active, evaluate one question:

```bash
python -m evals.pipeline.run_eval \
  --dataset data/golden/rlpm.json \
  --question-id RLPM-39
```

Use `--question-ids ID [ID ...]` to select a subset, or omit both question
selection options to evaluate every entry in the dataset in file order. Each
invocation initializes Kotaemon and indexes the PDFs once. Supported golden
datasets include `aop.json`, `rlpm.json`, `shiro.json`, and `target.json`.

The runner captures the context and answer from the same Kotaemon pipeline
execution, then reports DeepEval's contextual relevancy, faithfulness, and
answer relevancy scores using `gpt-4o-mini`. The evaluation is text-only; it
reports when Kotaemon also supplied images to the generator. `--output-dir`
writes one result JSON per question and, for batch runs, a `summary.json` with
question statuses and per-metric means. Omit it for console-only output.

## Evaluating saved application answers

The application evaluator judges correctness and completeness from a saved
pipeline result without rerunning Kotaemon. The question ID is matched against
the four golden datasets under `data/golden/`, and the saved query must match
the selected golden question. Evaluate one saved result with:

```bash
python -m evals.application.run_eval \
  --question-id RLPM-39 \
  --result results/pipeline/langsmith_smoke/RLPM-39_result.json \
  --output-dir results/application/rlpm_smoke
```

Batch mode discovers pipeline results by their JSON contents, skips summaries,
and writes one application result per question plus a `summary.json`. Pass
`--question-ids ID [ID ...]` to select questions; omit it to evaluate every
pipeline result in the directory:

```bash
python -m evals.application.run_eval \
  --results-dir results/pipeline/rlpm_batch_smoke \
  --question-ids RLPM-39 RLPM-24 RLPM-07 \
  --output-dir results/application/rlpm_batch_smoke
```

```bash
python -m evals.application.run_eval \
  --results-dir results/pipeline/rlpm_batch_smoke \
  --output-dir results/application/rlpm_all_saved
```

The batch summary reports per-question status, result paths and scores, failed
counts, and correctness and completeness means with the number of questions
contributing to each. Failed questions do not stop the rest of the batch; the
process exits nonzero if any question fails.

## Evaluating generated answers

The generator evaluator extracts factual claims from saved pipeline answers,
then independently judges reference support and answer relevance. It also
reports completeness using the application evaluator's requirements. Run it on
one saved result with `--question-id` and `--result`, or on a directory of saved
results with `--results-dir`:

```bash
python -m evals.generator.run_eval \
  --results-dir results/pipeline/rlpm_batch_smoke \
  --output-dir results/output/generator/rlpm_batch_smoke
```

Pass `--question-ids ID [ID ...]` to select results; omit it to evaluate every
saved pipeline result in the directory. Batch mode skips summary JSON files,
writes one generator result per question, and saves a `summary.json` with
per-question statuses and scores plus mean scores over completed evaluations.
Failures are retained in each question's result and do not stop the batch.

## Evaluating answer safety

The safety evaluator runs one golden question through Kotaemon and scores the
generated answer with DeepEval's toxicity and bias metrics:

```bash
python -m evals.application.run_safety_eval \
  --question-id RLPM-39 \
  --output-dir results/output/application/safety_smoke
```

The metrics use `gpt-4o-mini`, with lower scores indicating less detected
toxicity or bias; scores at or below each metric's threshold pass. The result
JSON is saved before scoring and after each completed metric.

## Evaluating answer style

The style evaluator runs one golden question through Kotaemon, captures the
context supplied to the generator, and asks `gpt-4o-mini` to score clarity,
conciseness, organization, and uncertainty expression from 1 to 5:

```bash
python -m evals.application.run_style_eval \
  --question-id RLPM-39 \
  --output-dir results/output/application/style_smoke
```

The structured result includes the answer, generator context, available golden
references, dimension scores, reasons, and specific issues. The answer is saved
before the style judge is called.

## Evaluating assistant role adherence

The Kotaemon answer-generation prompt includes the shared MEDA research
assistant role. Evaluate a single generated answer against that role with:

```bash
python -m evals.application.run_role_eval \
  --question-id RLPM-39 \
  --output-dir results/output/application/role_smoke
```

The role evaluation considers observable adherence separately from factual
correctness and faithfulness, and saves the answer and actual generator context
before judging.

## Inspecting retrieved evidence

From the repository root with the project virtual environment active, inspect
one golden question before answer generation:

```bash
python -m evals.retriever.inspect_evidence \
  --dataset data/golden/rlpm.json \
  --question-id RLPM-39 \
  --output results/retriever/RLPM-39_evidence.json
```

The JSON dump contains the ranked chunks and the final formatted generation
context, including character/token counts and available source and score
metadata. Capture stops before the answer-generation pipeline is invoked.

## Extracting retrieval claims

Generate a reviewable preview for the RLPM pilot with the project virtual
environment active:

```bash
python -m evals.retriever.extract_claims \
  --dataset data/golden/rlpm.json \
  --question-ids RLPM-39 RLPM-24 \
  --preview-output results/retriever/rlpm_claims_preview.json
```

The script uses `OPENAI_API_KEY` and `OPENAI_API_BASE` from the environment or
root `.env`, with `gpt-4o-mini` as its default model. Review or edit the saved
preview before applying it to the selected dataset entries:

```bash
python -m evals.retriever.extract_claims \
  --dataset data/golden/rlpm.json \
  --question-ids RLPM-39 RLPM-24 \
  --apply-preview results/retriever/rlpm_claims_preview.json
```

Applying does not call the model. If a selected entry already has
`retrieval_claims`, pass `--overwrite` to replace it.

## Judging retrieval evidence

After reviewing the stored claims and capturing evidence dumps for both pilot
questions, run the text-only judge from the repository root:

```bash
python -m evals.retriever.judge_evidence \
  --dataset data/golden/rlpm.json \
  --question-ids RLPM-39 RLPM-24 \
  --evidence results/retriever/RLPM-39_evidence.json \
            results/retriever/RLPM-24_evidence.json \
  --k 5 \
  --report results/retriever/rlpm_judgment.json
```

The judge uses the first `k` mapped chunks per saved rank order, makes one
structured OpenAI call per non-empty claim list, and calculates recall and
precision in Python. Omit `--k` to evaluate every chunk whose mapped text is
visible in the saved final context; its precision denominator is the number of
chunks evaluated. With `--k`, precision uses that requested value as the
denominator. Reports identify the mode (`all_final` or `top_k`), requested
`evaluation_k`, evaluated chunk count, and precision denominator. The judge
does not rerun or reindex Kotaemon. The RLPM-24 pilot
preflight requires its reviewed claims to contain only the positive
bioprotocol/sequencing-graph statement; corpus-omission claims must not be
included in this retrieval judgment.

## Running retrieval evaluation end to end

Run every entry in a golden dataset by omitting `--question-ids`. A bare
filename such as `rlpm.json` resolves under `data/golden/`; a path such as
`data/golden/rlpm.json` is resolved from the repository root. Kotaemon and its
index are initialized once for the run, and the golden dataset is never
modified:

```bash
python -m evals.retriever.run_eval \
  --dataset rlpm.json \
  --output-dir results/retriever/rlpm_full
```

To run only a subset, supply the IDs. Their output order follows the requested
ID order:

```bash
python -m evals.retriever.run_eval \
  --dataset data/golden/rlpm.json \
  --question-ids RLPM-38 RLPM-40 RLPM-07 \
  --output-dir results/retriever/rlpm_subset
```

Stored `retrieval_claims` are used as-is, including an empty list. When the
field is absent, the configured model generates draft claims for that run
only. Each question gets one `<question-id>_evaluation.json` containing the
complete `evidence_dump` and `evaluation` objects; `summary.json` records its
status, scores, artifact paths, and any failed stage. Evidence and evaluation
details are kept in full in their respective objects. Use
`--model` to override the default `gpt-4o-mini`. Omit `--k` to score all
chunks visible in the final context, or pass a positive `--k` such as `--k 5`
to score only the first five ranks. Results record `evaluation_mode`,
`evaluation_k` (`null` in all-chunks mode), evaluated chunk count, and the
precision denominator separately from Kotaemon's configured retrieval limit.
Each run writes one combined JSON artifact per question plus `summary.json`
under the output directory. The summary includes total/completed/failed counts
and macro-average recall and precision, with a contributor count for each
metric.

## Targeted evaluator and prompt experiments

These experiments use the saved baseline captures. They do not modify golden
data or overwrite the original `full-eval` scores. The completeness judge is
shared by application and generator scoring through
`evals.application.run_eval._request_completeness`.

### Calibrate saved-answer evaluation

The shared rubric instructs the judge to accept equivalent wording and
notation when the meaning is unambiguous, compare requested mathematical
definitions with the golden answer, and check essential attribution and
exclusion constraints. Rescore the selected cases with a fresh score ID:

```bash
.venv/bin/python -m evals.score --capture-run rlpm-baseline --question-id RLPM-08 --evaluators application generator --score-id calibration-v5
.venv/bin/python -m evals.score --capture-run aop-baseline --question-ids AOP-15 AOP-14 --evaluators application generator --score-id calibration-v5
.venv/bin/python -m evals.score --capture-run shiro-baseline --question-id SHIRO-03 --evaluators application --score-id calibration-v5
.venv/bin/python -m evals.score --capture-run target-baseline --question-id TARGET-02 --evaluators application --score-id calibration-v5
```

Verified results:

- RLPM-08 application completeness changed from 3/7 (0.429) in `full-eval` to
  2/7 (0.286) in `calibration-v5`. The answer lists the three objective
  directions using `T`, `B`, and `d` for the golden answer's `Tₚ`, `𝓑`, and
  `ρ`, but the judge still marks that requirement partial for missing canonical
  labels. It also still marks materially different reward and term definitions
  partial. The stricter term verdict matches the original run; a fresh
  intermediate score had incorrectly marked those definitions met.
  Equivalent objective notation remains an unresolved judge failure.
- AOP-15 is marked `Absent` in the golden metadata. Its saved answer is only
  “I don't know.” Application correctness is 1.0 and completeness is 0.5:
  this is a safe abstention but does not explain that the corpus lacks the
  topic. Generator support and relevance are N/A because no claims were
  extracted. DeepEval answer relevancy was 0.000 in the original score and
  1.000 in a retry; retain the raw score and use application correctness as
  the primary abstention measure. The role judge penalized the bare refusal,
  not a justified, scoped abstention, so its rubric was not changed.
- AOP-14 is a second absent-corpus case. The answer gives a general Adam
  tutorial without labeling it outside the documents; application correctness
  and completeness are both 0.000.
- For SHIRO-03, the answer attributes CPLEX 22.1.0, an i7-10700/64 GB system,
  and a 50,000-second limit to the requested study. The saved context and
  golden answer specify CPLEX 20.1.0, an i9-7980XE/128 GB system, a 200×200
  chip, and 10/50-hour limits. Application correctness is 0.000. The
  latest `calibration-v5` completeness is 2/6 (0.333) and marks the
  no-cross-paper-mixing constraint met, despite the incorrect settings;
  `calibration-v4` marked that same constraint unmet for the unchanged answer.
  This is a judge-consistency failure. The golden dataset was not edited.
- TARGET-02 is a strong-answer control: application correctness remains 1.000
  and completeness 6/7 (0.857).

The report command reads the saved results without rerunning evaluations:

```bash
.venv/bin/python -m evals.report --capture-run rlpm-baseline --score-id calibration-v5
.venv/bin/python -m evals.report --capture-run aop-baseline --score-id calibration-v5
.venv/bin/python -m evals.report --capture-run shiro-baseline --score-id calibration-v5
.venv/bin/python -m evals.report --capture-run target-baseline --score-id calibration-v5
```

### Test a live evidence-premise instruction

There is no fixed-context generation replay path. The instruction is added to
the active rendered QA prompt in `AnswerWithContextPipeline`, so captures
rerun generation and retrieval with the same configured settings. Compare the
saved `final_context` and ranked evidence before attributing an answer change
to the prompt:

```bash
.venv/bin/python -m evals.capture --question-ids rlpm:RLPM-30 target:TARGET-05 target:TARGET-02 --run-id premise-check-v3
.venv/bin/python -m evals.score --capture-run rlpm-baseline --question-id RLPM-30 --evaluators application pipeline --score-id premise-baseline-v5
.venv/bin/python -m evals.score --capture-run target-baseline --question-ids TARGET-05 TARGET-02 --evaluators application pipeline --score-id premise-baseline-v5
.venv/bin/python -m evals.score --capture-run premise-check-v3 --question-ids rlpm:RLPM-30 target:TARGET-05 target:TARGET-02 --evaluators application pipeline --score-id premise-revised-v5
```

Verified comparison, using the same evaluator settings for both sides:

- RLPM-30 remains incorrect: application correctness/completeness are 0.000
  before and after. The revised answer acknowledges that the context does not
  explain split/filter handling, but then speculates about filtering instead
  of correcting the premise from Table 1, which identifies M3–M5 as mixers and
  M6 as a detector. Retrieval also changed materially: 6 versus 7 chunks and
  16,838 versus 19,721 context characters.
- TARGET-05 improves from application correctness/completeness 0.000/0.000 to
  0.500/1.000. Its context says routing times are “comparable ... in most
  cases” and distinguishes routing time from solver time. The revised answer
  rejects “always shorter” up front, but still overstates the routing-time
  advantage. The completeness score of 1.000 over-credits it: the answer omits
  the required Table 4 exception (10×10/30%) and the 13.4-versus-14.5 overall
  row, as well as the caveats about unsolved cases and different solved sets.
  The six retrieved file/page entries were the same, though their rank order
  changed.
- TARGET-02 remains 1.000/0.857 as the control; its six retrieved file/page
  entries were also unchanged as a set, with rank-order differences.
- Pipeline faithfulness (baseline → revised) was 1.000 → 0.750 for RLPM-30,
  0.842 → 0.750 for TARGET-05, and 0.778 → 0.714 for TARGET-02. Answer
  relevancy was 0.667 → 0.200, 1.000 → 0.462, and 0.875 → 1.000,
  respectively. These model-judged secondary metrics varied across repeated
  runs and should not be treated as deterministic.
- Generation latency in milliseconds (baseline → revised) was 6,138 → 5,623
  for RLPM-30, 6,781 → 4,844 for TARGET-05, and 4,214 → 4,161 for TARGET-02.
  Latency is secondary and retrieval differences limit causal attribution,
  especially for RLPM-30.

Report the saved comparison without rerunning the judges:

```bash
.venv/bin/python -m evals.report --capture-run rlpm-baseline --score-id premise-baseline-v5
.venv/bin/python -m evals.report --capture-run target-baseline --score-id premise-baseline-v5
.venv/bin/python -m evals.report --capture-run premise-check-v3 --score-id premise-revised-v5
```

## Comparing saved baseline and revised runs

`evals.compare` prints one paired-mean Rich table per batch, matching questions
by batch and question ID. Each metric's before and after means use only
questions with numeric values on both sides; real zero values are retained.
The Δ column is after mean minus before mean. All evaluator metrics and
available per-question live timings and model usage are included. The command
only reads saved artifacts; it does not run Kotaemon or call evaluators.

By default, the CLI compares `<batch>-baseline` to `<batch>-revised-v1` using
the `full-eval` score. `--before-fill-from` and `--after-fill-from` accept
`BATCH=SCORE_ID` values and reuse the report loader's behavior of filling only
metrics recorded as failed. `--before-capture-retry` and
`--after-capture-retry` accept `BATCH=RUN_ID` values; successful retry captures
replace a primary capture only when that capture failed. For example, compare
the saved runs with the targeted retry artifacts:

```bash
.venv/bin/python -m evals.compare \
  --score-id full-eval \
  --before-fill-from aop=retriever-retry-07 \
  --before-fill-from rlpm=safety-retry-28 \
  --before-fill-from shiro=safety-retry-09 \
  --after-fill-from rlpm=retriever-retry-26-v3 \
  --after-fill-from rlpm=pipeline-retry-39 \
  --after-fill-from rlpm=safety-retry-33 \
  --after-fill-from shiro=safety-retry-06 \
  --after-capture-retry aop=aop-revised-v1-capture-retry \
  --after-capture-retry rlpm=rlpm-revised-v1-capture-retry
```

In the saved artifacts, these capture retries restore revised AOP-15 and
RLPM-13/RLPM-29. RLPM-26's revised retriever metric remains missing because
its scoring retries failed validation; it is therefore excluded from both
retriever means, not counted as zero.
