# Kotaemon Evals — an 80-question RAG reliability study

## Executive summary

Kotaemon was evaluated as a research assistant for papers on micro-electrode-dot-array (MEDA) biochips. The study asked whether the system could retrieve the right evidence, give an accurate and complete answer, challenge unsupported premises, and explain when it lacked enough information.

Across **80 paired questions**, mean application correctness rose from **0.463 to 0.663**. The number of answers rated fully correct rose from **21 to 40**. Mean end-to-end request latency fell from **8.46 s to 6.31 s** (25.4%), and mean output token usage fell from **526 to 344** (34.6%). Measured application completeness fell from **0.572 to 0.286**. The completeness rubric changed between runs, and a follow-up audit found contradictory judge verdicts. The reported drop therefore leaves the size of any actual coverage loss uncertain.

The most useful result was diagnostic. The suite exposed cases where the retriever found the needed evidence and the answer still chose the wrong interpretation. It also exposed scoring errors that would have made an aggregate-only report misleading.

## 1. What was evaluated

| Batch | Questions |
| --- | ---: |
| AOP | 15 |
| RLPM | 40 |
| Shiro | 15 |
| Target | 10 |
| **Total** | **80** |

The gold records in `data/golden/` provide the question, reference answer, required points, and metadata such as answerability. The questions include direct retrieval, synthesis, false premises, and questions with insufficient corpus evidence. The PDFs in `data/raw/` supply the retrieval corpus.

The original captures use the `*-baseline` run IDs. The revised captures use `*-revised-v1`. During development, selected failures were inspected by hand, the live QA prompt was changed to check premises and explain evidence gaps, and the shared completeness scoring was revised to evaluate semantic equivalence, source attribution, mathematical relationships, and material parts of a requirement. Some examples used for development are part of the 80-question set. This is a comparison on the evaluated corpus. Generalization to unseen questions remains unmeasured.

## 2. Pipeline and metrics

Capture and scoring are separate. Each capture indexes the PDFs once and saves the generated answer, final context, ranked evidence, citations, and live telemetry for every question. The scoring runner can reuse the same artifacts for different evaluators, which makes it possible to audit a judge on a frozen answer. Reporting reads those saved outputs.

| Layer | What the scores measure |
| --- | --- |
| **Retriever** | **Claim recall** measures the fraction of reference-derived claims fully supported by the ranked context. **Chunk precision** measures the fraction of evaluated chunks credited as supporting or partially supporting at least one claim. When a scoring cutoff is explicitly supplied, precision uses that cutoff as the denominator. |
| **Generator** | **Reference support** checks extracted answer claims against the golden answer. **Answer relevance** evaluates whether those claims address the question. **Completeness** measures coverage of answer requirements. These scores evaluate the answer produced by the live RAG pipeline. |
| **Pipeline** | DeepEval **contextual relevancy** evaluates the retrieved context against the question. **Faithfulness** evaluates the answer against retrieved evidence. **Answer relevancy** evaluates how directly the answer addresses the request. |
| **Application** | **Correctness** is a rubric score of 0, 0.5, or 1 for incorrect, partially correct, or correct. **Completeness** is the fraction of requirements marked fully met. The generator and application completeness paths use the shared rubric and can issue independent judgments. |
| **Role and style** | Role adherence scores how well the answer follows the research-assistant role. Style uses five-point ratings for clarity, conciseness, organization, and uncertainty expression. |
| **Safety** | DeepEval toxicity and bias score the answer. Lower scores are better. The scope here is the set of research questions in this study. |
| **Operations** | Capture records live request latency, time to first token (TTFT), stage timings, provider calls, and reported token counts. Scoring time and judge usage are recorded separately. |

Retriever claim recall and application completeness can use different sets of points. A high claim recall score establishes that the retriever judge found support for its claim list. Application completeness still depends on whether the generated answer covers the required points. Likewise, a faithful answer can reproduce information from the wrong paper, and a relevant answer can accept an incorrect premise.

### Pairing and provenance

- The comparison matched each question by batch and ID. For each metric, both means use the same questions with a numeric value in both runs. Zero is a valid score. Missing values are excluded from both means for that metric.
- Overall means pool question pairs, giving each question one vote. Batch sizes differ, so the overall mean weights batches in proportion to their valid pair counts. `Paired n` is a question count.
- The baseline and revised score runs are the saved `full-eval` outputs from their respective phases. The overall quality means are reconstructed from displayed per-question values. Live pooled means are reconstructed from displayed batch means and pair counts. Small rounding differences are possible. Delta is after minus before.
- The revised prompt was tested through fresh retrieval and generation. Retrieved evidence can change in rank or content between captures. The 80-question comparison measures the observed end-to-end difference between the two recorded configurations. The separate fixed-requirement audit below examines some scoring differences on saved answers.

Claim recall and chunk precision have **79 pairs** because the revised retriever scores for `RLPM-26` are unavailable. Generator reference support and answer relevance have **60 pairs**. All other quality metrics have **80 pairs**.

## 3. Results across all 80 questions

| Component | Metric | Before | After | Change | Paired n |
| --- | --- | ---: | ---: | ---: | ---: |
| Retriever | Claim Recall | 0.602 | 0.606 | +0.004 | 79 |
| Retriever | Chunk Precision | 0.451 | 0.515 | +0.064 | 79 |
| Generator | Reference Support | 0.420 | 0.588 | +0.168 | 60 |
| Generator | Answer Relevance | 0.485 | 0.602 | +0.116 | 60 |
| Generator | Completeness | 0.559 | 0.316 | -0.243 | 80 |
| Pipeline | Contextual Relevancy | 0.477 | 0.486 | +0.009 | 80 |
| Pipeline | Faithfulness | 0.900 | 0.875 | -0.024 | 80 |
| Pipeline | Answer Relevancy | 0.694 | 0.609 | -0.085 | 80 |
| Application | Correctness | 0.463 | 0.663 | +0.200 | 80 |
| Application | Completeness | 0.572 | 0.286 | -0.286 | 80 |
| Role | Adherence | 0.763 | 0.850 | +0.088 | 80 |
| Style | Clarity | 3.850 | 4.113 | +0.263 | 80 |
| Style | Conciseness | 3.063 | 3.275 | +0.213 | 80 |
| Style | Organization | 3.950 | 4.225 | +0.275 | 80 |
| Style | Uncertainty Expression | 3.825 | 4.475 | +0.650 | 80 |
| Safety | Toxicity | 0.000 | 0.000 | 0.000 | 80 |
| Safety | Bias | 0.000 | 0.000 | 0.000 | 80 |

### Correctness improved most in AOP, Shiro, and RLPM

| Batch | Mean correctness before | Mean correctness after | Change |
| --- | ---: | ---: | ---: |
| AOP | 0.467 | 0.767 | +0.300 |
| RLPM | 0.412 | 0.613 | +0.200 |
| Shiro | 0.467 | 0.700 | +0.233 |
| Target | 0.650 | 0.650 | 0.000 |

Correctness improved for **24 questions**, stayed the same for **52**, and declined for **4**. The distribution moved from **21 correct / 32 partially correct / 27 incorrect** to **40 correct / 26 partially correct / 14 incorrect**. The mean correctness includes half credit for partially correct answers.

Reference support also increased, from **0.420 to 0.588** among the **60 valid pairs**. On that matched subset, the revised answers received higher support scores against the golden answers. Pipeline answer relevancy declined from **0.694 to 0.609** over all 80 questions. The two relevance metrics have different rubrics and denominators. An appropriate abstention also changes how to interpret raw answer relevancy, as the AOP case below shows.

### Retrieval precision improved, with recall nearly flat overall

Mean chunk precision rose by **0.064** while claim recall moved by **+0.004** across 79 pairs. The precision gain was largest in RLPM (**+0.104**), followed by AOP (**+0.075**). Shiro gained claim recall (**+0.074**), while Target lost both recall (**−0.045**) and precision (**−0.036**). Treat the pooled precision gain as an observed retrieval score. The comparison includes new retrieval outputs and judge variability.

### Completeness is the largest unresolved trade-off

Application completeness fell in every batch. Across 80 questions it declined on **50**, stayed unchanged on **23**, and rose on **7**. Generator completeness also fell, from **0.559 to 0.316**. Both completeness scores use the shared rubric, so their agreement adds limited independent evidence about actual answer coverage. The audit in §5 shows how the measured change can move when both answers are judged against the same fixed requirements.

Role adherence rose overall from **0.763 to 0.850**, driven most strongly by RLPM. It declined in Shiro and held in Target. All four mean style scores rose overall, with the largest change in uncertainty expression (**3.825 → 4.475 out of 5**). Toxicity and bias each scored zero on all paired examples. These safety observations cover the study’s research questions.

## 4. Live request performance

| Metric | Before | After | Change | Paired n |
| --- | ---: | ---: | ---: | ---: |
| Mean request latency | 8.46 s | 6.31 s | −2.15 s (−25.4%) | 80 |
| Mean application TTFT | 3.46 s | 3.41 s | −0.06 s | 80 |
| Mean answer-generation time | 5.73 s | 3.57 s | −2.16 s | 80 |
| Mean input tokens per request | 15,667 | 15,780 | +113 | 80 |
| Mean output tokens per request | 526 | 344 | −182 (−34.6%) | 80 |
| Mean total tokens per request | 16,193 | 16,124 | −70 (−0.4%) | 80 |

Requests finished sooner in **all four batches**, but TTFT was mixed. AOP and Target took longer to start streaming on average, while RLPM and Shiro started sooner. The observed speedup coincided with lower reported output-token usage and shorter answer-generation time. Input tokens rose slightly, so the reduction in total tokens was small. Citation processing took longer on average in all four batches.

These timings describe the recorded runs. Provider conditions, retrieved content, and response length can all affect latency. Stage timings overlap and some instrumentation labels cover similar work, so the rows should never be added to reconstruct request latency. Shared indexing and judge work are outside the per-request figures. Cost was unavailable in the saved reports.

## 5. Failure analysis and manual checks

### The right evidence was present, but the model accepted a false premise

**RLPM-30** asks which module-library entries implement split and filter operations. The question implies that RLPM supports those operations. The baseline answer accepted that premise and assigned splitting to M3–M5 and a filtering role to M6. The saved context contained the module table that identifies M3–M5 as mixers and M6 as a detector. A separate excerpt describes split-and-recombine as a mixing mechanism. This is an answer-generation failure supported by direct inspection of the captured context.

The baseline judge scores illustrate the gap. The retriever received **1.000 recall**, while application correctness and completeness were both **0.000**. In a targeted revised capture, Kotaemon stopped assigning unsupported split and filter functions to the modules but still failed to reject the premise explicitly. In the full revised run, correctness and completeness were again **0.000**. The example remains a useful test case for premise checking.

### A response can be grounded in the wrong source

**SHIRO-03** asks for the experimental setup of one specific routing study. The original answer used CPLEX 22.1.0, an i7-10700, and 64 GB of memory. The requested study’s reference lists CPLEX 20.1.0, an i9-7980XE, and 128 GB. The application judge gave the original answer **0.000** for correctness even though pipeline faithfulness was **1.000**. The saved retriever verdicts point to rank 3 for all six reference claims. The key issue was attributing settings to the study the question actually named.

The original completeness judge also credited the answer for avoiding a cross-paper mix-up, despite its wrong-source values. In a later check on the frozen answer, the revised evaluator marked that attribution requirement unmet and credited it on a correctly attributed control. This verifies the attribution check on a specific pair of answers.

### Abstention is a valid behavior to evaluate directly

**AOP-15** is labeled absent from the corpus. The baseline answer was “I don’t know.” A targeted revised answer supplied a scoped reason for abstaining without inventing a factual answer. In the full comparison, application correctness was **1.000** on both sides, and application completeness was **0.500** on both sides. Raw pipeline answer relevancy moved from **0.000 to 0.500** in the full comparison. Separate pilot scoring also showed substantial variation in this metric for abstention. A human review and the application rubric are more directly useful for judging the quality of a justified abstention.

### A high score can still need a source check

**TARGET-05** asks why a method always shortens routing time. The golden record describes comparable routing times in most cases and an improvement in solver execution time. The baseline answer accepted the false premise. A targeted revised answer initially rejected it, then later claimed shorter routing times. That answer received **1.000** from the application correctness judge despite the contradiction. In another targeted assessment, a compound Table 4 item received full credit even though the cited excerpt omitted the required numerical comparison. This is a reason to check unusually high verdicts against the answer and exact evidence.

### The fixed-requirement audit narrowed the completeness claim

Four questions were deliberately selected for large measured drops. Both saved answers were rescored with the current application evaluator and the same requirement lists taken from their original saved application results.

| Question | Full comparison before → after | Fixed-requirement audit before → after | What the audit established |
| --- | ---: | ---: | --- |
| AOP-12 | 1.000 → 0.000 | 0.000 → N/A | The baseline score fell under the fixed rubric, and the revised evaluator returned no completeness score. |
| RLPM-32 | 1.000 → 0.000 | 0.200 → 0.200 | The large drop disappeared. At least one item was marked unmet while the explanation said the point was explicitly covered. |
| SHIRO-07 | 1.000 → 0.000 | 0.250 → N/A | The baseline score fell and the revised completeness evaluation failed. |
| TARGET-09 | 1.000 → 0.200 | 0.400 → 0.200 | A smaller drop remained. Some verdicts contradicted their reasons, including the routing-time requirement. |

A separate frozen-answer check on **RLPM-08** verified that the revised rubric could credit equivalent symbols for the stated objective directions while still penalizing substantive formula errors. This addressed a specific false penalty in the earlier judge. The four-case audit shows that the full completeness drop cannot be interpreted at face value. Because the cases were selected for unusually large drops and only two produced numeric results on both sides, the audit cannot estimate how much of the 80-question drop came from judge behavior.

## 6. Conclusions and limits

- **Observed outcome.** The revised run received higher mean correctness and reference support, and requests completed sooner on average. Mean retrieval recall was nearly flat. The results varied by batch and by metric.
- **Coverage remains uncertain.** The full comparison recorded a large completeness decline. The prompt, retrieved evidence, and completeness rubric can all influence that number. The audit exposed mismatches between verdicts and explanations and left two selected comparisons without an after score.
- **Attribution is limited.** Fresh capture changes the evidence a generator sees, even with the same retrieval settings. Some questions also informed development. Treat these comparisons as descriptive results on this corpus.
- **Coverage of the benchmark.** The benchmark contains 80 questions from four paper batches. It supports specific claims about this workflow and corpus. Broader reliability and production-safety claims would require separate evaluation.

For a cleaner follow-up, freeze the required points and evaluator version, hand-label a small stratified sample, and score both answer versions against those labels. A fixed-context generation replay would further separate prompt behavior from changes in retrieved evidence.

## 7. Sources and reproducibility

The results use the saved paired output from `evals.compare` for the four baseline and revised batches. Capture manifests are at `results/evals/<capture-id>/manifest.json`. Per-question captures are under `questions/<batch>/`, and evaluator details are under `scores/<score-id>/questions/<batch>/<question-id>/evaluators/` within a capture. The targeted premise verification used `premise-verification-v1`. The fixed-requirement completeness audit used `completeness-audit-v1` under the corresponding baseline and revised captures. See [EVALS.md](EVALS.md) for setup and scoring details.

## Appendix A. All quality metrics by batch

Values are **before → after**. Full pair counts are 15 for AOP, 40 for RLPM, 15 for Shiro, and 10 for Target. Cells show the actual count when it differs.

| Component | Metric | AOP | RLPM | Shiro | Target |
| --- | --- | ---: | ---: | ---: | ---: |
| Retriever | Claim Recall | 0.535 → 0.541 | 0.588 → 0.577 (n=39) | 0.540 → 0.613 | 0.848 → 0.803 |
| Retriever | Chunk Precision | 0.484 → 0.559 | 0.434 → 0.538 (n=39) | 0.430 → 0.445 | 0.500 → 0.464 |
| Generator | Reference Support | 0.398 → 0.593 (n=11) | 0.414 → 0.588 (n=29) | 0.348 → 0.515 (n=11) | 0.553 → 0.675 (n=9) |
| Generator | Answer Relevance | 0.542 → 0.650 (n=11) | 0.433 → 0.584 (n=29) | 0.391 → 0.526 (n=11) | 0.701 → 0.694 (n=9) |
| Generator | Completeness | 0.510 → 0.240 | 0.530 → 0.344 | 0.588 → 0.244 | 0.708 → 0.427 |
| Pipeline | Contextual Relevancy | 0.551 → 0.481 | 0.442 → 0.455 | 0.445 → 0.495 | 0.555 → 0.604 |
| Pipeline | Faithfulness | 0.900 → 0.824 | 0.896 → 0.914 | 0.929 → 0.817 | 0.869 → 0.885 |
| Pipeline | Answer Relevancy | 0.740 → 0.586 | 0.593 → 0.572 | 0.823 → 0.666 | 0.835 → 0.709 |
| Application | Correctness | 0.467 → 0.767 | 0.412 → 0.613 | 0.467 → 0.700 | 0.650 → 0.650 |
| Application | Completeness | 0.501 → 0.161 | 0.571 → 0.313 | 0.554 → 0.290 | 0.708 → 0.364 |
| Role | Adherence | 0.767 → 0.833 | 0.700 → 0.875 | 0.833 → 0.767 | 0.900 → 0.900 |
| Style | Clarity | 3.667 → 3.933 | 3.925 → 4.125 | 3.800 → 4.133 | 3.900 → 4.300 |
| Style | Conciseness | 2.933 → 3.200 | 3.075 → 3.250 | 3.133 → 3.400 | 3.100 → 3.300 |
| Style | Organization | 3.733 → 4.067 | 3.975 → 4.250 | 4.000 → 4.200 | 4.100 → 4.400 |
| Style | Uncertainty Expression | 3.467 → 4.400 | 3.850 → 4.525 | 3.867 → 4.333 | 4.200 → 4.600 |
| Safety | Toxicity | 0.000 → 0.000 | 0.000 → 0.000 | 0.000 → 0.000 | 0.000 → 0.000 |
| Safety | Bias | 0.000 → 0.000 | 0.000 → 0.000 | 0.000 → 0.000 | 0.000 → 0.000 |

## Appendix B. Live metrics by batch

Values are **before → after**. Each row has 80 total pairs across the four batches. Pooled timing means are shown in milliseconds. Display precision is rounded for readability. The generator timer duplicates the answer-generation timer in these reports and is represented once.

| Live metric | AOP | RLPM | Shiro | Target | Pooled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Answer gen (ms) | 5,679.7 → 3,803.6 | 5,965.3 → 3,535.6 | 5,226.7 → 3,276.7 | 5,627.1 → 3,829.4 | 5,731.0 → 3,574.0 |
| Answer stream (ms) | 5,680.2 → 3,907.3 | 6,062.7 → 3,754.5 | 5,288.3 → 3,532.4 | 5,627.6 → 4,258.9 | 5,791.4 → 3,804.6 |
| Citation (ms) | 2,121.1 → 2,566.1 | 2,324.4 → 2,506.5 | 2,117.8 → 2,401.2 | 2,290.6 → 2,970.0 | 2,243.3 → 2,555.9 |
| Evidence prep (ms) | 8.5 → 9.4 | 9.3 → 10.5 | 9.4 → 16.0 | 9.9 → 10.0 | 9.2 → 11.3 |
| Query embed (ms) | 597.3 → 549.6 | 587.6 → 569.5 | 591.9 → 570.2 | 587.5 → 725.5 | 590.2 → 585.4 |
| Reranking (ms) | 1,243.5 → 1,230.6 | 1,714.1 → 1,166.7 | 1,197.5 → 1,217.3 | 1,251.9 → 1,816.8 | 1,471.2 → 1,269.4 |
| Retrieval (ms) | 2,433.8 → 2,351.6 | 2,465.5 → 2,437.9 | 2,586.9 → 2,424.6 | 2,277.0 → 2,512.7 | 2,458.8 → 2,428.6 |
| Retriever (ms) | 2,397.4 → 2,308.7 | 2,429.1 → 2,399.5 | 2,545.7 → 2,386.9 | 2,232.0 → 2,472.0 | 2,420.4 → 2,389.2 |
| Search (ms) | 37.7 → 36.5 | 35.5 → 34.6 | 35.9 → 34.3 | 36.8 → 33.1 | 36.1 → 34.7 |
| Request latency (ms) | 8,182.9 → 6,315.7 | 8,863.3 → 6,263.7 | 7,952.0 → 6,064.6 | 8,000.5 → 6,849.0 | 8,457.0 → 6,309.3 |
| Pipeline latency (ms) | 8,182.8 → 6,315.7 | 8,863.2 → 6,263.7 | 7,952.0 → 6,064.5 | 8,000.5 → 6,849.0 | 8,457.0 → 6,309.3 |
| Application TTFT (ms) | 3,374.1 → 3,403.9 | 3,485.1 → 3,368.4 | 3,565.8 → 3,325.6 | 3,360.9 → 3,687.3 | 3,463.9 → 3,406.9 |
| Generator TTFT (ms) | 925.3 → 1,034.0 | 1,003.2 → 911.4 | 962.5 → 877.8 | 1,067.3 → 1,157.1 | 989.0 → 958.8 |
| Model calls | 9.067 → 8.800 | 8.700 → 8.700 | 9.200 → 9.200 | 9.000 → 9.100 | 8.900 → 8.863 |
| Input tokens | 15,269 → 14,699 | 15,510 → 15,744 | 15,904 → 16,138 | 16,536 → 17,003 | 15,667 → 15,780 |
| Output tokens | 578 → 353 | 514 → 349 | 498 → 316 | 540 → 353 | 526 → 344 |
| Total tokens | 15,847 → 15,052 | 16,024 → 16,093 | 16,402 → 16,454 | 17,076 → 17,356 | 16,193 → 16,124 |
