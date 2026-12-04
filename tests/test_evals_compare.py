from evals import compare


def _question(
    question_key: str,
    *,
    capture_status: str = "complete",
    score: float | None = None,
    request_ms: float | None = None,
):
    return {
        "question_key": question_key,
        "capture_status": capture_status,
        "evaluators": {
            "application": {
                "metrics": {
                    "correctness": {
                        "score": score,
                    }
                }
            }
        },
        "live_operations": {
            "timings_ms": {
                "application_request": request_ms,
            },
            "model_calls": [],
        },
    }


def test_paired_means_keep_zero_and_exclude_missing_scores():
    before = {
        "questions": [
            _question("rlpm/RLPM-01", score=0.0, request_ms=100),
            _question("rlpm/RLPM-26", score=None, request_ms=200),
            _question(
                "rlpm/RLPM-27",
                capture_status="failed",
                score=None,
                request_ms=500,
            ),
        ]
    }
    after = {
        "questions": [
            _question("rlpm/RLPM-01", score=0.5, request_ms=120),
            _question("rlpm/RLPM-26", score=1.0, request_ms=250),
            _question("rlpm/RLPM-27", score=1.0, request_ms=600),
        ]
    }

    rows = compare._paired_rows(before, after)
    correctness = next(
        row
        for row in rows
        if row["component"] == "Application" and row["metric"] == "Correctness"
    )
    request = next(row for row in rows if row["metric"] == "Request latency (ms)")

    assert correctness == {
        "component": "Application",
        "metric": "Correctness",
        "before_mean": 0.0,
        "after_mean": 0.5,
        "delta": 0.5,
        "paired_n": 1,
    }
    assert request["before_mean"] == 150
    assert request["after_mean"] == 185
    assert request["delta"] == 35
    assert request["paired_n"] == 2


def test_capture_retry_replaces_only_failed_capture():
    primary = {
        "questions": [
            _question("aop/AOP-01", capture_status="complete", score=0.25),
            _question("aop/AOP-15", capture_status="failed"),
        ]
    }
    retry = {
        "questions": [
            _question("aop/AOP-01", capture_status="complete", score=0.75),
            _question("aop/AOP-15", capture_status="complete", score=1.0),
        ]
    }

    merged = compare._merge_failed_captures(primary, [retry])

    assert merged["questions"][0]["evaluators"]["application"]["metrics"][
        "correctness"
    ]["score"] == 0.25
    assert merged["questions"][1]["evaluators"]["application"]["metrics"][
        "correctness"
    ]["score"] == 1.0
    assert primary["questions"][0]["evaluators"]["application"]["metrics"][
        "correctness"
    ]["score"] == 0.25

