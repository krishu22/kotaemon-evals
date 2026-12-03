# Contributing to Kotaemon Evals

This repository evaluates Kotaemon as a research assistant for MEDA biochip
papers. Contributions to evaluation metrics, judge prompts, datasets, reporting,
and documentation are welcome.

Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Issues and pull requests

For issues or improvements specific to the eval suite, open an issue or pull
request in [kotaemon-evals](https://github.com/krishu22/kotaemon-evals). Include
the command you ran, the question or batch ID, the expected behavior, and
relevant output with credentials removed.

For changes to the original Kotaemon application, see the
[upstream contribution guide](https://github.com/Cinnamon/kotaemon/blob/main/CONTRIBUTING.md).

## Local checks

Set up the development environment from the repository root:

```sh
uv sync --python 3.10
```

Run the focused eval tests:

```sh
PYTHONPATH=. uv run pytest -q \
  tests/test_evals_unified.py \
  tests/test_evals_operations.py \
  tests/test_retriever_judge_evidence.py \
  tests/test_safety_scoring.py
```

If you change a judge prompt or scorer, describe the expected effect on the
metric and report any checks you ran against a saved capture. See
[evaluation operations](evals/OPERATIONS.md) for commands.

Use descriptive commit messages, such as
`fix(retriever): validate evidence ranks`.

## License

See [LICENSE.txt](LICENSE.txt) for the Apache License 2.0.