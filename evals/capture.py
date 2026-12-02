"""Capture live Kotaemon answers and ranked retrieval evidence."""

from evals._unified_stages import capture_main


def main(argv: list[str] | None = None) -> int:
    return capture_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
