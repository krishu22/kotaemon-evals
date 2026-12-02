"""Score saved Kotaemon capture artifacts."""

from evals._unified_stages import score_main


def main(argv: list[str] | None = None) -> int:
    return score_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
