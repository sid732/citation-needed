"""Command-line entry point."""

import argparse
from importlib.metadata import version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="citation-needed",
        description="Trace every claim in a LangGraph run back to its source.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('citation-needed')}"
    )
    parser.parse_args(argv)
    parser.print_help()
    return 0
