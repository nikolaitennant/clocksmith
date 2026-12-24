"""The ``clocksmith`` command."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from ..errors import ClocksmithError
from .parser import build_parser
from .runs import DEFAULT_CONFIG

__all__ = ["DEFAULT_CONFIG", "build_parser", "main"]


class _Formatter(logging.Formatter):
    """Plain messages, with warnings and errors marked as such."""

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        if record.levelno >= logging.WARNING:
            return f"{record.levelname.lower()}: {message}"
        return message


def _setup_logging(args: argparse.Namespace) -> None:
    """Send clocksmith's progress messages to standard error."""
    logger = logging.getLogger("clocksmith")
    for handler in [h for h in logger.handlers if getattr(h, "_clocksmith", False)]:
        logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_Formatter("%(message)s"))
    if args.command == "demo" and not args.verbose:
        # The simulation explains the depth warning once instead of once per fit.
        handler.setLevel(logging.ERROR)
    handler._clocksmith = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    if getattr(args, "quiet", False):
        logger.setLevel(logging.WARNING)
    elif getattr(args, "verbose", False):
        logger.setLevel(logging.DEBUG)
    else:
        logger.setLevel(logging.INFO)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit status."""
    parser = build_parser()
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    _setup_logging(args)
    try:
        args.run(args)
    except ClocksmithError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        # Files that cannot be read or written: a user's problem, not a bug.
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
