"""Command line: ocrgraft scan.pdf out.pdf --text page1.md   or   --model NAME --url http://host/v1"""

import argparse
import importlib
import os
import warnings
from importlib.metadata import version
from pathlib import Path

import pikepdf

from .models import PageReport
from .pipeline import graft


def _load(spec: str):
    """Load a plugin given as module:attribute. Classes are instantiated with no arguments."""
    module, _, name = spec.partition(":")
    if not name:
        raise SystemExit(f"Plugin must look like module:name, got {spec!r}")
    plugin = getattr(importlib.import_module(module), name)
    return plugin() if isinstance(plugin, type) else plugin


def main() -> None:
    parser = argparse.ArgumentParser(prog="ocrgraft", description="Make a scan selectable and searchable.")
    parser.add_argument("source", type=Path, help="PDF or image")
    parser.add_argument("target", type=Path, help="PDF to write")
    engine = parser.add_mutually_exclusive_group(required=True)
    engine.add_argument("--text", type=Path, nargs="+", help="text you already have, one file per page")
    engine.add_argument("--model", help="model name on an OpenAI-compatible server")
    engine.add_argument("--reader", help="your own OCR plugin, as module:name")
    parser.add_argument("--url", default="http://localhost:8000/v1", help="server for --model")
    parser.add_argument("--prompt", default="", help="prompt for --model, if it needs one")
    parser.add_argument("--locator", help="your own box finder, as module:name")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--force", action="store_true", help="also process pages that already have text")
    parser.add_argument(
        "--no-fill", action="store_true", help="do not add rough text where the OCR model skipped clear writing"
    )
    parser.add_argument("--max-tokens", type=int, default=4096, help="longest reply to accept from --model")
    parser.add_argument("--timeout", type=float, default=300, help="seconds to wait for --model")
    parser.add_argument("--password", default="", help="password of a locked PDF")
    parser.add_argument("--debug", action="store_true", help="show the full Python error")
    parser.add_argument("--version", action="version", version=version("ocrgraft"))
    args = parser.parse_args()
    try:
        failed = _run(args)
    except Exception as error:
        if args.debug:
            raise
        raise SystemExit(f"ocrgraft: {_plain(error)}") from None
    if failed:
        again = (
            "pages that already had text keep it, so run --force again for those"
            if args.force
            else "run again on that file to do only the missing pages"
        )
        raise SystemExit(f"ocrgraft: {failed} pages failed. The others are saved in {args.target}; {again}.")


def _plain(error: Exception) -> str:
    match error:
        case pikepdf.PasswordError():
            return "This PDF is locked. Give its password with --password."
        case FileNotFoundError(filename=str() as name):
            return f"File not found: {name}"
        case IsADirectoryError(filename=str() as name):
            return f"This is a folder, not a file: {name}"
        case UnicodeDecodeError():
            return "A text file is not UTF-8."
    return str(error) or type(error).__name__


def _show(report: PageReport) -> None:
    name = f"page {report.index + 1}"
    if report.error:
        print(f"{name}: FAILED, {report.error}", flush=True)
    elif report.page is None:
        print(f"{name}: skipped, already has text", flush=True)
    else:
        words, lost = report.page.words, len(report.page.unplaced)
        guessed, filled = sum(w.estimated for w in words), sum(w.filled for w in words)
        print(
            f"{name}: {len(words)} words placed ({guessed} estimated, {filled} filled in), {lost} not placed",
            flush=True,
        )
        if words and filled == len(words):
            print("  The OCR model gave no usable text here, so this is only a rough reading.", flush=True)
        if lost > len(words):
            print("  Most words found no place. The built-in box finder may not know this script.", flush=True)


def _run(args: argparse.Namespace) -> int:
    if args.text:
        reader = [path.read_text(encoding="utf-8-sig") for path in args.text]
    elif args.model:
        from .readers import OpenAIReader

        reader = OpenAIReader(
            args.model, args.url, args.prompt, os.environ.get("OCRGRAFT_API_KEY"), args.max_tokens, args.timeout
        )
    else:
        reader = _load(args.reader)
    locator = _load(args.locator) if args.locator else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # failed pages are printed by _show
        reports = graft(
            args.source, args.target, reader, locator, args.dpi, args.force, not args.no_fill, args.password, _show
        )
    return sum(bool(report.error) for report in reports)
