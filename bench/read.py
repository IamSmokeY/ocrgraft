"""Read the benchmark pages with an OCR model and keep its text.

Usage: uv run python bench/read.py MODEL URL OUT.json [--prompt "Text Recognition:"]

Running it again only reads the pages that are missing from OUT.json.
"""

import argparse
import json
import os
from pathlib import Path

from data import DATA, picture

from ocrgraft.readers import OpenAIReader


def main() -> None:
    parser = argparse.ArgumentParser(description="Read the benchmark pages with an OCR model.")
    parser.add_argument("model")
    parser.add_argument("url")
    parser.add_argument("out", type=Path)
    parser.add_argument("--prompt", default="")
    args = parser.parse_args()
    reader = OpenAIReader(args.model, args.url, args.prompt, os.environ.get("OCRGRAFT_API_KEY"))
    results = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    for path in sorted(DATA.glob("*/*.jpg")):
        page = f"{path.parent.name}/{path.stem}"
        if page in results:
            continue
        try:
            results[page] = {"text": reader(picture(path))}
        except RuntimeError as error:
            print(f"{page}: {error}")
            continue
        args.out.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
        print(page, flush=True)


if __name__ == "__main__":
    main()
