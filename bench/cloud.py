"""Take the published cloud results for the handwriting pages: uv run python bench/cloud.py CLONE OUT_FOLDER

CLONE is a copy of https://github.com/ScanPilot/handwriting-ocr-benchmark (outputs CC BY 4.0).
Only its text files are read.
"""

import json
import sys
from pathlib import Path

PAGES = json.loads((Path(__file__).parent / "pages.json").read_text())["handwriting"]
SERVICES = {"google": "vision-hw", "azure": "azure", "textract": "textract"}


def main() -> None:
    clone, out = map(Path, sys.argv[1:])
    out.mkdir(parents=True, exist_ok=True)
    for service, run in SERVICES.items():
        texts = {
            f"handwriting/{page}": {"text": (clone / "runs" / run / f"gnhk_{page}.txt").read_text(encoding="utf-8")}
            for page in PAGES
        }
        (out / f"{service}.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
        print(service, len(texts), "pages")


if __name__ == "__main__":
    main()
