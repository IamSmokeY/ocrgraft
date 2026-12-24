# Benchmark

The question: if you select the spot of a word, do you get that word?

```bash
uv run python bench/data.py      # download the pages (about 500 MB)
uv run python bench/score.py     # placing alone: no model needed, good for checking a code change
```

To score an OCR model, read the pages with it first:

```bash
uv run python bench/read.py zai-org/GLM-OCR http://localhost:8000/v1 bench/out/glm.json --prompt "Text Recognition:"
uv run python bench/score.py bench/out/glm.json
```

To score word boxes the way Pulse does, on all 172 GNHK test pages, with the model texts kept in `gnhk/`:

```bash
uv run python bench/data.py handwriting
uv run --with scipy python bench/localized.py
```

| File | What it does |
|---|---|
| `data.py` | Downloads the pages and their labels |
| `read.py` | Reads the pages with an OCR model |
| `cloud.py` | Takes the published Google, Azure and Amazon texts |
| `run_ocrmypdf.py` | Runs OCRmyPDF on the same pages |
| `score.py` | Scores any of these results |
| `articles.py` | Compares Google's own word boxes with ours on printed articles |
| `localized.py` | Scores word boxes on all GNHK test pages with Pulse's published scorer |
| `gnhk/` | GLM-OCR's and MiniCPM-OCR's text for those 172 pages, read on a Colab T4 with the prompt "Text Recognition:" |
| `pages.json` | The pages that are used |

| Pages | Source | Licence |
|---|---|---|
| 92 handwritten | [GNHK](https://www.goodnotes.com/gnhk) | CC BY 4.0 |
| 40 receipts | [CORD](https://github.com/clovaai/cord) | CC BY 4.0 |
| 40 tables | [TabRecSet](https://doi.org/10.6084/m9.figshare.20647788) | CC BY-SA 4.0 |
| 100 articles | [PubMed-OCR](https://huggingface.co/datasets/bevaya/pubmed-ocr) | per article |

None of the handwriting, receipt and table pages were used for tuning.
