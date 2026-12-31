# ocrgraft

**Turn OCR text into a searchable PDF, even when your model gives no word positions.**

Many AI OCR models can read handwriting and messy scans, but only return text. ocrgraft puts that text back onto the scan, word by word, as an invisible layer. You get a PDF you can search, select and copy from, and the page looks the same.

![A scan with no text finds nothing. ocrgraft puts each word in its place, and the same search finds five](https://raw.githubusercontent.com/IamSmokeY/ocrgraft/main/docs/how.gif)

<sub>Real output: read by [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR), placed by ocrgraft. Every highlight comes from searching the finished PDF; the camera and search box are animated.</sub>

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IamSmokeY/ocrgraft/blob/main/examples/ocrgraft_demo.ipynb) Try it on your own scan. Colab's free GPU is enough, when one is available.

## Install

```bash
pip install ocrgraft
```

or `uv add ocrgraft`. Python 3.10 or newer, tested on macOS and Linux. ocrgraft runs on the CPU; only the OCR model may need a GPU.

## Use it

**Already have the text?** Pass one UTF-8 text or Markdown file per page, in page order:

```bash
ocrgraft scan.pdf searchable.pdf --text page1.md page2.md
```

**Running a model in Python?** Wrap it in a function that takes a page (a Pillow image) and returns its text or Markdown:

```python
from ocrgraft import graft

def my_ocr(image):
    return my_model.read(image)  # your model here

graft("scan.pdf", "searchable.pdf", my_ocr)
```

The [Colab notebook](https://github.com/IamSmokeY/ocrgraft/blob/main/examples/ocrgraft_demo.ipynb) has a complete one for GLM-OCR.

**Model on a server?** Use any OpenAI-compatible chat endpoint that accepts images:

```bash
ocrgraft scan.pdf searchable.pdf --model zai-org/GLM-OCR --prompt "Text Recognition:" --url http://localhost:8000/v1
```

Set `OCRGRAFT_API_KEY` if the server needs a key.

**Good to know:** where the text leaves out clear writing, ocrgraft adds the box finder's own rough reading. Use `--no-fill` (or `fill=False`) if you only want your own text in the PDF.

**Need ALTO XML?** Add `--alto` to also save the placed words and their boxes as [ALTO 4.2](https://www.loc.gov/standards/alto/), the format libraries and archives use (experimental):

```bash
ocrgraft scan.pdf searchable.pdf --text page1.md page2.md --alto scan.alto.xml
```

In Python, `to_alto(graft(...), "scan.pdf")` returns the same XML as a string.

## Which OCR models?

Any model or service that returns text, Markdown, HTML tables or LaTeX.

| | |
|---|---|
| **Tested with** | GLM-OCR, PaddleOCR-VL, MiniCPM-OCR, DeepSeek-OCR 2, and text from Google Vision, Azure, Amazon Textract and Tesseract |
| **Should fit, not run by us yet** | olmOCR, Chandra, MinerU, Mistral OCR, dots.ocr, Nanonets-OCR, LightOnOCR, HunyuanOCR, Qwen-VL, Gemini, GPT, Claude |

If a model can return text or layout JSON, ask it for text. Tried one from the second row? Tell us how it went.

## How it works

![Searching the finished PDFs of Bell's notebook and Lincoln's Gettysburg Address](https://raw.githubusercontent.com/IamSmokeY/ocrgraft/main/docs/search.gif)

1. Your **OCR model** reads the page: good text, no positions.
2. A small **box finder** ([RapidOCR](https://github.com/RapidAI/RapidOCR), on the CPU) finds where the writing is. It often misreads the words, and that's fine.
3. **ocrgraft** matches the two, works out where each word sits and writes the invisible layer. A few positions are estimates, and words it can't place are reported.

Tilted, sideways and upside-down scans are detected and straightened for matching. Your original page is not changed.

## How good is it?

The test: if you select the spot where a word is, do you get that word?

**Handwriting**, 92 photographed pages (5,309 words) that we never used while building it:

| Text from | Right word at its spot |
|---|---|
| **GLM-OCR + ocrgraft** | **86.2%** |
| MiniCPM-OCR + ocrgraft | 85.9% |
| Azure + ocrgraft | 85.1% |
| Google Vision + ocrgraft | 82.4% |
| Amazon Textract + ocrgraft | 82.4% |
| OCRmyPDF (Tesseract, its own positions) | 12.1% |

The leads over MiniCPM-OCR and Azure are too small to call. We put every service's text through ocrgraft, because the [published cloud results](https://github.com/ScanPilot/handwriting-ocr-benchmark) have no word positions. So this compares the reading; the services' own word boxes were not tested.

**Receipts and photographed tables**, 40 pages each, never used for tuning:

| Pages | GLM-OCR + ocrgraft | PaddleOCR-VL + ocrgraft | MiniCPM-OCR + ocrgraft | OCRmyPDF |
|---|---|---|---|---|
| Receipts | **95.4%** | 94.2% | 94.4% | 44.0% |
| Tables | **93.1%** | 91.7% | 92.5% | 56.4% |

**Placing only**, 100 printed articles. Given Google's text without its positions, ocrgraft put 98.2%\* of words in the right place. Google's own boxes got 98.7%, so on clean print a service with built-in positions is still a little better. (One of these pages helped us fix sideways text.)

\* Measured with ocrgraft 0.1.1. Every other ocrgraft score here is from 0.1.2.

**On Pulse's handwriting benchmark.** Pulse scores word boxes on all 172 GNHK handwriting test pages: a labelled word counts when a returned word has exactly its text, capitals and punctuation included, and overlaps its outline. We ran [their published scorer](https://github.com/Pulse-Software-Corp/caspian-ocr-mini/blob/3ac352a1d54fb1a0b4ff6dbf80114ac009997015/benchmarks/metrics.py) on ocrgraft's output:

| System | Exact localized word recall |
|---|---|
| Pulse Ultra OCR | 79.1% |
| Reducto R1 (Citations) | 77.1% |
| **MiniCPM-OCR + ocrgraft** | **77.1%** |
| **GLM-OCR + ocrgraft** | **76.0%** |
| Extend Performance 2.5 | 75.7% |
| Reducto R1-mini (Citations) | 73.7% |
| LlamaParse v2 Fast | 38.0% |

How to read this:

- The other rows are some of the commercial services in [Pulse's own table](https://engineering.runpulse.com/ultra-ocr), read on 24 December 2026. We did not run them.
- Reducto R1 and MiniCPM-OCR + ocrgraft both round to 77.1%: 77.11% and 77.07%.
- Pulse counts 9,658 labelled words. Our reading of the same labels gives 9,659.
- 80 of the 172 pages were seen while building ocrgraft. On the 92 that were not, GLM-OCR scores 76.1% and MiniCPM-OCR 76.4%.
- Gap filling is on, as in normal use. About 80% of the words ocrgraft returns match a label.
- Pulse's boxes are much tighter. At IoU of at least 0.75, exact word recall is 51.2% for Ultra OCR, 25.8% for MiniCPM-OCR + ocrgraft, 23.8% for Extend Performance 2.5 and 21.0% for Reducto R1 (Citations). ocrgraft's boxes here are upright rectangles, while the labels follow the tilt of the writing.

The scoring code is in [`bench/`](https://github.com/IamSmokeY/ocrgraft/tree/main/bench).

## Speed

**It's not instant, and the OCR model is the slow part.** With GLM-OCR on a free Colab T4, one page at a time:

| Pages | Typical time per page |
|---|---|
| Receipts | 3 s |
| Handwriting | 8 s |
| Photographed tables | 9 s |
| Dense full-page tables | over 100 s |

ocrgraft's own work is small next to that. On a MacBook, finding the boxes takes about 1 to 3 s a page and runs while the model reads; matching the words then takes 0.05 to 0.3 s on ordinary pages. If you already have the text, you only wait for those two. The model reads sideways and upside-down pages twice, so they take longer.

## Limits

- **Latin-alphabet pages only for now.** Hindi, Tamil, Cyrillic, Korean and others get few or no words placed, because the built-in box finder can't read them. You can plug in your own.
- **Reading mistakes stay in.** If the model misreads a word, the PDF has the wrong word. Check anything that matters.
- **Endless repeats are cut:** if the text ends with the same thing 20 or more times in a row (and at least 200 characters of it), it is taken for a stuck model and kept once.
- **Curled pages are flattened first**, such as a book that doesn't lie flat. This takes about twice as long on those pages, and a very slight curl is left as it is.
- **Messy pages are harder:** notes at odd angles, labels inside figures and formulas are the most likely to be misplaced.
- **Pages that already have text are skipped**, except scans with just a short typed stamp. `--force` redoes them and replaces an old invisible layer.
- **Input is a PDF or an image**: JPG, PNG, TIFF (multi-page too), WebP, BMP, GIF and the other formats Pillow opens. HEIC photos, Word files and SVGs need saving as PDF, JPG or PNG first.
- **Images become PDF pages** at 200 dpi (`--dpi`) and are saved as high-quality JPEG. The pictures inside existing PDFs are not touched.
- **ALTO export is experimental.** Lines and blocks are grouped by simple rules of place and size, not by a layout model, so on a busy page a block is often a single line and is not an article. Words that found no place on the page are left out, and on dense small print such as old newspapers that can be many. Positions are in pixels of the page as ocrgraft read it (a PDF page at `--dpi`, 200 by default). Each run writes the whole file again, with only the pages it did: a page that was skipped or failed is empty in it, so after a failed page run the original scan again to get a complete file. The file is plain text, also for a locked PDF.
- For clean printed English, [OCRmyPDF](https://github.com/ocrmypdf/OCRmyPDF) needs no AI model and may be all you need.

## Plug in your own parts

No base class, no registration, just functions:

- **Reader**: page image in, text or Markdown out. If your engine already has word boxes, return a list of `Line`s and the matching is skipped. For sloping writing, set the line's `tilt` (degrees it rises to the right) and give each word the upright box around it.
- **Locator** (box finder): page image in, list of `Line`s out. Pass it as `locator=`.
- On the command line: `--reader package.module:name` and `--locator package.module:name`.

`graft` returns a report for each page with every word, its box, and anything left unplaced. If a page fails, the others are still saved, and running it again on the result does only the missing ones (with `--force`, a failed page keeps the text it had, so use `--force` again). After three failed pages in a row it stops trying.

## Credits

[RapidOCR](https://github.com/RapidAI/RapidOCR), [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) and [pikepdf](https://github.com/pikepdf/pikepdf) do a lot of the work. Test pages: [GNHK](https://www.goodnotes.com/gnhk) and [CORD](https://github.com/clovaai/cord) (CC BY 4.0), TabRecSet (CC BY-SA 4.0), PubMed-OCR. Cloud results: ScanPilot handwriting benchmark (CC BY 4.0). Historic pages: Library of Congress and NASA, public domain.

Licensed under [Apache 2.0](https://github.com/IamSmokeY/ocrgraft/blob/main/LICENSE).
