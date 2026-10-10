# Exam PDF text extractor

Convert **one explicitly selected exam PDF** into LLM-readable Markdown, with
LaTeX for recognized formulas and Markdown tables. Uses Docling's local PDF
pipeline; it does not answer or grade questions and makes no hosted inference
calls. Initial runs may download model weights and can take several minutes.

## Install and run

From this folder, with uv installed and Python 3.10 or newer:

```bash
uv venv --python python3
uv pip install --python .venv/bin/python -r requirements.txt
uv run python extract_exam.py exams/Analysis3_25.pdf
```

No environment activation is required. Dependencies are installed in the
Git-ignored `.venv/` folder. If an old environment is still activated, run
`deactivate` before creating the new one. Install dependencies once with the
`uv pip install` command above; `uv run` does not automatically install
`requirements.txt`.

The result is `output/Analysis3_25.md`. Both `exams/` and `output/` are ignored by Git.
The program only opens the PDF you explicitly pass; it never discovers or
processes other exams. Existing output files are never overwritten.

```bash
# Choose another output filename:
uv run python extract_exam.py exams/Analysis3_25.pdf --output output/revised.md

# For a digitally generated PDF with a usable text layer:
uv run python extract_exam.py exams/Analysis3_25.pdf --no-ocr
```

OCR and formula recognition are enabled by default. `--no-formulas` skips the
specialized LaTeX recognition step; use it only when mathematical notation is
not needed. Processing is local, but requires enough memory for the models;
CPU processing may be slow. No API key is needed.

## Alternative: PaddleOCR-VL 1.6

`extract_paddle.py` runs PaddleOCR-VL 1.6 locally and produces the same kind of
LLM-readable transcription. It uses a separate environment so its dependencies
do not conflict with Docling. From this folder:

```bash
uv venv --python 3.13 .venv-paddle
uv pip install --python .venv-paddle/bin/python -r requirements-paddle.txt
uv run --python .venv-paddle/bin/python extract_paddle.py exams/Analysis3_25.pdf
```

Output: `output/Analysis3_25.paddle.md`. Use `--output output/another.paddle.md`
for a different destination; existing files are never overwritten. Both virtual
environments, input exams, and output files are ignored by Git.

### How the Paddle alternative works

1. Validate the explicitly selected PDF and destination, then count source pages
   with `pypdf`. Encrypted PDFs are rejected.
2. Initialize `PaddleOCRVL` with `pipeline_version="v1.6"`, the
   `PaddleOCR-VL-1.6-0.9B` recognition model, and the local `native` backend.
3. Paddle renders PDF pages into images, detects regions with `PP-DocLayoutV3`,
   and recognizes their text, formulas, and tables using the vision-language
   model. Unlike simply reading embedded PDF text, this recognizes page pixels.
4. Export each page to Markdown, retaining recognized LaTeX and tables (which
   may use HTML). Keep numbering and footnotes by setting
   `markdown_ignore_labels=[]`. Chart interpretation, seal recognition, image
   block OCR, orientation correction, and document unwarping are disabled.
5. Replace exported picture references with figure placeholders. Require one
   result per source page, sort by page index, mark empty pages, and reject a
   missing/duplicate page or an entirely empty transcription before writing.

The default `--device cpu` works with the native Apple Silicon installation.
It does **not** use the Mac GPU. `--device gpu:0` requires a separately configured
CUDA/Paddle GPU environment; the supplied requirements install the CPU runtime.
The pinned setup uses PaddleOCR 3.6.0, PaddleX 3.6.1, PaddlePaddle 3.2.1, and
pypdf 6.20.0. Package version 3.6.0 and model version 1.6 are different things.

The first run downloads weights; subsequent runs reuse them. PaddleX normally
caches models under `~/.paddlex`; `PADDLE_PDX_CACHE_HOME` changes this location.
The script sets no hosted inference endpoint and needs no API key. Model
downloads and registry checks still require network access. Model revisions
and all transitive dependencies are not frozen by these four package pins.

This transcribes content; it does not solve, grade, or separate questions from
printed answers. Equations and reading order still need review. A successful
run verifies page coverage, not recognition accuracy. There is no measured
accuracy comparison with Docling yet.

Tested locally on an Apple M5 Mac with 24 GB RAM using Python 3.13: a one-page
synthetic demo completed in 231 seconds, including the initial model downloads.
The questions, numerical values, and simple math were retained. This is a smoke
test, not a formula-accuracy benchmark or a steady-state time-per-page estimate.
No private exam was used for this test. Seven synthetic wrapper tests also pass.

Paddle documentation: [Apple Silicon setup](https://www.paddleocr.ai/v3.6.0/en/version3.x/pipeline_usage/PaddleOCR-VL-Apple-Silicon.html)
and [pipeline reference](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PaddleOCR-VL.html).

Run the Paddle wrapper tests without downloading weights or reading exams:

```bash
uv run --python .venv-paddle/bin/python -m unittest discover -s tests -p test_extract_paddle.py -v
```

## How extraction works

This describes [extract_exam.py](extract_exam.py) with the pinned
`docling==2.137.0` dependency. Our script configures Docling and writes its result;
Docling and its local models do the document recognition. No GPT or other hosted
chat model is called.

### Processing one exam

1. **Check paths (`validate_paths`).** Require one existing local `.pdf` and a
   new `.md` destination. Reject directories, URLs, an existing output, and a
   destination that resolves to the input. The script never scans `exams/`.
2. **Configure Docling (`make_converter`).** Create a PDF-only
   `DocumentConverter` with `PdfFormatOption` and `PdfPipelineOptions`. Docling's
   defaults select `StandardPdfPipeline` and
   `ThreadedDoclingParseDocumentBackend`.
3. **Parse and render pages.** The PDF backend obtains embedded text and its
   coordinates. Page images are rendered locally for the recognition stages.
   A scanned page may have no embedded text; its words must be recognized from
   pixels. These internal images are not exported as output files.
4. **Detect layout.** The Heron layout model locates and labels regions such as
   text, headings, tables, formulas, and pictures. These labels determine which
   specialized stages process each region.
5. **Run OCR, then associate text with layout regions.** OCR supplements the
   PDF text where needed. It is enabled by default, but full-page OCR is not
   forced. `--no-ocr` skips this stage. Layout post-processing associates the
   text cells with the detected regions.
6. **Reconstruct tables and document order.** TableFormer identifies table
   structure and matches text to cells. Page assembly and reading-order
   processing organize the recognized content into a `DoclingDocument`.
7. **Recognize formulas.** Formula enrichment applies CodeFormulaV2 to detected
   formula regions, using image crops to generate LaTeX. This is learned
   transcription, not a symbolic parser or a solver. It does not guarantee
   detection of every inline equation. `--no-formulas` disables this step.
8. **Check conversion status (`convert_pdf`).** Require
   `ConversionStatus.SUCCESS`. A failed or partially successful conversion is
   rejected before writing Markdown. A successful status means the pipeline
   completed; it does not prove transcription accuracy or completeness.
9. **Export pages (`render_document`).** Call `export_to_markdown` for each
   returned PDF page in numeric order. Keep the recognized text, headings,
   formulas, and tables. Use image placeholders, omit image annotations, and
   do not traverse text nested inside picture elements. Add source-page
   comments and explicit markers for pages with no extracted text. Reject an
   entirely empty or figure-only transcription.
10. **Write one file (`write_output`).** Save UTF-8 Markdown, creating the output
    directory if needed. Exclusive file creation prevents overwriting another
    result, including one created while extraction was running. The terminal
    prints the output path, page count, omitted-figure count, and empty-page
    warnings, rather than the extracted problem text.

For example, a recognized fraction can appear as `\frac{x^2}{1+x}` inside a
LaTeX math block. The script does not derive this formula from the question or
solve it; the formula-recognition model transcribes what it sees.

### Models and settings

The script explicitly sets these options:

| Setting | Value | Effect |
| --- | --- | --- |
| `enable_remote_services` | `False` | Disable Docling's remote inference services. |
| `do_ocr` | `True`, unless `--no-ocr` | Recognize text in scanned/image regions. |
| `do_formula_enrichment` | `True`, unless `--no-formulas` | Transcribe detected formulas into LaTeX. |
| `do_table_structure` | `True` | Recover table rows, columns, and cells. |
| `do_picture_description` | `False` | Do not generate descriptions of figures. |
| `do_picture_classification` | `False` | Do not run the optional figure classifier. |
| `generate_picture_images` | `False` | Do not retain figure images for export. |

Other settings use Docling's defaults. These were inspected in the installed
2.137.0 package without opening any exam:

| Component | Default used by this configuration |
| --- | --- |
| Layout recognition | [Heron](https://huggingface.co/docling-project/docling-layout-heron), repository `docling-project/docling-layout-heron`, revision `main`. |
| Formula recognition | [CodeFormulaV2](https://huggingface.co/docling-project/CodeFormulaV2), repository `docling-project/CodeFormulaV2`, revision `main`; a local runtime is selected automatically. |
| Table recognition | TableFormer in `ACCURATE` mode, with cell matching; weights from `docling-project/docling-models`, revision `v2.3.0`. |
| OCR | `OcrAutoOptions`; the engine depends on the operating system and installed packages. |
| Compute device | Automatic device selection; the script does not force CPU or GPU. |

OCR is **not hard-coded to RapidOCR**. In this version, automatic selection tries
platform-specific engines when available, then RapidOCR with ONNX Runtime,
EasyOCR, and RapidOCR with PyTorch. A plain installation can therefore behave
differently from an environment containing optional OCR packages.

Pinning Docling does not pin every transitive dependency or freeze models whose
revision is `main`. For reproducible benchmark runs, also record installed
package versions and the downloaded model revisions. The script currently
does not generate that record automatically.

See the [pipeline option reference](https://docling-project.github.io/docling/reference/pipeline_options/)
and [formula-enrichment documentation](https://docling-project.github.io/docling/usage/enrichments/).

### Why Hugging Face is contacted

Python packages and trained model weights are separate downloads:

- **Installation:** `uv pip install` installs Docling and dependencies into
  `.venv/`. These include PDF parsing/rendering tools, Docling Core for structured
  documents and Markdown, PyTorch/Transformers for local models, RapidOCR, and
  supporting numerical/image libraries.
- **First extraction:** model loaders fetch missing weights and configuration
  files, including from Hugging Face. The models then run on this computer.
- **Later extractions:** cached weights are reused, although a loader may still
  check remote metadata. Deleting `.venv/` does not delete these shared caches.

The script configures no remote inference endpoint and does not upload the PDF
to Hugging Face for processing. `enable_remote_services=False` is not an
offline/network switch: downloading model files remains allowed. Docling
documents this distinction in its [remote-services and offline guide](https://docling-project.github.io/docling/usage/advanced_options/).

Hugging Face's default Hub cache is `~/.cache/huggingface/hub`, unless environment
settings such as `HF_HOME`, `HF_HUB_CACHE`, or `XDG_CACHE_HOME` change it. Docling's
model-prefetch utility defaults to `~/.cache/docling/models`; OCR engines may
also maintain their own caches. This script does not override those locations.
See [Hugging Face cache settings](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables).

Once all required Hugging Face files are cached, this command disables Hub
network requests and fails if required cached files are missing:

```bash
HF_HUB_OFFLINE=1 uv run python extract_exam.py exams/Analysis3_25.pdf --output output/offline.md
```

`HF_HUB_OFFLINE` only controls the Hugging Face client; it does not block uv or
other downloaders. It is not a system-wide offline guarantee. For an entirely
disconnected setup, prefetch the models needed by the selected engines and use
the artifact-path instructions in Docling's offline guide.

### Commands and output

| Argument | Meaning |
| --- | --- |
| `pdf` | Required path to exactly one local exam PDF. |
| `-o`, `--output` | New `.md` destination; relative paths use the current shell directory. |
| `--no-ocr` | Disable OCR; an image-only scan may then produce no usable text. |
| `--no-formulas` | Disable formula enrichment; mathematical text may remain incomplete or poorly formatted. |
| `-h`, `--help` | Display usage without opening a PDF or initializing models. |

Without `--output`, the destination is `output/<PDF filename stem>.md` beside
the script, regardless of the shell's working directory. No separate problem
JSON, image files, solutions, or grades are produced. The output uses:

- `<!-- PDF page N -->` to identify source pages;
- `[FIGURE OMITTED: consult the original PDF if this question depends on it.]`
  where a figure is omitted;
- `[NO TEXT EXTRACTED ON THIS PAGE: check the original PDF.]` for pages with no
  recognized text beyond figure placeholders.

The process returns exit code `0` after writing output and `1` for handled
validation, conversion, or write failures. Invalid command-line syntax returns
`2`. Empty-page warnings do not change a successful exit code to a failure.

The exporter follows Docling's recognized document structure; it is not a
byte-for-byte extraction of every PDF text object. Misclassified content, such
as a problem detected as part of a picture, can be omitted. This is why manual
comparison with the source remains necessary.


## Output and limits

- Preserves recognized question headings, numbering, subparts, prose and tables.
- Converts recognized mathematical formulas to LaTeX math blocks.
- Adds PDF page comments to help locate the source of a transcription.
- Keeps exam instructions and surrounding text. It does **not** guess which
  paragraphs are questions or separate individual problems into JSON records.
- Omits figures and inserts explicit placeholders. Questions that depend on a
  diagram still require that diagram; they are not converted into self-contained
  text-only questions. It does not invent figure descriptions.
- Refuses failed or partial conversions. Pages without extracted text are
  explicitly marked; an entirely empty extraction fails without writing output.

This is a transcription tool, not a guarantee that every problem was recognized.
Check reading order, subscripts, fractions, symbols, and table cells against the
original before using the output as a benchmark. Inline maths, unusual layouts,
scans, and handwriting can be misread. Supply an unanswered question paper:
the extractor does not distinguish supplied solutions or student answers from
question text.

Docling documentation: [formula enrichment](https://docling-project.github.io/docling/usage/enrichments/)
and [Markdown export](https://docling-project.github.io/docling/reference/docling_document/).

## Tests

```bash
uv run python -m unittest discover -s tests -v
```

Tests use synthetic in-memory documents and temporary dummy files. They never
read `exams/`, download model weights, or measure OCR/formula recognition accuracy.
