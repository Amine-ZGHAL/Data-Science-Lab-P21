# Exam PDF text extractor

Convert one explicitly selected exam PDF into LLM-readable Markdown using
PaddleOCR-VL 1.6 locally, with LaTeX for recognized equations and tables that
may use HTML. This program transcribes documents; it does not answer or grade
questions. Available Paddle figure crops are retained as local PNG images. An optional Swiss AI step
can organize the transcription and explicitly supplied reference documents
into separate JSON files that the exam UI imports for solving and grading.

## Install and run

From the repository root, using the shared uv environment:

```bash
uv sync --locked
uv run --locked --no-env-file python pdf_text_extractor/extract_paddle.py pdf_text_extractor/exams/your-exam.pdf
```

Replace `your-exam.pdf` with the PDF you choose. No activation is needed. The
extractor and baseline app use the same repository `.venv`, Python version,
and locked dependencies. No separate extractor environment is needed.
Initial model downloads can take several
minutes. Default Markdown extraction needs no API key and runs locally.

The result is `pdf_text_extractor/output/your-exam.paddle.md`. Input exams, outputs, and virtual
environments are ignored by Git. The program only opens the PDF explicitly
passed to it; it never scans `exams/`. Existing outputs are never overwritten.

```bash
uv run --locked --no-env-file python pdf_text_extractor/extract_paddle.py pdf_text_extractor/exams/your-exam.pdf --output pdf_text_extractor/output/revised.paddle.md
```

## Direct LLM extraction from PDF

`llm_extractor.py` is an alternative to local Paddle OCR. It sends one PNG page
per Swiss AI request and saves Markdown with
textual descriptions of figures at their positions in the exam. Pages are rendered at 144 DPI into private temporary PNGs that are removed
on exit. No permanent page images, diagram crops, or image inventory are created.

Configure `SWISSAI_EXTRACTOR_MODEL` in `eth_agent_harness/.env` with a
vision-capable model ID, alongside the existing `SWISSAI_API_KEY`. This uses the
existing local credential loader and endpoint restrictions, with no local socket timeout.
From the repository root:

```bash
uv run --locked --no-env-file python pdf_text_extractor/llm_extractor.py \
  Exam_123
```

Put the PDF at `pdf_text_extractor/exams/Exam_123.pdf`. The command reads only
that PDF and renders its pages in source order before making API requests.
It writes `pdf_text_extractor/output/Exam_123.llm.md`.
Each response must include its matching `<!-- PDF page N -->` marker and a
nonempty page section. Blank or unreadable pages must be explicitly marked by the model.
Each PNG must be at most 8 MiB. There is no combined request-size or generated
Markdown size cap. The selected model may impose image-count and context limits.
Up to four page requests run concurrently, with the same per-page validation.
Markdown is appended in source order; early responses wait for preceding pages.
If a page fails, only the completed contiguous prefix remains saved. Queued
requests are cancelled; already running requests finish without being saved.
Failed requests are not retried automatically. To continue after a failure,
rerun with the same exam ID and the same PDF:

```bash
uv run --locked --no-env-file python pdf_text_extractor/llm_extractor.py Exam_123 --resume
```

Resume checks that the saved Markdown contains consecutive, nonempty page
sections starting at page 1. It renders the PDF locally again, sends only
unsaved pages to the API, and appends them to the same Markdown file in order.
Up to four page requests can be in flight.

For example, if pages 1 through 12 were saved and page 13 failed, resume starts at
page 13. If page 14 returned before page 13 failed, page 14 is requested again
because its response never reached the Markdown file.

If no output was created, resume starts at page 1. A complete export makes
no model requests. Without `--resume`, the Markdown destination must be new.

No output-token cap, response-size cap or socket timeout is added; truncated
responses are rejected.

This is a live API operation that sends full page images, including anything
printed on them. Imports and `--help` do not read credentials or make requests.
Review transcription and figure descriptions locally; page-marker validation
does not establish accuracy or completeness. Descriptions replace the diagrams
in this export: subsequent solving uses those descriptions rather than the
original pixels. Use the Paddle pipeline when you want retained diagram crops.
The resulting Markdown can also be passed to `structure_exam.py` below.

To describe figures in an existing Paddle export, run:

```bash
uv run --locked --no-env-file python pdf_text_extractor/llm_description.py Exam_123
```

This reads `output/Exam_123.paddle.md` and its retained image inventory. Each
inventoried crop receives its own model request with the original exam text as
context. Descriptions replace the matching image links in a new
`output/Exam_123.paddle.llm.md`; other text and page markers stay intact. Source
paths are relative to `pdf_text_extractor/`. No source-text, description-length,
request-size or output-size cap is imposed, and the original export is preserved.

## Extract course materials for RAG

`course_summary_extractor.py` transcribes a course summary, cheatsheet, or
formula collection into Markdown. It keeps page markers and describes figures.
It uses numbered chapters and unnumbered topic labels as Markdown headings.
For dense layouts, it asks the model to read each column or panel in order and
keep formulas with their symbol definitions and conditions.

Set `SWISSAI_COURSE_EXTRACTOR_MODEL` to a vision-capable Swiss AI model ID in
`eth_agent_harness/.env`, alongside the existing `SWISSAI_API_KEY`. The course
extractor requires its own model setting. The command sends full page images
to Swiss AI, so use it with course materials approved for that use.

Put `course_summary.pdf` in `pdf_text_extractor/course_materials/`. From the
repository root, pass the filename without the `.pdf` extension:

```bash
uv run --locked --no-env-file python pdf_text_extractor/course_summary_extractor.py \
  course_summary
```

Use the same command for a file such as `Mechanics_III_Cheatsheet.pdf` or
`Mechanics_III_Formulas.pdf`. Both the extractor and the chunker detect
cheatsheet and formula names and otherwise use the summary guidance. Use
`--material-type summary`, `--material-type cheatsheet`, or
`--material-type formulas` to override that choice. Quote names containing spaces.

The default output is `pdf_text_extractor/course_materials/course_summary.llm.md`.
This folder is Git-ignored and outside the exam catalog. Use
`--output /path/to/notes.llm.md` to choose a different destination. To continue
an interrupted extraction, rerun the command with `--resume`, the same PDF,
and the same output path. Resume keeps saved pages. To apply the new
transcription guidance to a completed export, move the old Markdown aside
before extracting it again.

### Split the Markdown into searchable passages

Set `SWISSAI_COURSE_CHUNKER_MODEL` in `eth_agent_harness/.env` to the Swiss AI
model that should plan the chunks. From the repository root, pass the same
filename stem:

```bash
uv run --locked --no-env-file python -m eth_harness.course_chunker course_summary
```

The chunker sends one main section and its subheadings per request. For a
compact export with all its topics nested under one title, it uses those topics
as sections. Unheaded text falls back to PDF page groups. Large sections can
be divided at subheadings, page boundaries, or paragraph breaks, with
subheadings preferred. It processes up to four parts at a time through the
shared API rate limiter.

For each part, the model returns the line boundaries, topics, keywords, and
kinds of useful passages. A passage can be a method, a worked example, or a
coherent group of formulas with their assumptions. The chunker skips explicit
contents sections and the model can leave gaps for irrelevant lines, including
unsolved exercises. The chunker copies the original text, line ranges, and page ranges into
`eth_agent_harness/results/course_chunks/course_summary.chunks.jsonl`, one passage
per line in source order. It refuses to overwrite an existing export.

If chunking stops with an error or is interrupted, rerun the command with
`--resume`. Keep the same Markdown inputs in the same order, and repeat any
`--output` and `--material-type` options.

```bash
uv run --locked --no-env-file python -m eth_harness.course_chunker course_summary --resume
```

Completed parts are saved as each request succeeds, including parts that have
no passages to export. Resume sends only unfinished parts. The final JSONL
appears in the course context picker once all parts are complete.

To use several documents together, pass their Markdown filename stems and
name the combined output. Each passage retains its own document and page
references.

```bash
uv run --locked --no-env-file python -m eth_harness.course_chunker \
  Mechanics_III_Course_Summary Mechanics_III_Cheatsheet Mechanics_III_Formulas \
  --output Mechanics_III_Combined
```

Select `Mechanics_III_Combined.chunks.jsonl` as the course context.

To use that JSONL while solving, see [Course context (RAG)](../eth_agent_harness/README.md#course-context-rag).

## How extraction works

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
5. Keep actual Paddle image crops, their captions, and stable figure/page IDs.
   Missing crops become explicit placeholders; whole-page images are never a fallback. Require one
   result per source page, sort by page index, mark empty pages, and reject a
   missing/duplicate page or an entirely empty transcription before writing.

The default `--device cpu` works with the native Apple Silicon installation.
It does **not** use the Mac GPU. `--device gpu:0` requires a supported NVIDIA GPU
and the `gpu` dependency group in the same shared environment; see the
[GPU setup guide](README_GPU.md). The default `cpu` group installs the CPU runtime.
The pinned setup uses PaddleOCR 3.6.0, PaddleX 3.6.1, PaddlePaddle 3.2.1, and
pypdf 6.20.0. Package version 3.6.0 and model version 1.6 are different things.

The first run downloads weights; subsequent runs reuse them. PaddleX normally
caches models under `~/.paddlex`; `PADDLE_PDX_CACHE_HOME` changes this location.
The OCR stage uses no hosted inference endpoint and needs no API key. Model
downloads and registry checks still require network access. The repository's
`uv.lock` freezes package dependencies; it does not freeze model revisions.

Default extraction transcribes content; it does not solve, grade, or separate
questions from printed answers. The optional structuring step below performs
that separation. Equations and reading order still need review. A successful
run verifies page coverage, not recognition accuracy.

Tested locally on an Apple M5 Mac with 24 GB RAM using Python 3.13: a one-page
synthetic demo completed in 231 seconds, including the initial model downloads.
The questions, numerical values, and simple math were retained. This is a smoke
test, not a formula-accuracy benchmark or a steady-state time-per-page estimate.
No private exam was used for this test.

Paddle documentation: [Apple Silicon setup](https://www.paddleocr.ai/v3.6.0/en/version3.x/pipeline_usage/PaddleOCR-VL-Apple-Silicon.html)
and [pipeline reference](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PaddleOCR-VL.html).

## Commands and output

| Argument | Meaning |
| --- | --- |
| `pdf` | One existing local PDF file. |
| `-o`, `--output` | New `.md` destination; relative paths use the shell's working directory. |
| `--device` | `cpu` (default), or `gpu:0` with an NVIDIA GPU and the shared `gpu` dependency group. |
| `--omit-images` | Opt into text-only extraction with figure placeholders. |
| `--structure` | After extraction, send the selected text to Swiss AI to create a structured exam bundle. |
| `--exam-id` | Stable exam identifier, required with `--structure`, such as `mechanics_2025`. |
| `--solutions-pdf` | Optional, explicitly selected solution PDF for the structuring step. |
| `--rubric-pdf` | Optional, explicitly selected rubric PDF for the structuring step. |
| `--structured-output` | New bundle directory; defaults to `<Markdown parent>/<exam-id>`. |
| `--structure-model` | Swiss AI structuring model; otherwise use `SWISSAI_STRUCTURING_MODEL`. |
| `-h`, `--help` | Show usage without opening a PDF or initializing models. |

The default destination is `output/<PDF filename stem>.paddle.md` beside the
script, regardless of the shell's working directory. The output uses:

- `<!-- PDF page N -->` to identify source pages;
- local PNG image links and `<!-- FIGURE page_0001_figure_0001; PDF page 1 -->`
  markers for retained crops;
- `[FIGURE OMITTED: consult the original PDF if this question depends on it.]`
  where Paddle supplied no usable crop, or `--omit-images` was selected;
- `[NO TEXT EXTRACTED ON THIS PAGE: check the original PDF.]` for empty pages.

The script writes UTF-8 Markdown with exclusive creation to prevent accidental
overwrites, including an output created while inference was running. The
terminal reports the output path, page count, retained crops, elapsed time,
and empty-page warnings. Exit codes are `0` after writing output, `1` for
handled extraction/write failures, and `2` for invalid command-line syntax.
Empty-page warnings alone do not make a run fail.

For `your-exam.paddle.md`, retained crops live in
`your-exam.paddle.assets/page_0001_figure_0001.png`. The adjacent
`your-exam.paddle.images.json` records `schema_version: 1`, the Markdown's
`markdown_sha256`, and an `images` list containing each `id`, relative `path`,
and `source_page`. These files are written before structuring starts. Text-only
exports have no image sidecar. Keep the Markdown, sidecar, and asset folder
together; editing the Markdown invalidates its inventory hash.

## Optional structured exam bundle

Add `--structure` to explicitly request a Swiss AI poststep after local OCR:

```bash
uv run --locked --no-env-file python pdf_text_extractor/extract_paddle.py path/to/exam.pdf --structure --exam-id mechanics_2025
```

Supply reference PDFs only when you have them. These options work with both
the CPU and GPU entry points:

```bash
uv run --locked --no-env-file python pdf_text_extractor/extract_paddle.py path/to/exam.pdf \
  --structure --exam-id mechanics_2025 \
  --solutions-pdf path/to/solutions.pdf \
  --rubric-pdf path/to/rubric.pdf \
  --structured-output pdf_text_extractor/output/mechanics_2025 \
  --structure-model MODEL_ID
```

Replace the paths and model ID with your choices; omit unavailable reference
files. The exam Markdown destination and bundle directory must be new. Without
`--structured-output`, the bundle is created beside the resulting Markdown in
a directory named after `--exam-id`.

To structure an existing, explicitly selected Markdown transcription without
running OCR again:

```bash
uv run --locked --no-env-file python pdf_text_extractor/structure_exam.py \
  --exam-markdown CHOSEN.md --exam-id mechanics_2025 \
  --output-dir pdf_text_extractor/output/mechanics_2025 \
  --solutions-markdown SOLUTIONS.md --rubric-markdown RUBRIC.md --model MODEL_ID
```

Here too, the solution, rubric, and model arguments are optional. Both entry
points use the existing Swiss AI credential loader and default to
`SWISSAI_STRUCTURING_MODEL`; the explicit model flags override it. Set this dedicated
model locally in `eth_agent_harness/.env`; there is no fallback to the solver model.
Choose a vision-capable structuring model when supplying diagrams. All commands
use the repository's shared uv environment, with no additional dependency.

**This optional step makes model requests.** It sends selected extracted text
only through the existing client restricted to the Swiss AI endpoint. The
question-structuring request never receives the reference documents. Separate
requests align supplied solutions and marking criteria to the question labels.
No output-token, response-size, generated-text or export-size cap is added, and
requests have no local socket timeout or automatic retry. Source-file validation
still applies; provider defaults and limits remain outside the app's control.
Without `--structure`, extraction remains local and key-free.

The fresh bundle contains:

| File | Contents |
| --- | --- |
| `questions.json` | Required question inventory: exam/shared context, labelled questions and subparts, MCQ choices, source pages, optional linked images, and printed maximum marks. |
| `assets/*.png` | Only primary-exam crops explicitly linked to questions; a shared diagram is copied once. |
| `solutions.json` | Only nonempty solutions extracted from an explicitly supplied solution document, aligned to question IDs. |
| `rubric.json` | Only actual grading criteria with points found in the supplied solution or rubric document. A total mark allocation alone is not a rubric. |
| `manifest.json` | Source hashes, model, token usage, prompt version, and extraction/review metadata. |

Question documents contain `schema_version`, `exam_id`, `context`, `questions`,
`review_required`, and `warnings`. Each question has `question_id`, `problem`,
`subproblem`, `question`, `context`, `choices` (`label`/`text` pairs),
`source_pages`, and `max_points`. Optional `images` lists bundle-relative paths,
for example `["assets/page_0001_figure_0001.png"]`; older text-only questions
remain valid. A question may link up to eight crops totalling 20 MiB, with each
crop at most 8 MiB and the unique exam crops at most 32 MiB. Solution records contain `question_id`,
`solution`, `selected_option`, and `source_pages`. Rubric records contain
`question_id`, `criteria` (`id`, `description`, `max_points`), `source`
(`solutions` or `rubric`), and `source_pages`.

The step extracts supplied references rather than generating missing solutions
or rubrics. Labels must align strictly. All structured documents have
`review_required: true`; this is informational and does not block import or
grading. Question coverage, equations and reference alignment can still contain
errors. The question pass uses only the primary exam's explicit crop inventory.
Solution/rubric-only assets are never loaded into that inventory. For a combined
question-and-solution PDF, marker placement and context guide the model to omit
solution figures. Ambiguous or unlinked crops are excluded with warnings; this
association can still be wrong and should be checked locally. No whole-page
fallback is used, since it could include printed solutions. Missing crops remain
flagged. These warnings do not add an approval gate.

All model results are validated before a fresh destination directory is
created. Linked crops, reference documents and `manifest.json` are written and
synced first. `questions.json` is published atomically last, so the UI cannot
discover a partly written export. Handled
failures remove newly created bundle files. Existing destinations and symlink
paths are rejected. Bundle directories use owner-only `0700` permissions and
files use `0600`; keep custom destinations private and Git-ignored too. Source
text and reference material must not enter public repos or cloud tools.

### Use the bundle in the exam UI

The UI discovers `output/<bundle>/questions.json` alongside flat Markdown files.
Refresh the exam list after structuring. The baseline reads only the question
document and its linked diagrams; **Grade exam** loads optional solutions and rubrics and produces a
provisional model score over the question inventory. **Human review** is optional.
Browsing or importing files makes no model request.

Earlier Markdown runs can use a matching bundle without rerunning the solver:
the manifest's exam source hash must match the saved run, and answer labels must
match the structured questions. The grader receives each exact question and its
shared context. See the [app guide](../eth_agent_harness/README.md#model-assessment)
for score weights, unanswered questions and grading history. The extractor and
UI continue to run independently with shared dependencies.

## Limits

The model can misread equations, symbols, tables, handwriting, and reading order.
Check the transcription against the original before using it as a benchmark.
Misclassified text can be omitted with a figure. Questions requiring a diagram
still need that diagram; the extractor does not invent figure descriptions.
Default Markdown retains instructions and any printed answers. Optional
structuring creates separate, provisional question/reference records; human
review is available. Crops preserve the pixels Paddle supplied, including labels;
OCR layout errors can still crop a diagram incorrectly. No grades are exported.
Older exports that contain only figure placeholders need a fresh extraction to
recover diagrams.

## Tests

```bash
uv run --locked --no-env-file --directory pdf_text_extractor python -m unittest discover -s tests -v
uv run --locked --no-env-file --directory eth_agent_harness python -m unittest discover -s tests -v
```

Run this command from the repository root.

Tests use synthetic page results and temporary dummy files. They never read
`exams/`, download weights, or measure model recognition accuracy. OCR and Swiss
AI requests are mocked; the tests do not need credentials or make live model
requests.

## NVIDIA GPU extraction

For the complete GPU guide, see [README_GPU.md](README_GPU.md), including
model details, installation, conversion examples, and troubleshooting.

`extract_paddle_gpu.py` uses the same PaddleOCR-VL 1.6 model, native backend,
page validation, retained diagram crops, optional figure placeholders, and overwrite protection as
`extract_paddle.py`. It explicitly selects `gpu:0` and checks CUDA availability
before opening the selected PDF. It fails if GPU support is missing.

Use Linux (including WSL2 with NVIDIA GPU support) or Windows with a supported
NVIDIA GPU. This CUDA path does not support Apple or AMD GPUs. In WSL, run all
commands below in the Ubuntu terminal from the repository root. First check:

```bash
nvidia-smi
```

The locked GPU group uses PaddlePaddle GPU 3.2.1 with CUDA 12.6 wheels from
Paddle's official index. CUDA 12.6 requires a compatible NVIDIA driver
(Linux minimum 550.54.14; WSL uses the Windows host NVIDIA driver).
See the [official installation guide](https://www.paddleocr.ai/v3.5.0/en/version3.x/paddlepaddle_installation.html)
for driver requirements. A CUDA-enabled runtime is required in addition to
selecting a GPU in the script.

Install into the repository's shared environment, then convert one chosen PDF:

```bash
uv sync --locked --no-default-groups --group gpu
FLAGS_allocator_strategy=naive_best_fit uv run --locked --no-env-file --no-default-groups --group gpu python pdf_text_extractor/extract_paddle_gpu.py pdf_text_extractor/exams/your-exam.pdf
```

Replace `your-exam.pdf` with your selected filename. The result is
`pdf_text_extractor/output/your-exam.paddle.md`. To choose a new destination:

```bash
FLAGS_allocator_strategy=naive_best_fit uv run --locked --no-env-file --no-default-groups --group gpu python pdf_text_extractor/extract_paddle_gpu.py pdf_text_extractor/exams/your-exam.pdf --output pdf_text_extractor/output/your-exam.gpu.md
```

An existing destination is rejected. The first run still downloads model
weights; GPU acceleration does not remove download time. Speed and maximum
page size depend on GPU memory and document complexity. If memory is exhausted,
close other GPU applications or use a GPU with more available memory. No GPU
speed benchmark has been run for this addition.

CPU and GPU dependency groups are mutually exclusive because both Paddle
packages provide the same Python module. Keep `--no-default-groups --group gpu`
on every GPU invocation; ordinary `uv run` selects the default CPU group.
To restore the CPU setup, run `uv sync --locked`. No separate environment or
manual pip replacement is needed. You can select another physical GPU by
setting `CUDA_VISIBLE_DEVICES` before running; the script uses visible device 0.
