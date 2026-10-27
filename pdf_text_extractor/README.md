# Exam PDF text extractor

Convert one explicitly selected exam PDF into LLM-readable Markdown using
PaddleOCR-VL 1.6 locally, with LaTeX for recognized equations and tables that
may use HTML. This program transcribes documents; it does not answer or grade
questions. Figures are replaced with placeholders. An optional Swiss AI step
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
and locked dependencies. Existing extractor environments are preserved but
are not used by these commands. Initial model downloads can take several
minutes. Default Markdown extraction needs no API key and runs locally.

The result is `pdf_text_extractor/output/your-exam.paddle.md`. Input exams, outputs, and virtual
environments are ignored by Git. The program only opens the PDF explicitly
passed to it; it never scans `exams/`. Existing outputs are never overwritten.

```bash
uv run --locked --no-env-file python pdf_text_extractor/extract_paddle.py pdf_text_extractor/exams/your-exam.pdf --output pdf_text_extractor/output/revised.paddle.md
```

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
| `--device` | `cpu` (default), or `gpu:0` with a separate CUDA setup. |
| `--structure` | After extraction, send the selected text to Swiss AI to create a structured exam bundle. |
| `--exam-id` | Stable exam identifier, required with `--structure`, such as `mechanics_2025`. |
| `--solutions-pdf` | Optional, explicitly selected solution PDF for the structuring step. |
| `--rubric-pdf` | Optional, explicitly selected rubric PDF for the structuring step. |
| `--structured-output` | New bundle directory; defaults to `<Markdown parent>/<exam-id>`. |
| `--structure-model` | Swiss AI structuring model; otherwise use `SWISSAI_SOLVER_MODEL`. |
| `-h`, `--help` | Show usage without opening a PDF or initializing models. |

The default destination is `output/<PDF filename stem>.paddle.md` beside the
script, regardless of the shell's working directory. The output uses:

- `<!-- PDF page N -->` to identify source pages;
- `[FIGURE OMITTED: consult the original PDF if this question depends on it.]`
  where a figure is omitted;
- `[NO TEXT EXTRACTED ON THIS PAGE: check the original PDF.]` for empty pages.

The script writes UTF-8 Markdown with exclusive creation to prevent accidental
overwrites, including an output created while inference was running. The
terminal reports the output path, page count, omitted figures, elapsed time,
and empty-page warnings. Exit codes are `0` after writing output, `1` for
handled extraction/write failures, and `2` for invalid command-line syntax.
Empty-page warnings alone do not make a run fail.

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
`SWISSAI_SOLVER_MODEL`; the explicit model flags override it. Configure credentials
locally in `eth_agent_harness/.env`. There is no new environment setting or
dependency. All commands use the repository's shared uv environment.

**This optional step makes model requests.** It sends selected extracted text
only through the existing client restricted to the Swiss AI endpoint. The
question-structuring request never receives the reference documents. Separate
requests align supplied solutions and marking criteria to the question labels.
No output-token cap or automatic retry is added; provider defaults and limits
still apply. Without `--structure`, extraction remains local and key-free.

The fresh bundle contains:

| File | Contents |
| --- | --- |
| `questions.json` | Required question inventory: exam/shared context, labelled questions and subparts, MCQ choices, source pages, and any printed maximum marks. |
| `solutions.json` | Only nonempty solutions extracted from an explicitly supplied solution document, aligned to question IDs. |
| `rubric.json` | Only actual grading criteria with points found in the supplied solution or rubric document. A total mark allocation alone is not a rubric. |
| `manifest.json` | Source hashes, model, token usage, prompt version, and extraction/review metadata. |

Question documents contain `schema_version`, `exam_id`, `context`, `questions`,
`review_required`, and `warnings`. Each question has `question_id`, `problem`,
`subproblem`, `question`, `context`, `choices` (`label`/`text` pairs),
`source_pages`, and `max_points`. Solution records contain `question_id`,
`solution`, `selected_option`, and `source_pages`. Rubric records contain
`question_id`, `criteria` (`id`, `description`, `max_points`), `source`
(`solutions` or `rubric`), and `source_pages`.

The step extracts supplied references rather than generating missing solutions
or rubrics. Labels must align strictly. All structured documents have
`review_required: true`; this is informational and does not block import or
grading. Question coverage, equations and reference alignment can still contain
errors. Omitted figures are flagged; structuring does not recover diagrams or
establish correctness.

All model results are validated before a fresh destination directory is
created. Each JSON file is flushed and synced; `manifest.json` is written last
as the completion marker. A directory without it is incomplete. Handled
failures remove newly created bundle files. Existing destinations and symlink
paths are rejected. Bundle directories use owner-only `0700` permissions and
files use `0600`; keep custom destinations private and Git-ignored too. Source
text and reference material must not enter public repos or cloud tools.

### Use the bundle in the exam UI

The UI discovers `output/<bundle>/questions.json` alongside flat Markdown files.
Refresh the exam list after structuring. The baseline reads only the question
document; **Grade exam** loads optional solutions and rubrics and produces a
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
review is available. No images or grades are exported by the extractor.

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
page validation, figure placeholders, and overwrite protection as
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
