# PaddleOCR-VL GPU PDF extractor

Convert one selected exam PDF to Markdown locally with
[`extract_paddle_gpu.py`](extract_paddle_gpu.py). This entry point uses an NVIDIA
CUDA GPU and reuses [`extract_paddle.py`](extract_paddle.py) for PDF processing
and Markdown export. It transcribes text, formulas, and tables; it does not
solve or grade questions. Available figure crops are saved as local PNGs. An optional Swiss AI
poststep can organize the extracted text into a structured exam bundle.

## Requirements

- A supported NVIDIA GPU with a CUDA 12.6-compatible driver.
- Linux, WSL2 with NVIDIA GPU support, or a supported Windows installation.
  Apple and AMD GPUs are not supported by this CUDA implementation.
- `uv` and the repository checkout. The project selects Python 3.13 and uses
  the shared repository `.venv` and `uv.lock`.
- Internet access for dependency installation and initial model downloads.
  Default Markdown extraction needs no API key. Optional `--structure` uses
  the project's existing Swiss AI credentials.

Run all commands from the repository root. On WSL2, use an **Ubuntu terminal**.
The command examples below use Bash syntax:

```bash
nvidia-smi
```

`nvidia-smi` should list your GPU. If it fails in WSL, check the Windows host
NVIDIA driver and GPU access in WSL before installing dependencies. See the
[Paddle installation guide](https://www.paddleocr.ai/v3.5.0/en/version3.x/paddlepaddle_installation.html)
for CUDA driver requirements.

## Install the GPU dependencies

```bash
uv sync --locked --no-default-groups --group gpu
```

The GPU dependency group installs `paddlepaddle-gpu==3.2.1` from Paddle's official
CUDA 12.6 index. It replaces the default CPU dependency group in the same shared
environment. Do not install CPU and GPU Paddle together: both provide the
`paddle` Python module. No component-specific virtual environment or manual
`pip` installation is needed.

Keep `--no-default-groups --group gpu` on **every GPU run**. An ordinary
`uv run` selects the default CPU group and may switch the environment back.

The extraction commands below set `FLAGS_allocator_strategy=naive_best_fit`
before Paddle starts. This selects Paddle's preallocating GPU memory allocator;
it resolved the observed stall after model loading in a local run. The setting
applies only to that command and does not change the model or recognition
settings. High reserved GPU memory can still be normal. The script does not
set this variable automatically, so keep the prefix when running extraction.

No timeout or forced termination is included: extraction can run until it
finishes, including documents that take longer than three minutes.

## Convert a PDF

Run from the repository root. Choose one PDF explicitly and replace
`your-exam.pdf` with its filename:

```bash
FLAGS_allocator_strategy=naive_best_fit uv run --locked --no-env-file --no-default-groups --group gpu python pdf_text_extractor/extract_paddle_gpu.py "pdf_text_extractor/exams/your-exam.pdf"
```

The default result is:

```text
pdf_text_extractor/output/your-exam.paddle.md
```

The script never scans the exams directory. Paths containing spaces must be
quoted. The input must be a local `.pdf` file; encrypted PDFs are rejected.

To choose a destination, or keep a GPU result alongside an existing CPU result:

```bash
FLAGS_allocator_strategy=naive_best_fit uv run --locked --no-env-file --no-default-groups --group gpu python pdf_text_extractor/extract_paddle_gpu.py "pdf_text_extractor/exams/your-exam.pdf" --output "pdf_text_extractor/output/your-exam.gpu.md"
```

The destination must end in `.md` and must not already exist. Relative paths
are relative to your terminal's current directory. Without `--output`, the
output directory is always beside the script.

Show command help without loading Paddle, opening a PDF, or downloading models:

```bash
FLAGS_allocator_strategy=naive_best_fit uv run --locked --no-env-file --no-default-groups --group gpu python pdf_text_extractor/extract_paddle_gpu.py --help
```

| Argument | Meaning |
| --- | --- |
| `pdf` | One explicitly selected local PDF. |
| `-o`, `--output` | New Markdown destination. Existing files are never overwritten. |
| `--omit-images` | Text-only extraction; replace figures with placeholders. |
| `--structure` | After local OCR, explicitly send selected text to Swiss AI for structuring. |
| `--exam-id` | Stable identifier required with `--structure`, such as `mechanics_2025`. |
| `--solutions-pdf` | Optional, explicitly selected solution PDF. |
| `--rubric-pdf` | Optional, explicitly selected rubric PDF. |
| `--structured-output` | New bundle directory; defaults to `<Markdown parent>/<exam-id>`. |
| `--structure-model` | Swiss AI model override; otherwise use `SWISSAI_STRUCTURING_MODEL`. |
| `-h`, `--help` | Display usage and exit. |

The GPU entry point always selects `gpu:0`; it has no `--device` argument and
never falls back to CPU. To select another physical GPU on Linux/WSL, expose it
as visible device 0, for example:

```bash
FLAGS_allocator_strategy=naive_best_fit CUDA_VISIBLE_DEVICES=1 uv run --locked --no-env-file --no-default-groups --group gpu python pdf_text_extractor/extract_paddle_gpu.py "pdf_text_extractor/exams/your-exam.pdf"
```

This example requires a second GPU. Device numbers refer to the devices visible
to the process.

## Optional structuring after GPU extraction

CPU and GPU wrappers support the same structuring flags. For example:

```bash
FLAGS_allocator_strategy=naive_best_fit uv run --locked --no-env-file --no-default-groups --group gpu python pdf_text_extractor/extract_paddle_gpu.py path/to/exam.pdf \
  --structure --exam-id mechanics_2025 \
  --solutions-pdf path/to/solutions.pdf \
  --rubric-pdf path/to/rubric.pdf \
  --structured-output pdf_text_extractor/output/mechanics_2025 \
  --structure-model MODEL_ID
```

Replace the paths and model ID; omit unavailable reference PDFs and the model
override when using the configured `SWISSAI_STRUCTURING_MODEL`. This dedicated
setting has no fallback to the solver model. The optional step
uses the existing credential loader for `eth_agent_harness/.env`; no new
environment key or dependency is needed. OCR stays local, while `--structure`
explicitly sends extracted text through the client restricted to Swiss AI.
The question pass never receives reference documents. There is no app output
cap and no automatic retry; provider defaults and limits still apply.

The fresh bundle contains `questions.json` and `manifest.json`, plus
`solutions.json` only when supplied solutions yield nonempty entries and
`rubric.json` only when supplied reference documents contain actual criteria
with points. It extracts supplied references rather than generating missing
solutions or rubrics. Printed total marks alone do not create a rubric.
Structured questions can link diagram crops through `images: ["assets/page_0001_figure_0001.png"]`.
Only linked primary-exam crops are copied into the bundle; solution/rubric-only
images are excluded. Shared diagrams can be linked by several questions. For
combined question-and-solution PDFs, the model uses marker placement and context
to exclude solution figures and warns about ambiguous associations. No whole-page
fallback is used. Structured documents are provisional; their review flags are informational and
do not block grading. Missing crops remain flagged. Existing bundle directories
and symlink paths are rejected, and permissions are owner-only (`0700`/`0600`).

Existing Markdown can be structured without rerunning OCR. To keep the shared
environment on the GPU dependency group:

```bash
uv run --locked --no-env-file --no-default-groups --group gpu python pdf_text_extractor/structure_exam.py \
  --exam-markdown CHOSEN.md --exam-id mechanics_2025 \
  --output-dir pdf_text_extractor/output/mechanics_2025 \
  --solutions-markdown SOLUTIONS.md --rubric-markdown RUBRIC.md --model MODEL_ID
```

Reference/model arguments are optional, and the output directory must be new.
See the [structuring guide](README.md#optional-structured-exam-bundle) for the
schema and source tracking. The UI automatically discovers
`output/<bundle>/questions.json` alongside Markdown files after a refresh.
The baseline reads questions only; **Grade exam** loads optional solutions and
rubrics and shows a provisional model score. **Human review** is optional.
Importing and browsing make no model requests. See the
[app guide](../eth_agent_harness/README.md#model-assessment) for grading details.

## Model and extraction pipeline

| Setting | Value |
| --- | --- |
| Recognition model | `PaddleOCR-VL-1.6-0.9B` |
| Pipeline version | `v1.6` |
| Layout detection model | `PP-DocLayoutV3` |
| Inference backend | Local `native` Paddle backend |
| Device | `gpu:0` |
| GPU page batching | One page at a time for pipeline and layout detection to reduce peak memory |
| PaddleOCR package | `3.6.0` |
| PaddleX package | `3.6.1` |
| GPU runtime | `paddlepaddle-gpu==3.2.1`, CUDA 12.6 wheels |
| PDF reader | `pypdf==6.20.0` |

The model and extraction settings are shared with the CPU implementation.
Package version `3.6.0` and model version `1.6` describe different components.

1. Check that Paddle was compiled with CUDA, that a GPU is visible, and that
   device `gpu:0` can be selected. Stop if GPU initialization fails.
2. Validate the selected PDF and output path, then count pages with `pypdf`.
3. Initialize the local PaddleOCR-VL pipeline. Paddle renders pages into images,
   detects document regions, and recognizes text, formulas, and tables.
4. Export Markdown with recognized LaTeX and tables, which may contain HTML.
   `markdown_ignore_labels=[]` preserves numbering and footnotes. Chart
   interpretation, seal recognition, image-block OCR, orientation correction,
   and document unwarping are disabled.
5. Retain Paddle's actual figure crops, captions, and source-page markers; mark
   missing crops with placeholders. Check that every source
   page has exactly one result, and put pages in source order.
6. Write PNG crops and their hash-bound inventory, followed by UTF-8 Markdown,
   using exclusive creation to prevent overwrites.
   Missing or duplicate pages and entirely empty transcriptions cause failure.

OCR inference runs locally without a hosted inference endpoint. Initial model
weights and registry checks still need network access. Weights are normally
cached under `~/.paddlex`; `PADDLE_PDX_CACHE_HOME` changes the cache location.
`uv.lock` pins packages, not downloaded model revisions.

See the [PaddleOCR-VL pipeline reference](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PaddleOCR-VL.html)
for upstream model and pipeline documentation.

## Output and progress

The terminal reports recognized pages, the final destination, page count,
retained crop count, elapsed time, and empty-page warnings. Markdown includes:

- `<!-- PDF page N -->` before each source page.
- Local image links with stable figure IDs. For `your-exam.paddle.md`, crops
  are in `your-exam.paddle.assets/`; `your-exam.paddle.images.json` records their
  paths, source pages, and the matching Markdown hash. Keep all three together.
- `[FIGURE OMITTED: consult the original PDF if this question depends on it.]`
  when a crop is unavailable or `--omit-images` was requested.
- `[NO TEXT EXTRACTED ON THIS PAGE: check the original PDF.]` on an empty page.

An empty page can produce a warning while other pages succeed. An entirely
empty document fails without writing a result. Exit codes are `0` for success,
`1` for extraction, GPU initialization, or write failures, and `2` for invalid
command syntax.

## Performance and troubleshooting

GPU inference can reduce computation time, but this implementation has not
been benchmarked on a GPU. Download time, PDF rendering, page complexity, and
available GPU memory also affect total runtime. First-run timing includes
model downloads; subsequent runs reuse cached weights.

| Symptom | What to do |
| --- | --- |
| `Paddle is CPU-only` or GPU Paddle unavailable | Repeat the GPU sync command and include the GPU group flags on every run. |
| No CUDA GPU visible | Check `nvidia-smi`, the host driver, WSL GPU access, and `CUDA_VISIBLE_DEVICES`. |
| CUDA initialization failed | Check driver compatibility with the locked CUDA 12.6 runtime and the preceding backend logs. |
| Model loads but no pages complete and GPU utilization stays at 0% | Confirm the command starts with `FLAGS_allocator_strategy=naive_best_fit`. If it still stalls, investigate with a synthetic input rather than repeatedly running exams. |
| GPU out of memory | Close other GPU workloads or use a GPU with more available memory. No universal VRAM minimum has been measured here. |
| Output already exists | Choose a new `--output` filename. |
| First run takes a long time | Allow initial model downloads to finish; GPU acceleration does not speed up network downloads. |
| Missing or duplicate pages | No complete output is written. Check the backend logs and source PDF locally. |

To return the shared environment to the CPU implementation:

```bash
uv sync --locked
uv run --locked --no-env-file python pdf_text_extractor/extract_paddle.py pdf_text_extractor/exams/your-exam.pdf
```

## Accuracy and limits

Review equations, symbols, tables, handwriting, and reading order against the
original PDF. Page coverage checks do not establish recognition accuracy.
Figure pixels and labels are retained without resizing, but layout detection
may crop them incorrectly. Missing figures remain explicit placeholders; old
text-only exports need fresh extraction to recover their diagrams. Printed
answers remain in the default Markdown transcription. Optional `--structure`
separates question/reference records into provisional JSON documents, with
optional human review. Keep reference text out of the Markdown sent to the solver.

## Synthetic tests

Run the shared extractor and GPU entry point tests from the repository root:

```bash
uv run --locked --no-env-file --no-default-groups --group gpu --directory pdf_text_extractor python -m unittest discover -s tests -v
uv run --locked --no-env-file --no-default-groups --group gpu --directory eth_agent_harness python -m unittest discover -s tests -v
```

Tests use mocked Paddle initialization, synthetic page results, and temporary
dummy files. They do not open real exams, scan exam/output directories,
download model weights, make live Swiss AI requests, or measure GPU speed or
recognition quality. Structuring uses mocked requests and needs no credentials.
The test commands may install locked dependencies if they are not already present.
