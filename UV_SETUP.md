# One Python environment

Use the repository's `uv` workspace for ETH Exam Lab and the PDF extractor.
Both use Python 3.13.12 and the same root `.venv`. The root `pyproject.toml`
declares dependencies, `.python-version` selects Python, and `uv.lock` records
the resolved versions. The app is installed in editable mode. Source changes
need no package reinstall, but an already running server must be restarted to
load them. Do not restart it while jobs are active unless explicitly requested.

## Install

From the repository root:

```bash
uv sync --locked
```

Run this after cloning or pulling dependency changes. No environment activation
is needed. Avoid `uv pip install` for project dependencies: update
`pyproject.toml` and regenerate `uv.lock` when intentionally changing versions.
The Paddle packages are included in the default environment so running the app
and extractor does not switch environments or remove each other's packages.

## Start ETH Exam Lab

```bash
uv run --locked --no-env-file --directory eth_agent_harness python -m eth_harness ui
```

Open <http://127.0.0.1:8765/>. The working directory keeps the app's local
configuration, private inputs, and saved results under `eth_agent_harness/`.
`--no-env-file` prevents uv from loading dotenv files; the app itself loads its
existing `.env` only for an explicitly requested API action. Use `--port 8766`
if you want the port used by the current local experiments; the default is 8765.

The sidebar shows extracted exams and saved runs. Standard Markdown solving sends
numbered subquestions separately, keeps nested lettered parts together, and passes
only declared prerequisite answers. A separate Qwen formatter selects verbatim
answer spans. Select Standard for solving without tools, or Qwen + Python /
DeepSeek + Python for the same pipeline with an isolated persistent interpreter,
including NumPy and SymPy. New Python runs stream model responses and put tool
instructions in the user message. The old calculator `--mode harness` prototype
remains disabled.

Model grading and optional human review are available in the UI. Python batches
use DeepSeek with official problem-specific solution crops and three grading votes
per answer. Those references and grades are never sent to the solver. The batch
coordinator schedules up to four jobs, bounded solver retries, and continuous
retries for unresolved grades. Saved substantive grades are preserved.

Model requests have no application output-token cap or socket timeout. Provider
limits still apply. Shared request pacing spaces starts by at least 6.5 seconds
and handles HTTP 429 cooldowns. Python executions have separate resource limits;
see the [app guide](eth_agent_harness/README.md#python-in-the-existing-exam-pipeline).

The UI and extractor run independently. Refresh the exam list after creating a
new extraction; opening the app does not run Paddle or inspect source PDFs.
Paddle extraction retains available diagram crops by default; `--omit-images`
requests text only. Review OCR quality and diagram associations locally before
treating the result as an accuracy measurement.

For synthetic development without discovering real extracted exams:

```bash
uv run --locked --no-env-file --directory eth_agent_harness python -m eth_harness ui --demo-only
```

For another local Markdown extraction directory, add
`--extractor-output /absolute/path/to/extracted-markdown` to the normal UI
command. The override changes the catalog location, not the Python environment.

## Use the PDF extractor

From the repository root, replace the example path with the PDF you choose:

```bash
uv run --locked --no-env-file python pdf_text_extractor/extract_paddle.py path/to/exam.pdf
```

This uses the same root environment and writes local extractor output. Separate
`pdf_text_extractor/.venv` and `.venv-paddle` environments are unnecessary; use
the root `pyproject.toml` and `uv.lock` rather than a component requirements file.
Avoid inline script dependencies that select a separate environment.
Extractor model weights are downloaded
when the extractor needs them; `uv.lock` pins packages, not model revisions.

## Run synthetic tests

From the repository root:

```bash
uv run --locked --no-env-file --directory eth_agent_harness python -m unittest discover -s tests -q
```

This suite uses synthetic fixtures. They do not need API keys or private exams.
Do not open `.env`, `pdf_text_extractor/exams/`, or `pdf_text_extractor/output/`
to troubleshoot environment installation.

The default Paddle dependency group targets local CPU inference, including Apple
Silicon; it does not use the Mac GPU. A separate `gpu` dependency group supports
the documented NVIDIA setup on Linux/Windows. See the
[GPU guide](pdf_text_extractor/README_GPU.md) before switching groups, and do not
change the active environment while jobs are running.

The legacy `command_line_scoring/` toolkit is retained as a separate reference
and optional CLI tool. It has its own requirements and is not installed or
invoked by ETH Exam Lab.

References: [uv workspaces](https://docs.astral.sh/uv/concepts/projects/workspaces/)
and [PaddleOCR Apple Silicon setup](https://www.paddleocr.ai/v3.6.0/en/version3.x/pipeline_usage/PaddleOCR-VL-Apple-Silicon.html).
