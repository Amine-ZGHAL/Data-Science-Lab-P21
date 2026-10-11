# One Python environment

Use the repository's `uv` workspace for the baseline app and PDF extractor.
Both use Python 3.13.12 and the same root `.venv`. The root `pyproject.toml`
declares dependencies, `.python-version` selects Python, and `uv.lock` records
the resolved versions. The baseline package is installed in editable mode, so
source changes take effect without a separate installation.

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

## Start the baseline app

```bash
uv run --locked --no-env-file --directory eth_agent_harness python -m eth_harness ui
```

Open <http://127.0.0.1:8765/>. The working directory keeps the app's local
configuration, private inputs, and saved results under `eth_agent_harness/`.
`--no-env-file` prevents uv from loading dotenv files; the app itself loads its
existing `.env` only for an explicitly requested API action. Harness features
remain placeholders.

## Use the PDF extractor

From the repository root, replace the example path with the PDF you choose:

```bash
uv run --locked --no-env-file python pdf_text_extractor/extract_paddle.py path/to/exam.pdf
```

This uses the same root environment. The extractor still writes its normal
local output and retains its existing behavior. Its old `.venv` or
`.venv-paddle` folders are preserved but are not used by this command. Avoid
passing their Python executables or adding inline script dependencies, because
those can select a separate environment. Extractor model weights are downloaded
when the extractor needs them; `uv.lock` pins packages, not model revisions.

## Run the baseline synthetic tests

From the repository root:

```bash
uv run --locked --no-env-file --directory eth_agent_harness python -m unittest discover -s tests -q
```

This suite uses synthetic fixtures. They do not need API keys or private exams.
Do not open `.env`, `pdf_text_extractor/exams/`, or `pdf_text_extractor/output/`
to troubleshoot environment installation.

The supplied Paddle configuration targets local CPU inference, including Apple
Silicon. It does not configure CUDA or Mac GPU inference. The legacy
`command_line_scoring/` toolkit has its own requirements and is not installed
or invoked by this baseline app.

References: [uv workspaces](https://docs.astral.sh/uv/concepts/projects/workspaces/)
and [PaddleOCR Apple Silicon setup](https://www.paddleocr.ai/v3.6.0/en/version3.x/pipeline_usage/PaddleOCR-VL-Apple-Silicon.html).
