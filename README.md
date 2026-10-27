# Data Science Lab — Project 21

Evaluate Swiss AI models on ETH D-MAVT exams: extract PDFs to Markdown, send a
whole exam to a baseline model, and review each problem or subpart. Optional
model assessment supports a rubric, a solution, or neither; manual grades stay
separate. The UI saves model runs, answers, and grading history. **Harness development is
a placeholder; no model training is required.**

## Quick start

Run from the repository root. Both programs share one **uv** environment:

```bash
uv sync --locked
uv run --locked --no-env-file --directory eth_agent_harness python -m eth_harness init
```

Edit `eth_agent_harness/.env` locally with your Swiss AI key and model ID.

Extract a PDF separately:

```bash
uv run --locked --no-env-file python pdf_text_extractor/extract_paddle.py path/to/exam.pdf
```

Optional `--structure --exam-id mechanics_2025` adds a Swiss AI step that separates
questions and any supplied solutions or rubrics into reviewable JSON files.
See the [structuring guide](pdf_text_extractor/README.md#optional-structured-exam-bundle).
The current UI continues to read flat Markdown; it does not import these bundles.

Start the UI:

```bash
uv run --locked --no-env-file --directory eth_agent_harness python -m eth_harness ui
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/), select an extracted exam, choose a
model, and run the baseline. Review answers, assign marks, then finalize the
exam score. Refresh the exam list after new extractions. Figures are omitted
from the extracted text.

Solver and grader requests have no app-set output-token cap. Swiss AI's default
allowance and model limits still apply.

For grading assistance, open **Model assessment** on a saved run, select answers,
and optionally add a rubric or solution. Choose a grader model (or configure
`SWISSAI_GRADER_MODEL` locally). Only rubrics produce proposed marks; all model
assessments need human review. **Use proposed marks** fills a manual draft.

Keep keys, exams, outputs, and results local and Git-ignored. Never commit or
share them, and keep solutions out of solver inputs.

See the [app guide](eth_agent_harness/README.md) or [environment setup](UV_SETUP.md)
for settings, synthetic tests, and troubleshooting.
