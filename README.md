# Data Science Lab — Project 21

Evaluate Swiss AI models on ETH D-MAVT exams: extract PDFs to Markdown, send a
whole exam to a baseline model, and manually grade each problem or subpart.
The UI saves model runs, answers, and grading history. **Harness development is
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

Start the UI:

```bash
uv run --locked --no-env-file --directory eth_agent_harness python -m eth_harness ui
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/), select an extracted exam, choose a
model, and run the baseline. Review answers, assign marks, then finalize the
exam score. Refresh the exam list after new extractions. Figures are omitted
from the extracted text.

Keep keys, exams, outputs, and results local and Git-ignored. Never commit or
share them, and keep solutions out of solver inputs.

See the [app guide](eth_agent_harness/README.md) or [environment setup](UV_SETUP.md)
for settings, synthetic tests, and troubleshooting.
