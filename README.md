# Data Science Lab — Project 21

Evaluate Swiss AI models on ETH D-MAVT exams: extract PDFs, solve each question
in a separate baseline request, then grade its answers with a rubric, a solution, or
neither. Structured exams get a provisional model score; human review is
optional. Runs, answers, and grading history stay local. **Harness development
is a placeholder; no model training is required.**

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

Add `--structure --exam-id mechanics_2025` for a Swiss AI step that separates
questions and any supplied solutions or rubrics into JSON files.
See the [structuring guide](pdf_text_extractor/README.md#optional-structured-exam-bundle).
The UI discovers Markdown files and `output/<bundle>/questions.json` automatically.

Start the UI:

```bash
uv run --locked --no-env-file --directory eth_agent_harness python -m eth_harness ui
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/), select an exam, choose a model, and
run the baseline. Structured exams use the existing question inventory; Markdown
inputs first receive a question-structuring pass. Each solver request contains
only its question, MCQ choices, relevant shared context and linked diagram images.
Choose vision-capable solver and grader models for exams with diagrams.
Then choose a grader and press **Grade exam** to see the model
score and per-question results. **Human review** opens an optional manual draft.
Grading uses three separate calls to the selected grader with a two-of-three
majority. **Test custom answers** lets you try wrong answers without changing
the solver run or its grades; test results have their own labelled history.
Refresh the list after new extractions; the extractor runs separately. New
extractions retain diagram crops. Structured questions link images through their
`images` paths; Markdown-only inputs use the adjacent `.images.json` inventory
to assign diagrams during question preparation. Older outputs need re-extraction
to recover omitted figures. Saved runs and grades retain the exact image bytes.

Solver and grader requests have no app-set output-token cap. Swiss AI's default
allowance and model limits still apply.
Grading streams responses and closes each request as soon as its complete JSON
result passes validation. Solver requests keep their existing response format.

Configure `SWISSAI_GRADER_MODEL` locally or choose a grader in the UI. Available
solutions and rubrics load only for grading; the baseline receives questions
only. Recorded solver failures and unfinished requests leave the exam percentage
unavailable. Historical missing answers still count as zero. Older Markdown runs
without a matching question inventory support per-answer assessment only.

Keep keys, exams, outputs, and results local and Git-ignored. Never commit or
share them, and keep solutions out of solver inputs.

See the [app guide](eth_agent_harness/README.md) or [environment setup](UV_SETUP.md)
for settings, synthetic tests, and troubleshooting.
