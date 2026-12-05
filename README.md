# Data Science Lab — Project 21

Evaluate Swiss AI models on ETH D-MAVT exams: extract PDFs, solve each question
in a separate baseline request, then grade its answers with a rubric, a solution, or
neither. Structured exams get a provisional model score; human review is
optional. Runs, answers, and grading history stay local. Standard solving and
optional Qwen/DeepSeek Python solving are available; no model training is required.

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
Set its separate `SWISSAI_STRUCTURING_MODEL` locally or pass `--structure-model`;
structuring does not use the solver's model setting.
See the [structuring guide](pdf_text_extractor/README.md#optional-structured-exam-bundle).
The UI discovers Markdown files and `output/<bundle>/questions.json` automatically.

To prepare course notes for retrieval, see [Extract a course summary for RAG](pdf_text_extractor/README.md#extract-a-course-summary-for-rag).
For a Markdown exam, select a JSONL file under **Course context (RAG)** to
add locally ranked course passages to each prepared question. The same option
is available in the [local CLI](eth_agent_harness/README.md#course-context-rag).

Start the UI:

```bash
uv run --locked --no-env-file --directory eth_agent_harness python -m eth_harness ui
```

To test **original PDF pages without extraction**, open **PDF pages** in the UI.
The PDF folder defaults to `exams/` in this project; change it if needed, then choose the exam and optional
solution document. Define one page group per problem (for example exam pages `2-4` and
solution pages `5-6`), preview it, and save the groups. **Run page groups** sends
each group in a fresh vision request, automatically running up to four at once.
Each completed group is saved with separate answers for its subparts.
Solution pages go **only to the grader**. No OCR or extractor output is
required. Choose vision-capable solver and grader models. Page groups are saved
locally for later models; smaller groups reduce input size but cannot guarantee
that a provider request will avoid timing out. Requests have no local socket timeout
or response-size cap. HTTP 429 cooldowns are handled by the shared request gate;
non-429 failures follow the selected run or batch retry policy.

Numbered Markdown runs with a matching official solution PDF
use **one preparation request per exam**. The structuring model sees the
question labels and source material, compact images of all solution pages and
any solution boundaries Python could identify from printed headings. Those
boundaries stay fixed. The model supplies the other crop coordinates, printed
points and scoring instructions by subquestion ID. Python locates rules on
separate pages by matching the quoted instructions to the PDF text where
possible. It crops the original pages and attaches each rule only to the
labels it covers. The structuring model sees no solver answers.
Python saves the crops with the points. A matching cached result needs **zero preparation requests**.
The three grading votes per question are separate. Check the crop boundaries
and point evidence when accuracy matters. Valid coordinates and IDs alone do
not establish that the content is correct.

Older runs, manually attached pages and runs without automatic solution PDF
matching keep the existing grader pass to read printed marks by problem.
Explicit maxima become numeric grading criteria. Supplied rubrics are preserved. If no official
points are known, provisional equal weighting is available. Partially known point
allocations keep scores incomplete, and conflicting allocations make them unavailable.
A problem total is never copied to every subpart. Reading details and warnings are saved with
the assessment. Start a new assessment to use this on an older run or after
attaching solution pages. Existing assessments and retries keep their frozen materials.

Optionally preload that folder with `ui --pdf-folder /absolute/path/to/pdfs`.

You can also add solutions after solving: open a saved run's **Solution PDF pages**,
choose a PDF from the local exam folder, assign pages to each problem and save.
Start a new assessment to use those pages. The solver is not rerun; existing
assessments and their retries keep their original grading materials.

Open [127.0.0.1:8765](http://127.0.0.1:8765/), select an exam, choose a model, and
run the baseline. Structured exams use the existing question inventory. For raw
Markdown, `SWISSAI_STRUCTURING_MODEL` identifies numbered questions and their
shared givens and dependencies. **Send 1.1, 1.2 and 1.3 separately; keep the
lettered parts of 1.1 together in one request.** Questions without that numbered
level stay together as one problem. Up to four independent questions run
concurrently. Related questions wait for the earlier solver answers they need,
including all lettered answers from each prerequisite. Shared context and diagrams
are included; official solutions, rubrics and grades stay out of solver inputs.
Unchanged Markdown reuses its boundary split and compatible question plan across
models. Every model run produces fresh answers. **Numbered subquestion responses**
shows each saved request and its outcomes; answers and grades remain separate by
lettered part. Requests share the 10/minute queue. Historical whole-problem and
individual-subquestion runs retain their saved grouping and retry behavior.
The UI describes the running server's mode; restart it to use the new grouping.
New Markdown runs let the solver answer in ordinary text. A separate Qwen formatter
then maps that text to the planned answer parts for grading. It selects original
text ranges; it cannot rewrite calculations or fill missing answers. The original
response and formatting result are saved separately. **Retry formatting** reuses
the saved solver response. Set `SWISSAI_FORMATTER_MODEL` to override the default
`SwissAI-Research/Qwen/Qwen3.8-27B`. Formatting shares the 10/minute queue and has
no app-set output-token cap. Existing runs keep their original response pipeline.
The boundary split preserves printed points and choices as source text. The shared
grading preparation reads those points and any printed allocations in official
solution materials; supplied rubrics and matched structured points are preserved.
Known parent totals are preserved; missing subpart allocations can leave a score
incomplete rather than silently replacing those totals with equal weights.
Choose vision-capable solver and grader models for exams with diagrams.
Then choose a grader and press **Grade exam** to see the model
score and per-question results. **Human review** opens an optional manual draft.
When the exam score is complete, **Use grader score as final** saves all its
per-question marks as the finalized total, labelled as an accepted grader score.
Earlier saved grades stay in history; this action makes no model request.
Grading runs up to four answers at once, each with three independent concurrent
calls to the selected grader and a two-of-three majority. All calls share the
10 requests/minute queue. **Test custom answers** lets you try wrong answers without changing
the solver run or its grades; test results have their own labelled history.
Refresh the list after new extractions; the extractor runs separately. New
extractions retain diagram crops. Structured questions link images through their
`images` paths; Markdown-only inputs use the adjacent `.images.json` inventory
to link diagrams to the saved problem chunks. Older outputs need re-extraction
to recover omitted figures. Saved runs and grades retain the exact image bytes.

Solver and grader requests have no app-set output-token cap, response-size cap or
socket timeout. Existing `SWISSAI_TIMEOUT_SECONDS` settings are ignored; no local
configuration edits are needed. Swiss AI's default allowance, context limits and
server timeouts still apply.
Extracted exam text, structured JSON and grading materials also have no local
text-length or file-size cap.
Grading streams responses and closes each request as soon as its complete JSON
result passes validation. Markdown solver answers are formatted separately before grading.
Use **Retry this subquestion and its parts**, **Retry this subquestion**, **Retry this question**, **Retry this problem**, **Retry this page group**, or **Retry this grade**
beside a failed result to repeat only that part. Retries reuse the original model
and saved inputs, preserve other results, and create a new history entry.
For a numbered Markdown question, the retry sends all its lettered parts together
and reruns dependent questions with fresh prerequisite answers. Independent
answers are preserved. Historical subquestion retries retain the same dependency behavior. For a blocked
part, retry its failed prerequisite. Saved plans are reused without preparation.
In **Model history**, delete one run or select several and choose **Delete selected**.
Confirmation removes their saved answers and grades; source exams stay untouched.
New grading failures show safe cause details for each vote, such as an API error,
timeout, incomplete stream or invalid response. Older saved failures cannot recover
details that were not recorded. These diagnostics do not fix provider/model failures.

For the same Markdown pipeline with calculations, choose **Qwen + Python** or
**DeepSeek + Python**. The solver receives an isolated persistent Python interpreter
with NumPy and SymPy; Qwen still formats its answer verbatim, and DeepSeek grades
against official problem-specific solution crops. New Python runs use streaming
and include tool instructions in the user message. Standard remains available
without Python. Batches schedule up to four jobs and retry failed solver questions
up to twice after the initial attempt. Unresolved grades retry continuously by
default, preserving substantive grades. See the
[Python pipeline guide](eth_agent_harness/README.md#python-in-the-existing-exam-pipeline)
for call counters, execution limits, and saved-run compatibility.

Configure `SWISSAI_GRADER_MODEL` locally or choose a grader in the UI. Available
solutions and rubrics load only for grading; the baseline receives questions
only. Recorded solver failures and unfinished requests leave the exam percentage
unavailable. Historical missing answers still count as zero. Older Markdown runs
without a matching question inventory support per-answer assessment only.

Keep keys, exams, outputs, and results local and Git-ignored. Never commit or
share them, and keep solutions out of solver inputs.

Start up to four exam or grading runs at once. Each PDF run solves up to four
page groups simultaneously; each assessment grades up to four answers, with
three concurrent votes per answer. All live model requests share a rolling limit of
10 starts per minute; extra requests wait automatically. Progress is tracked
separately, and background completions preserve the exam and drafts you are viewing.

See the [app guide](eth_agent_harness/README.md) or [environment setup](UV_SETUP.md)
for settings, synthetic tests, and troubleshooting.
