# ETH exam evaluation

Measure model accuracy on D-MAVT exams with Standard solving or an optional
Python calculation tool, using individual runs or exam/model comparison batches.
No model training is needed. In the browser, raw Markdown sends numbered questions
such as 1.1, 1.2 and 1.3 separately, keeping 1.1(a), (b), (c) together. Up to four
independent questions run at once; dependent questions receive the earlier solver
answers they need. Each request includes shared givens and the problem's diagrams. Structured exams keep
their existing separate question/subpart requests. Both use text and linked
diagrams and no app-set output-token ceiling. The standard solver has no tools;
the optional Qwen + Python or DeepSeek + Python solver adds isolated calculations to the Markdown flow.
Answers are displayed by problem/subpart. Structured exams get a provisional
model score, with optional human review kept separate.

Solver and grader requests omit `max_tokens` by default. The service selects its
default allowance and still enforces its output and context limits; omitting
the field does not mean unlimited generation. There are no token-budget controls
in the UI. Standard model requests and model listing have no local socket timeout or
response-size cap. The provider can still close or reject a request.
Extracted questions, choices, context, solutions and rubric text have no local
length cap. Extractor documents and grading materials are read without byte caps.

The browser and exam batches support opt-in **Qwen + Python** and **DeepSeek + Python** solvers in the
same pipeline (see below). Existing runs keep their original configuration. The old
calculator prototype modes, `--mode harness` and `--mode both`, remain disabled;
historical results stay readable. These legacy modes are separate from the active
Python pipelines and batch comparisons. No Python accuracy improvement has been established.

The app now lives in `Data-Science-Lab-P21/eth_agent_harness/`. It shares the
repository-root uv environment and lockfile with the PDF extractor. See
[shared environment setup](../UV_SETUP.md). Existing local inputs, results, and
configuration remain in this folder.

## Python in the existing exam pipeline

Select **Qwen + Python** or **DeepSeek + Python** in the browser's solver selector for a Markdown exam.
The pipeline remains:

**Existing input split → selected solver with optional Python →
DeepSeek majority grader with official solution crops.**

Numbered questions such as 1.1 and 1.2 still run separately; nested lettered parts
stay together. Shared givens, diagrams, declared dependencies and reuse of earlier
related answers follow the saved plan. The solver can run a calculation and
use its output before giving its free-form answer. Three independent DeepSeek votes
each assess the complete response and score every planned label separately. Official solutions are
available only for grading preparation and grading. Python is available only to the solver.

### Shared diagram descriptions

New numbered-question plans use `markdown-numbered-groups-diagrams-v5`.
When a single worked solution starts with a bare solution label, a bold heading
such as `**Question 18**` can mark the start of the next question if its number
and position agree with the saved first split. Older plans keep their original
boundary rules.
The app identifies extractor `Figure description` blocks and saves their exact
text with stable IDs, source line ranges and source pages. Each numbered
subquestion automatically inherits its parent problem’s figures, including
later figures and those in shared context. A shared range’s `applies_to`
lists the exact problem labels it covers. An empty list covers all problems.
Without numbered subquestions, the whole parent stays together in one request.

Only an explicit restriction validated against the source can limit a figure
to particular subquestions of a parent. Each saved `figure_exceptions` entry
records the figure line, parent ID, subquestion labels and evidence line.
The app derives each question’s `diagram_refs` independently of `depends_on`,
which identifies required earlier solver answers.

Each referenced description appears once in the input to every solver candidate,
the selection judge when enabled, and the grading context. The saved text is not
summarized or rewritten. Python remains a solver tool and Qwen still selects
verbatim answer spans; official solution descriptions are excluded from solver
context and official solution crops remain grader-only.

Before planning, a deterministic source pass separates structurally identified
solution and answer-key sections from question material. It excludes the whole
section, including prose and linked images, while preserving original source
line positions. Questions, shared givens, dependencies, candidate inputs, judge
inputs and grading question context all use the same filtered source. Explicit
solution exclusions do not themselves block a run. Ordinary prose mentioning
an answer or solution does not automatically exclude later figures; quoted
headings keep their own scope.

Coverage is checked before any solver request. Descriptions entirely outside
the selected problem and shared context ranges appear in
`diagram_coverage.outside_refs`. They are omitted from solver inputs and do
not block solving. Unmapped or ambiguous question
descriptions block solving and stay visible for review. Uncertain question/solution
boundaries or exclusions that remove a whole question also require review;
the app does not guess, silently drop questions or repeatedly ask the planner
to repair a deterministic source issue. In **Numbered subquestion
responses**, **Shared diagram context** shows coverage, validated restrictions
and source lines for descriptions outside the selected ranges. Each question's
**Attached diagram descriptions** shows its exact text and source location.
Correct the extraction or mapping and start a new run when coverage is blocked.
Source-boundary, diagram-mapping and unavailable-image failures have distinct
diagnostics. The Python status command exposes only their fixed categories and
aggregate counts, not source text or file locations.
The mapping can still be semantically wrong even when coverage is complete;
inspect the attached descriptions when a question appears to lack context.

The new preparation policy has a separate cache identity. Existing saved plans,
answers, candidates, grading history and retries retain their original inputs;
they are not silently upgraded. Running jobs keep their loaded code until a later
idle server restart.

New Markdown runs use `solver_input_policy: compact-v2`: shorter input packaging
plus instructions for concise, complete worked answers. Solvers use one direct
method unless multiple methods are requested, retain essential derivations/proofs,
assumptions, units and final results,
and avoid restating questions, narrating plans, repeating checks or adding recaps.
Python solvers combine related computations when practical, print only relevant
results, and avoid copying tool transcripts into the answer. This is a prompt
preference, not a hard output-token or word limit; actual output savings depend on
the model and question. Reasoning effort, model choices and grading are unchanged.

Both compact versions retain the `compact-v1` input packaging:
compact JSON, no empty optional context fields, and no repeated internal answer
metadata. Full question text, shared givens, prerequisite questions and answers,
answer labels and diagrams are preserved. Python feedback keeps outputs, errors,
status and truncation flags while omitting elapsed time and repeated instructions;
the full code/result history and persistent session remain available. This does
not add truncation, summarization, output-token limits or extra model calls.
The policy is frozen when a batch is created and inherited by retries. Existing
legacy and `compact-v1` runs, including queued entries and saved candidates,
retain their original prompt format and instructions.
A running server loads this change only after its next restart; do not interrupt
active work to apply it.

The solver is either `SwissAI-Research/Qwen/Qwen3.8-27B` or
`RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017`. The grader stays
`RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017`, with the existing three-vote grading
flow and point accounting. Individual browser runs retain the **Grade exam**
action; comparison batches schedule grading automatically. Python mode rejects
structured JSON/PDF solving, a model that does not match the selected pipeline, a different grader, and reference-free
grading instead of silently changing pipelines.

### Plan and verify

For a new Markdown run, choose **Plan + verify (PLE)** under
**Answer strategy**, or add `--plan-verify` to `exam-run` on the command line.
For a batch, set `"plan_verify": "ple-plan-verify-v1"` in the launch request.
Leave it out for the existing default. Three-candidate selection is a separate
strategy. Standard runs have no Python access. Select Qwen or DeepSeek with
Python (`--solver qwen_python` or `--solver deepseek_python` on the command
line) to offer the local calculation tool to every role.

This adapts [Google Research's PLE plan-verify starter](https://github.com/google-research/ple/tree/main/sample_submissions/plan-verify)
to worked exam answers. It uses the selected solver model for every role.
The solution planner runs **after** input preparation, once per numbered
question with all its nested parts. It proposes a method and checks.
The worker writes a complete answer. A fresh verifier sees the task, plan
and current answer, without the earlier drafts, critiques or hidden reasoning.
It returns `PASS` or numbered issues. The worker receives those issues in
its existing conversation and supplies a full replacement answer.

There are at most two reviews and two revisions. A pass takes three calls
on the first review or five on the second. A second revision takes six
calls and is marked **unverified** because no third review follows.
These counts exclude Python follow-up turns, retries and grading. An empty, truncated or malformed
review never counts as a pass. Successful stages are saved for recovery.
The usual request pacing and retry policy apply. No deadline, shell, file
access or new provider is added. Only the final worker answer reaches the
existing grader. A verifier pass is a self-check.

In Python mode each role independently decides whether to run calculations
with the existing isolated tool, including NumPy and SymPy. Tool instructions
are in the user message. Model replies stream. Each stage opens a session
only on its first Python call. Variables persist within that stage. Every
review, revision or retry starts fresh. Worker revisions retain prior written
answers and reviewer issues. Tool transcripts stay within their stage.
The configured limits apply per stage attempt (defaults of 8 model turns
and 6 Python calls). The existing local execution limits still apply.
Results distinguish model and Python calls for planning, solving, reviewing
and revising. Failed stages resume without repeating completed stages.

### Three solvers and a selection judge

Choose **Three solvers + judge** under **Answer strategy** for a new Markdown
run. This works with Standard solving and either Python mode. Each numbered
subquestion group launches three independent candidates concurrently on the
selected solver model, using the same question, diagrams and declared prerequisite answers.
Nested lettered parts stay together. Candidate sampling temperature is 0.7;
each Python candidate has its own session and its own saved call limits.
The shared request gate still spaces request starts by at least 6.5 seconds;
concurrent candidates can overlap without sending a burst. Independent question
groups retain their existing concurrency setting.

With two or three complete candidates, the same solver model acts as a selection
judge, at temperature 0. It sees the question and only the successful candidates,
using their original IDs, never official solutions,
rubrics or grades. It groups equivalent final answers and selects the strongest
reasoning within the agreeing majority. If all three differ, it selects the most
coherent solution. Its response contains only candidate IDs and agreement
groups. The harness validates that selection and copies the chosen solver text
unchanged for the grader. If exactly one candidate
succeeds, its text is retained unchanged without a judge call. If none succeed,
the question remains eligible for its configured retry policy.

Each completed candidate is saved as it finishes, even if an earlier-numbered
candidate is still running. Candidate IDs and the judge's input order remain
stable. A new question waits for the three candidate attempts to finish before
selecting among their successful results. A continuation with any saved successful
candidate performs selection immediately, without retrying failed or unattempted
candidate slots. Only a continuation with no usable candidate requests new solver
work. A failed judge can be retried using the same saved candidates. A legacy formatting retry reuses the selected
answer. Candidate and selection calls are reported separately and share the
existing request pacing. Existing runs retain their original strategy and saved
work. A running server keeps its loaded implementation until an idle restart;
changing the code does not restart or change an active batch.

For a campaign already using `until_solved_except_504`, repeating the existing
solver-retry-policy transition safely rechecks terminal entries for newly eligible
saved-candidate selection. It preserves counters, references and completed grades,
and does not duplicate queued or active work. An unused candidate's HTTP 504 does
not block selecting another saved successful answer; an unresolved judge or
legacy formatter HTTP 504 remains excluded by that policy.

### Stop or restart one active question

The active-job panel and **Batch results → Active questions** provide **Stop**
and **Restart** for each active Markdown solver question and grading
answer. Stop cancels that question's unfinished model requests; other questions
continue. Restart also works directly on a running question, first stopping its
calls and then continuing from saved work. If any candidate has been saved,
Restart cancels the remaining candidate calls and selects from those saved
successes; it does not resend the unfinished candidates. With no saved candidate,
Restart resumes unfinished requests. Completed solver candidates,
selected answers, Python state and completed grading votes are retained.

Replacement requests start only after the cancelled transports have exited and
still use the shared request queue. No timeout is added. A connection still in
DNS/TLS setup may show **Stopping…** until that setup returns; the cancelled
request is then prevented from sending. Closing the connection cannot guarantee
that the provider immediately stops its remote generation. A local Python step
already executing finishes once before the next pause boundary.

Active questions show each network request's phase, elapsed time and last received
activity. These are observations, not an automatic stall verdict or time limit.
Calls that never return require explicit Stop/Restart; returned failures follow
the configured automatic retry policy.

For `until_solved_except_504` campaigns, failed whole-problem splitting and
subquestion planning now retry with persisted backoff before any solver answer
exists. Recovery uses a new child of the saved preparation, retains the original
source/settings and reuses a valid coarse split. Confirmed HTTP 504 and invalid
local diagrams remain attention states. Preparation retries never rerun successful
answers. Under `until_graded`, transient or invalid official-solution mapping
responses retry preparation of the same saved solver run, before any assessment
exists; saved grades and official references are never replaced by a fresh pass.

These are live-server controls: stopped questions keep their job slot and wait
for an explicit Restart. They do not launch a new run, reset saved attempt counts,
change automatic retry limits or regrade completed work. Manual restart counts
shown next to a question are runtime recovery counts, not new logical solver or
grading attempts; they are not added to saved attempt history. Controls disappear
when that phase finishes and are not restored after a server restart. Existing
interrupted-run recovery remains the mechanism after a server disconnect.

`GET /api/status` advertises `can_control_questions` and includes content-free
`question_controls` metadata for active jobs; `GET /api/jobs/<id>` includes the
same metadata. Authenticated `POST /api/question-control` accepts exactly
`job_id`, `control_id`, `action` (`stop` or `restart`) and the current `revision`.
Replayed or stale revisions are rejected. After an unknown response, refresh
metadata instead of automatically repeating the action. Servers already running
must be restarted **when idle** to load this feature; do not interrupt a batch to
activate it.

### Selection API configuration

The optional `answer_selection` object is accepted by the exam-run and batch
APIs; omitting it retains one-solver behavior:

```json
{
  "policy": "three-solver-judge-v1",
  "candidate_count": 3,
  "judge_policy": "same_as_solver",
  "candidate_temperature": 0.7
}
```

An authenticated batch creation request can opt in with
`"solver_pipeline": "qwen_python"` or `"solver_pipeline": "deepseek_python"`, and
`"python_settings": {"max_model_calls": 8, "max_python_calls": 6}`. Use only the matching
solver in `models`, DeepSeek in `grader_model`, and `"reference_policy": "solution_pdf"`.
New Python batches save the current v3 policy automatically; do not include a
`python_policy` field in the creation request. `"grading_retry_policy": "until_graded"`
is the default. Omitting the Python fields leaves the standard pipeline unchanged.

To keep retrying failed solving without an attempt cap, set
`"solver_retry_policy": "until_solved_except_504"` when creating a batch. Existing
batches and creation requests that omit this field retain the bounded policy.
This opt-in requires `"reference_policy": "solution_pdf"`.
The continuous policy retries failed solver candidates, answer selection and
legacy formatting until a usable answer is saved, except when a currently unresolved
request has a confirmed HTTP 504 failure. Unknown failure causes remain eligible;
a recovered historical 504 does not block otherwise eligible unfinished work.
Successful answers and candidate slots are preserved, and legacy formatter retries reuse
the saved solver output. If interruption left a validated selected answer before
formatting started, the same policy resumes formatting from that exact answer;
it does not regenerate candidates or repeat the judge. Retries use persisted backoff and the shared request gate;
attempt counters and histories are never reset.

To cap solver retries per question on a specific batch, send an authenticated
`POST /api/exam-batches-solver-retry-limit` with
`{"batch_id":"batch_<id>","solver_retry_limit":4}`. The initial attempt plus
four retries allows five total attempts per question. Previously recorded
attempts count toward the limit. Grading follows its own retry policy.

To allow two additional solver retries per question from the time of the request,
send `{"batch_id":"batch_<id>","solver_retry_limit":2,"from_now":true}` to the
same endpoint. A retry already in flight can finish before the two new retries.
A question that has never run gets its initial attempt and up to two retries.
Repeating this request keeps the original starting counts.

For an existing batch, authenticate the idempotent
`POST /api/exam-batches-solver-retry-policy` transition with
`{"batch_id":"batch_<id>","solver_retry_policy":"until_solved_except_504"}`.
Read the saved policy before repeating an uncertain request. Current jobs keep
running, and solver retries and unresolved grading take turns using the existing
official assessment and frozen references. Only newly available or changed
answers receive new grading. This does not change another batch's policy or
remove the Python tool budget within an individual solving attempt. Missing
inputs, invalid checkpoints or unsafe dependency continuations still require
attention; successful work is never repeated to get past them.

The default limits are **8 model turns and 6 Python executions per numbered
question group**. Live jobs display model turns, actual HTTP attempts, Python
calls and Python failures. Finished group checkpoints persist these counts with
the run; an abrupt process kill can lose counts for an unfinished group. These
solver counters exclude splitting, formatting and grading requests, which remain
in the existing pipeline accounting. HTTP attempts include HTTP 429 resends, so
they can exceed model turns. Shared request pacing and cooldown remain in force.
Browser and batch Python solving use the standard solver transport defaults,
including no local socket timeout; Python calculations retain their execution limit.
Batch summaries accumulate new calls across retries while excluding copied work;
a saved run's counters describe its current group results.

For saved exam runs,
`uv run --locked --no-env-file python -m eth_harness exam-python-status --run-id run_<id>`
prints only aggregate solver failure categories, formatter/missing-answer group
counts and Python/model call counters; it neither reads credentials nor starts
or retries work. Current unresolved candidate failures are reported separately
from historical attempt totals, which can include failures already recovered.

Retries retain the selected pipeline, limits and saved question plan. A
formatter-only retry reuses the saved solver answer. Successful answers and grades
retain the existing retry and recovery rules. This option does not automatically
rerun older comparisons or demonstrate an accuracy improvement.

Each new Python solving attempt uses one persistent, isolated interpreter:
imports, variables, functions and intermediate calculations survive successive
tool calls. The solver receives each execution result before continuing its work. A
numbered question group owns its session; concurrent groups, different exams and
new retries never share Python state. Sessions close when the attempt finishes
or fails. The interpreter pauses between calls while retaining its memory. Only
the existing declared related answers pass between groups.

New Python runs record `qwen-python-persistent-v3`: the solver receives Python
instructions in its initial user message and uses streamed inference. The exam
system instructions stay the same as Standard solving. If a solver stream closes
early, the harness keeps the visible answer text already received. It records
`stream_interrupted` when the model's normal stop signal was missing, so a saved
answer can end mid-sentence. Reasoning alone cannot supply an answer. Python
requests must still be complete, and each verifier response must pass its normal
checks. If a solver stream stays open, **Use received answer** in the question
controls ends that individual call using the answer text received so far. It
appears once eligible answer text is available.
Saved `qwen-python-v1` and `qwen-python-persistent-v2` runs remain readable and keep
their original nonstreaming prompts when retried: v1 starts fresh Python processes,
and v2 retains its persistent interpreter. No saved answers, scores or attempt
counts are rewritten by this change. Standard solving
remains available without Python. Both modes use the same numbered split and
full-response grading. This implements the persistent Python
feedback loop used by notebook-style solvers, not parallel solution voting.

The isolated Python environment supports the standard library, NumPy and SymPy,
as described below. Isolation is checked before loading credentials or starting
model work.

### Standalone JSONL utility

The separate `python-run` utility uses `SwissAI-Research/Qwen/Qwen3.8-27B` as the solver,
regardless of the baseline solver or formatter setting. Qwen can request Python
calculations, see their output and continue its answer. It can also finish without
Python when it is unnecessary. The final answer remains free-form: the app copies
it into the saved answer field without another model formatting request. Reference
answers and rubrics are loaded only by a later, separate grading action.

This lower-level utility is CLI-only and does not appear in **Batch results**. It uses
the existing private question JSONL format, one row per independently solved
question group: `id`, `question`, optional `images` and `split`. Put 1.1(a–d) in
one row and 1.2 in another, including the necessary givens in each. It does not
automatically split exams or carry answers between rows. Do not put official
solutions or grading material in this file. Files must be inside `private/`.

From `eth_agent_harness/`, launch a new named run:

```sh
uv run --locked --no-env-file python -m eth_harness python-run \
  --questions private/questions.jsonl --name qwen-python-01 --split all
```

The default limits are **8 logical Qwen turns and 6 Python executions per row**.
Change them with `--max-model-calls` and `--max-python-calls`. Failed calls consume
these limits. A final tool request with no model turn left is not executed, and
exhausting a limit leaves an explicit failed answer. `--budget` optionally caps
output tokens **per model turn**, not across the run. Image inputs require
`--vision` after confirming that the selected Qwen endpoint supports them.

Inspect the saved counters from another terminal, without reading any answers:

```sh
uv run --locked --no-env-file python -m eth_harness python-status --name qwen-python-01
```

`results/<name>/python-monitor.json` is atomically updated before and after calls.
It records per-question and total model turns, actual HTTP attempts, Python
executions/failures, token usage, stage and elapsed time. HTTP attempts include
connection failures and HTTP 429 resends; a logical turn may therefore involve
several HTTP attempts. Unknown token usage remains `null`. Elapsed time includes
queueing and tool execution. No prompts, code, tool output or answers appear in
this monitor. The monitor is a saved checkpoint, not a liveness detector: a hard
process kill may leave its last recorded status as running.

The pipeline keeps the existing shared 6.5-second request spacing and HTTP 429
cooldown. Model requests have no application-imposed connection or response socket
timeout, matching the browser and batch pipeline. HTTP 429 retries are not capped
by the eight logical-turn limit. Completed answers are saved as
each row finishes. Interruptions retain those answers and recorded counters; a
run name cannot be overwritten, and unfinished work is not automatically resent.

Python is isolated using macOS `sandbox-exec`, with one process per solving
attempt, a clean environment, no network, no host exam/credential files, no file
writes and no child processes. It supports the **Python standard library, NumPy
and SymPy**, plus mpmath as SymPy's numerical dependency. These libraries are
installed through the shared lockfile and narrowly allowed inside the sandbox;
other site packages and package installation are unavailable. The solver prompt
lists the available libraries and explains that imports and definitions persist.
Both `print(...)` and a final non-`None` expression can display a result.
Ordinary Python errors preserve any state established before the error. A timeout,
process exit or resource failure closes the session and reports that state was
lost; code is never silently replayed to reconstruct it. The session is in memory,
so restarting the server does not preserve an unfinished Python namespace.
Default execution time is
10 seconds (`--python-timeout`, maximum 60), and returned output is capped at
16 KiB. File/descriptor limits are enforced; a 256 MiB memory watchdog is
polled rather than an instantaneous kernel memory cap. Isolation is checked
before credentials are loaded. Other platforms or unavailable isolation fail
closed; there is no unrestricted execution fallback. The synthetic preflight
is infrastructure setup, not a model-requested tool execution in the counters.

For a complete offline workflow check (scripted responses, **not model accuracy**):

```sh
uv run --locked --no-env-file python -m eth_harness python-demo --name python-offline-01
```

Finished runs can use the existing `evaluate --method rubric` command with their
original question file and separate references. Numeric grading is rejected
because this pipeline does not infer structured numeric values from prose.
The grader has no Python tool, and grading feedback never returns to the solver.

## Course context (RAG)

Create a course chunks JSONL file using the [course chunker](../pdf_text_extractor/README.md#split-the-markdown-into-searchable-passages)
and keep it under `eth_agent_harness/results/course_chunks/`. Use course
materials approved for the evaluation and exclude held-out exam questions,
official answers, rubrics, and grading feedback.

The chunker can build one JSONL from a course summary, cheatsheet, and formula
collection. Select that combined file to search all its passages in the same
run. Each attached passage identifies its original document and page range.

In the browser, select an extracted Markdown exam. Under **Test a model**,
choose a file in **Course context (RAG)** and run the solver. Refresh the exam
list after adding a new JSONL file. The picker works with Standard, Qwen or
DeepSeek with Python, and either answer strategy.

From the repository root, the same Markdown pipeline is available without
starting the browser UI:

```bash
uv run --locked --no-env-file python -m eth_harness exam-run \
  --exam example.llm.md --course-chunks course_summary.chunks.jsonl
```

Pass filenames with their extensions. Add `--model MODEL_ID` for a specific
Standard solver, `--solver qwen_python` or `--solver deepseek_python` for
Python, or `--three-solvers` to use three candidates and a selection judge.
This command runs live Swiss AI solving and saves a run for grading in the UI.

The solver reuses compatible cached Markdown splits and subquestion plans.
After preparation, local SQLite FTS5 shortlists course passages with weighted
BM25 using the question and the same filtered givens and shared context that
the solver receives. The final ranking favors matching terms from the question.
Mapped diagram descriptions are a secondary signal. Standalone figure passages
are eligible only for explicit diagram tasks, with at most one per question.
Up to three distinct excerpts with sufficient keyword evidence accompany the
question. A question with no useful match uses its usual solver input. Existing
course JSONL files still work. Retrieval makes no additional API
requests. Only the selected excerpts are sent with the solver question. The run
saves those excerpts so targeted retries can reuse them even if the JSONL file
changes. Grading follows the usual workflow.

## Browser interface

From this folder, start the local UI and open <http://127.0.0.1:8765> in your browser:

```sh
uv run --locked --no-env-file python -m eth_harness ui
```

The sidebar lists flat Markdown files and structured bundles at
`../pdf_text_extractor/output/<bundle>/questions.json`. Discovery is one level
deep. The extractor remains a separate program: the UI does not start extraction
or read source PDFs. Both programs use the shared repository uv environment.
Refresh the list after extracting or structuring an exam. To use another output
folder, start the UI with `--extractor-output /absolute/path/to/extracted-exams`.

For a session containing only invented examples and no live actions, use:

```sh
uv run --locked --no-env-file python -m eth_harness ui --demo-only
```

Demo-only mode uses a synthetic exam catalog and does not discover real extractor
outputs. Its scripted answers require no model, key or network access and do not
measure model quality.

In **Model history**, use a run's **Delete** button or select multiple runs and
choose **Delete selected**. Confirmation permanently removes the chosen answers,
manual marks and attached model assessments/custom-answer tests. Source PDFs,
extractor exports, page-group plans and other runs are preserved. Active runs
and runs currently being graded or retried cannot be deleted. Deleting a retry
parent does not remove its independently saved child runs.

For a real exam:

1. Select a structured exam or a Markdown extraction. Structured inputs contain
   the question inventory, shared context and MCQ choices. Default Markdown
   retains printed answers, so ensure it contains only solver-allowed material.
   New extractions retain diagram crops; older outputs need re-extraction to
   recover omitted figures. Extraction or diagram-association errors can affect results.
2. Select a model and start the baseline. **Raw Markdown sends one numbered
   subquestion per request: 1.1, 1.2 and 1.3 separately, with all lettered parts of
   1.1 together.** If a problem has no numbered question level, its parts stay
   together. The dedicated `SWISSAI_STRUCTURING_MODEL` first locates whole-problem
   boundaries, then plans the numbered questions, their answer labels, shared
   givens, dependencies and any explicit restrictions on inherited figures.
   Exact source chunks, linked diagrams and verbatim descriptions are saved.
   Description mappings include shared and later figures and are checked before
   solving; missing or ambiguous mappings remain visible for review.
   Unchanged Markdown reuses compatible splits and plans across models; older
   individual-subquestion plans are not reused for the new grouping. Every new
   run generates fresh solver answers, with no answers inherited from another
   model. Up to four independent questions run concurrently; dependent questions
   wait and receive all the saved answers from their required earlier questions.
   Official solutions, rubrics and grading feedback stay out of solver requests.
   The solver gives a free-text worked answer with natural part labels, without
   producing JSON. New runs use `full-response-v1`. The grader receives the
   unedited response once per vote with the planned labels and their rubrics
   and references. Each of three votes scores every label independently,
   including any relevant shared reasoning. The grader flags omissions and
   gives no credit for unsupported work. Majority decisions and points are
   recorded separately by label. A single multiple-choice question has one
   target regardless of the number of choices. Open **Numbered subquestion
   responses** to inspect requests, attached descriptions and their source
   locations, diagrams, dependencies and outcomes.
   Historical whole-problem and individual-subquestion runs retain their saved
   grouping and retries. The UI's new-run note reflects the running server's mode;
   restart it to use the new grouping. Structured JSON inputs keep their existing
   question/subpart inventory and sequential separate requests; they are not
   regrouped. Select a vision-capable solver for diagrams.
   New Markdown runs make no formatter request. Legacy runs keep their saved
   formatter and **Retry formatting** behavior. Direct PDF and structured JSON
   solving retain their existing response formats. Marking preparation, blind
   reference generation when needed, and retries can add requests beyond
   the three grading votes. A targeted retry only scores the requested labels.
   The boundary splitter preserves printed point values and MCQ choices as text.
   When matching an official solution PDF, one structuring request for the
   entire exam finds the solution regions and reads printed marks together.
   See [Official solution PDFs and printed points](#official-solution-pdfs-and-printed-points).
   Supplied rubrics and matched structured points are preserved.
3. Open a saved run to see its model, settings, answer parts, status, runtime and
   token usage and diagrams. Per-question progress and outcomes are saved after each request;
   one failure does not discard other answers. Previous outcomes and grades are
   grouped under their exam. Historical whole-exam runs remain readable.
4. Choose a grader model and press **Grade exam**. Available solutions and rubrics
   are loaded for grading, and the latest provisional exam score appears first.
   Use a vision-capable grader: every vote and blind reference-generation request
   receives the same question diagrams as the solver.
   Inspect each question's assessment and reasoning below it. Older Markdown runs
   without a matching structured inventory offer **Assess answers** instead.
5. Optionally open **Human review**. An untouched draft can start from the model
   score, including zero marks for unanswered questions. Edit marks or notes and
   save a separate manual version if useful. Finalizing that reviewed version
   requires confirming coverage; neither saving nor approval is needed to see
   the model score. There is no numerical checker in the UI.

Up to **four exam or grading jobs** can run at once. Start another exam or model
while the first is running; the progress panel tracks each job independently and
recovers active jobs after a refresh. Background results do not replace a different
exam or an edited draft. Each PDF or raw Markdown job uses up to four solver requests at once.
Each grading job assesses up to four questions at once, with three independent
votes running concurrently per question. Calls wait when the shared quota is full.
All live solver, formatter, structuring, grader and model-list requests share
**at most 10 request starts per rolling minute**, spaced **at least 6.5 seconds
apart** to avoid bursts. The CLI, extractor and UI instances using this checkout
share a timestamp-only schedule in ignored local storage, including across restarts.
An HTTP 429 pauses new requests across those processes and retries the rejected
request after the provider's `Retry-After` delay (or an increasing 60–300 second
fallback, whichever is longer). These rejected requests do not consume a solver
or grading retry attempt. Existing requests keep running; non-429 failures retain
their usual handling. Normal queueing and provider cooldowns have distinct UI
messages. Other applications using the key, provider token limits and provider
concurrency limits can still cause rejections.

Open **Batch results** in the sidebar to follow a saved exam/model comparison.
The page updates while a batch runs, then retains an exam-by-model score table,
coverage, failed parts, usage and links to each run for optional human review.
Scores are provisional automatic grades from the same configured grader, using
three votes per question. The mean includes only complete exam scores; incomplete
scores remain subtotals and failures are never silently counted as zero. Coverage
is shown alongside every mean. Batch records and results stay in ignored local
storage. The page supports Standard model comparisons and the optional Qwen or
DeepSeek Python pipelines, with their saved configuration shown separately.
New comparisons created through `/api/exam-batches` can set
`"reference_policy": "solution_pdf"` alongside `name`, `exam_ids`, `models` and
`grader_model`. This requires the matching official solution crops from the first
grading pass; missing references fail explicitly. Omitting the policy uses available
materials for Standard batches and official solution PDFs for Python batches.
Solver summaries record the execution mode,
grouping policy and any legacy formatter model so the pipeline can be checked without opening
exam answers.
By default, batch experiments retry a failed solver question at most **twice after
its initial attempt**. An explicit, selected solver-retry authorization can grant
an additional allowance; interruption recovery never resets recorded counts.
For a saved Qwen Python v3 run, the authenticated
`POST /api/exam-batches-solver-diagnostics` action also accepts an optional
`"model_override": "CSCS-Inference/Qwen/Qwen3.8-27B-FP8"` alongside its
`batch_id`, `item_id`, one-element `question_ids` list and durable `request_id`.
This grants one extra attempt only to the selected failed solver group, which
must have no affected descendants. The solver uses FP8 for that group. Historical
runs with a formatter also switch that formatter. Its saved child run records `question_model_overrides`, and
Results labels the mixed endpoints; the original base model is not relabelled.
If that FP8 attempt fails, an explicit new authorization with
`"model_override": "SwissAI-Research/Qwen/Qwen3.8-27B"` returns only that failed
group to the base endpoint. The child records this
return explicitly, retaining the FP8 ancestor and both request receipts.
Other answers, grades, frozen official references and attempt counts are
preserved. A recovered answer continues the original assessment rather than
regrading unchanged answers. Repeating the same request ID and selection does
not grant another attempt; changing the selection or endpoint under that ID is
rejected. This does not change the default solver or formatter for other runs.
New comparisons retry failed, unfinished or unassessable grades
**until a substantive grade is obtained**, without a grading-attempt cap.
A vote split reported as unassessable therefore triggers another three-vote pass. Valid grades,
including incorrect answers and substantive grades flagged for review, are kept.
Retries retain frozen answers and references, preserve attempt history, share the
request limiter and pause briefly between repeated attempts. New solving and
initial grading take priority so unresolved retries do not block the rest of a batch.
Existing comparisons keep their saved policy until explicitly enabled through
`POST /api/exam-batches-grading-retries` with `{"batch_id": "..."}`. Repeating
that action does not reset attempts or launch duplicate work. Missing solver
answers or incomplete point allocations can still leave an exam score incomplete;
grading retries do not fabricate either. Successful independent answers are
preserved. Numbered-question retries
replace every lettered answer in that question and refresh dependent questions.
Historical whole-problem and individual-subquestion retries keep their saved grouping. The latest saved attempt is
reported, with retry counts and links to earlier solver runs retained in history.
Retries share the same request-rate limit and do not change the solver's input
using grading feedback.

After an interrupted solver job, an explicit authenticated request to
`POST /api/exam-batches-solver-recovery` with `batch_id` and selected `item_ids`
adopts the uniquely matching saved checkpoint and resumes its unfinished questions.
Saved successful answers, frozen inputs and recorded attempt counts are retained.
Repeated recovery requests do not launch duplicates. An ambiguous or missing
checkpoint requires attention instead of starting the exam again.
Recovery resumes at saved question checkpoints, not inside an unfinished Python
conversation: an interrupted group starts a new isolated Python session.

Groups that never started can be continued through the authenticated
`/api/exam-batches-solver-missing` endpoint with `batch_id`, `item_id`,
`question_ids` and a durable `request_id`. This also accepts the exact empty
selection placeholder saved before the first candidate call, provided its
request counts, usage and outputs are empty. Saved candidate or judge attempts,
answers, completed grades and existing attempt counts are never replaced by
this action. The original official assessment supplies incremental grading for
newly returned answers.

After an interrupted grading job, an explicit request to the authenticated
`/api/exam-batches-retry-unfinished` endpoint with `batch_id` and selected
`item_ids` adopts the uniquely matching unfinished assessment. Missing answers or
an interrupted unresolved target continue from its saved inputs. Substantive grades
and frozen solution references are preserved, and the batch report follows the new attempts.
Answers from the same assessment retry in sequence to preserve each completed
retry; separate assessments can run concurrently. Existing attempt counts are
retained; unreturned requests do not acquire invented usage or API-call totals.
Recovery does not rerun solvers. Further failed or unassessable grades follow the
batch's saved retry policy, including continuous grading when enabled.

If the interruption occurred during initial solution/marking preparation, before
any assessment checkpoint existed, the same endpoint can restart preparation for
the finished saved solver run. It requires empty assessment history, no history
warnings, no previous grading activity and no matching active job. Existing or
ambiguous assessments cannot be bypassed. A durable recovery receipt prevents
repeated requests from launching duplicate preparation jobs.

To retry already recorded grading failures for selected batch entries, use
`/api/exam-batches-retry-failed` with the same `batch_id` and `item_ids` selection.
This explicitly selects the remaining failed answers, including failures outside
an earlier unfinished-answer recovery. It preserves completed grades and frozen
references, updates the batch results, and retains every answer's existing retry
allowance. Repeated requests while that recovery is active do not launch duplicates.

### Official solution PDFs and printed points

The app matches the exact `Exam_<id>_sol.pdf` filename or a pair from
`--solution-map`. A missing or ambiguous match blocks preparation.

For new `full-response-v1` Markdown runs, **one request per exam** goes to
`SWISSAI_STRUCTURING_MODEL` before the grading votes.

1. Python sends the question IDs, printed labels and question source material,
   plus compact overview sheets covering all solution PDF pages. It fixes
   solution boundaries where it can identify the numbered headings reliably.
   Solver answers are excluded.
2. The model uses `"regions":"proposal"` for fixed boundaries and supplies
   PDF page numbers and crop boxes for the remaining problems. It returns each
   subquestion's printed point limit, evidence and marking instructions.
   A whole-problem total is recorded separately. For scoring instructions
   elsewhere in the PDF, including covers and appendices, `grading_context`
   lists the page and crop, verbatim instruction and targets (`"all"` or
   specific subquestion IDs).
3. Python looks for a unique match for each quoted instruction in the
   normalized PDF text. If it cannot locate the instruction, it uses valid
   model coordinates and flags the scoring crop for review. Python checks
   the assignments, coordinates and point limits, then cuts the crops from
   the original pages rendered at 144 dpi. Each subquestion receives
   its own point limit, its problem's solution images and any applicable
   scoring crops, even when no individual point limit is printed. No separate
   grader call reads the points. Valid boxes and matching IDs cannot prove that
   the model kept every line, selected the right problem or read the marks correctly.

The app saves crops and points together. Reusing a matching snapshot costs
**zero preparation requests**. The cache key includes the exam and solution
hashes, question text, labels and preparation policy. New snapshots use
`official-solution-problems-points-v4`. Existing runs and their continuations
keep their original snapshots, including any scoring crops and target IDs.
Legacy crop-only maps retain the separate printed-point reader.

Existing comparisons can be upgraded to official PDF solutions after solving.
The solver is not rerun. Usable saved runs get new assessments and earlier
assessments stay in history. Let active work finish before restarting a server
to load an update.

### Original PDF pages, without the extractor

Open **PDF pages**; the folder defaults to the project's `exams/` directory.
Change it if needed and select the exam and optional
solution PDF. Only top-level `.pdf` files are listed. Create a page group for
each problem using one-based PDF page numbers, such as `2-4, 6`. Give the group
the printed problem label so the solver can ignore neighbouring problems on a
shared page. A group accepts up to eight exam pages and eight solution pages.
Preview and select pages locally, then **Save page groups** to reuse the plan.

**Run page groups** renders selected pages locally at 144 DPI and sends the
full page images directly to a vision-capable solver, one fresh request per
group, with up to four requests running simultaneously. This is automatic;
there is no concurrency setting. Progress shows finished, running and total
groups. Each completion is saved immediately, while results retain the original
group order. Runs record their concurrency; older sequential runs keep their
original labels. There is no OCR, extractor invocation, or preliminary structuring model
call. The solver returns separate answers for every subpart; canonical answer
IDs are assigned locally. Shared instruction pages may occur in several groups.
Repeated problem/subpart labels across groups are flagged rather than counted
twice. A failure preserves completed answers and does not stop the other groups; requests
are not automatically retried and have no app-set output-token ceiling.
Failed requests have a **Retry this page group** button. It sends only that group's
saved question pages with the original model and reasoning setting; solution
pages remain grading-only. Completed groups are copied into a new run, with the
original run kept in history. Manual marks on unchanged answers are preserved;
marks for replaced answers are cleared. No PDF rendering or extraction repeats.
Requests have no local socket timeout or response-size cap; parallelism does not
shorten an individual model response or bypass provider limits.

Solution pages are rendered and saved separately, and **never enter solver
requests**. Select a vision-capable grader to assess each subpart against its
mapped official solution pages using the existing three-vote pipeline. Without
solution pages, reference-free grading remains available. Manual review and
custom-answer tests work as before.

For manually attached pages, direct PDF runs, structured JSON, legacy
Markdown and runs without automatic solution PDF matching, the grader reads
printed marks from the available question and solution material in a separate
request per problem with usable sources. It sees no candidate answers during
this step.

Both preparation paths turn explicit subpart maxima into numeric rubric
criteria and preserve supplied rubrics. Conflicting printed totals are flagged.
A parent problem total is counted once and retained
even when its subparts do not account for all its points. A 10-point problem with
only 2- and 6-point subparts remains an incomplete subtotal out of 10, never 8/8.
The initial assessment leaves missing allocations unresolved. Eligible known
totals can then be split automatically as described under Model exam score.
Unsupported or conflicting allocations make the score unavailable.
When no official points are known, provisional equal weighting remains available.
Reading evidence, instructions, warnings and separate request usage are saved in
assessment history, including which source types were read. Older assessments
stay unchanged; start a new assessment on the saved run to read its printed marks
or apply newly attached solution pages. Retries reuse the original frozen reading
pass and materials. Scores remain provisional; direct PDF and whole-problem
Markdown runs identify subparts through the solver, so check for omissions. A failed problem
request leaves the exam percentage unavailable.

Plans live in ignored `results/pdf_plans/`; runs use `results/exams/` and retain
the PDF fingerprints, selected page numbers, settings, answers, errors and exact
page images. Pixels are stored once per page group and restored by answer ID
when viewed or graded. They remain available if source PDFs change or disappear.
Browsing, previewing and saving groups make no model request and do not load API
keys. Existing Markdown/structured-exam workflows remain available separately.

The folder can also be supplied at startup:

```sh
uv run --locked --no-env-file python -m eth_harness ui --pdf-folder /absolute/path/to/pdfs
```

For an additional extracted exam collection, set `--extractor-output` to its
Markdown directory and `--pdf-folder` to its official solution directory. Flat
`.llm.md` files are supported. Keep the same harness root to retain saved runs
and campaigns, and switch catalogs only after existing work finishes.

If solution filenames differ from the legacy `Exam_<id>_sol.pdf` convention,
add `--solution-map /absolute/path/to/solution-map.json`. This local JSON object
contains exact filename pairs, for example
`{"Synthetic_Fluids.llm.md": "Synthetic_Fluids_sol.pdf"}`. It contains filenames
only; paths and ambiguous mappings are rejected. Files are neither renamed nor
matched approximately. The mapping is loaded at startup and used only when
preparing official grader references. Grading continues to freeze the matched
PDF hash and problem-specific crops; solver inputs never receive solutions.

The UI and its batches share successful official-solution preparations across
workspaces using `eth_agent_harness/private/solution_preparations/` in this
checkout. The first grading run saves the crops and extracted point allocations.
Concurrent and later runs with the same exam, solution PDF, question plan and
preparation policy reuse them with zero structuring calls, including when the
solver model changes. Each workspace keeps its own frozen copy for grading.
Changed inputs get a fresh preparation, and a failed preparation can be retried.

In an individual run, **Run** solves the exam. **Grade exam** starts grading.
For Standard Markdown runs with a matching official PDF, Grade exam can use the
same saved preparation as a batch. If you assign pages yourself or supply
solution text, the grader reuses the printed points and instructions for each
unchanged problem. Changing the selected pages or text refreshes the affected
problem. Every new solver answer receives its own grading votes.

Both results views show a provisional percentage when all point weights are
known, all returned answers have grades, and the only remaining gaps are solver
failures. They show the number of graded parts and count unanswered parts as zero.

PDF rendering uses PDFium and Pillow from the shared uv environment. Smaller page
groups reduce request size; model reasoning and provider limits can still cause
timeouts. Only selected exam pages go to the solver, so include any required
instructions/context pages explicitly, and keep worked solutions out of that
selection even when both are in the same PDF.

Manual grades and notes stay local and are versioned independently of model
assessments. Existing saved marks and notes are preserved. The legacy CLI retains
its numerical and rubric evaluation commands. Only its old calculator-based
`--mode harness` and `--mode both` remain disabled.

Starting, browsing or importing exams makes no Swiss AI request and does not read credentials.
Live requests follow an explicit Standard/Python run, batch, assessment, diagnostic
probe or model-list action, including the automatic retries authorized by a batch's policy.
Enter API keys only in your local `.env`, never in the browser interface. Extracted
exam text is sent to Swiss AI only for those explicit solve/assessment actions.
Assessment requests also include the selected answer and its supplied reference
materials. Solver requests never include those materials or grading feedback.
Answers, assessments, manual grades and notes stay in ignored local results.

Diagram links are optional `images` lists in `questions.json`, for example
`"images": ["assets/page_0001_figure_0001.png"]`. Paths are relative to the
bundle; shared diagrams can appear on multiple subparts. Only those explicit
PNG/JPEG files are read. Markdown-only extractions instead use the extractor's
hash-matched `<stem>.images.json` sidecar to link crops in the preparation pass.
Keep the Markdown, sidecar and adjacent asset folder together. Missing or damaged
linked images fail explicitly; no request silently removes them. No remote image
URLs are fetched. The UI previews diagrams by question. Model vision support is
chosen by the user; the app does not guess it from a model name.

Runs freeze the linked pixels, paths and SHA-256 hashes; grading and retries use
those snapshots without reopening source images. Historical text-only runs stay
text-only and are labelled accordingly. Reference/solution-only images are not
attached to solver requests. For combined question-and-solution PDFs, verify the
question links locally because automatic diagram association can be imperfect.

## Model assessment

Once a complete exam score is available, **Use grader score as final** accepts
its full set of per-question marks and saves their combined total as the run's
finalized score. The existing point allocations are preserved, including zero
for missing answers. No model is called. The saved score records which assessment
and grader supplied it, and stays labelled as an accepted model estimate rather
than human-reviewed. Previous saved grades remain in history. Incomplete or
unavailable totals and custom-answer tests cannot be accepted as an exam score.

To add solution pages after solving, open **Solution PDF pages** on the saved run.
Choose a PDF from the configured local exam folder, select the relevant pages for
each problem using ranges or preview checkboxes, and press **Save solution pages**.
All subparts in a problem share its selected pages. Saving is local and makes no
model request. It preserves the solver run and any manual drafts. Then start a
new assessment: only the grader receives the frozen solution-page images.
Existing assessments and their retries retain their original materials. Attached
pages are stored separately in ignored `results/solution_pages/`; deleting their
run also deletes these snapshots, while the original PDFs stay untouched.

On a saved run, choose a grader model and press **Grade exam**. Leaving its model
field blank uses DeepSeek for new Markdown runs and the local
`SWISSAI_GRADER_MODEL` setting for other standard runs. Structured questions and
available reference files fill the grading materials automatically. Each grader
request gets the exact question, choices and relevant shared context, rather than
the whole exam. You can edit materials or select a subset in **Model assessment**.
For legacy Markdown without a matching inventory, optional question text and the
problem label accompany the saved full exam context.

Before the votes, [automatic solution PDF preparation](#official-solution-pdfs-and-printed-points)
or the separate printed-point reader supplies any explicit marks and grading
instructions. Missing allocations are flagged. Provisional equal weighting
applies only when no official points are known. The modes below apply after
preparation.

| Supplied material | Assessment |
| --- | --- |
| Rubric or explicit printed point allocations, with or without a solution | Proposed points and evidence for each criterion. |
| Solution without a rubric or readable allocations | Qualitative verdict and reasoning; no invented rubric marks. |
| Neither | Generate an independent reference without the candidate answer, then compare against it. The generated reference is not official. |

The grader uses Swiss AI only. Up to four selected answers are assessed at once.
Each receives three independent, concurrent judgments from the chosen grader
model, without seeing the other votes. All calls use the shared 10 requests/minute
queue; concurrency does not bypass that limit. A
two-of-three verdict wins. For rubric marks, two agreeing votes use their mean
criterion points; three agreeing votes retain the ballot with the median total
(vote order breaks ties). Failed or unassessable votes never count as incorrect.
Without a majority, that answer stays unscored. History retains every vote and
its reasoning. These are separate calls to one model, not three different models.
Results are saved as each answer completes and remain in the selected answer
order. Saved concurrency labels distinguish these assessments from older
sequential ones. One answer or vote failing does not stop the others.

New failures retain safe diagnostics at the answer, vote and reference-generation
levels: API status codes, timeouts, incomplete streams, output limits, or invalid
JSON/schema fields. Open the votes to see which request failed and why. No raw
provider response or exception text is displayed. Recording diagnostics adds no
retry of its own; the batch coordinator applies its saved retry policy.
Older history without these details stays readable but cannot reveal its original
failure cause. Diagnostics explain failures; they do not fix the model or provider.

Without reference material, one blind reference-generation request precedes
the three concurrent comparisons for that answer (four requests total). Other
answers can proceed while this reference is generated. If reference generation fails or
cannot solve the question, grading stops without inventing votes. No request has
an app-set output-token cap; the service's defaults and limits apply. Generated
references and all
assessments are provisional. Review flags are informational and do not block
grading or require approval. Material reuse checks the saved exam hash, answer ID
and problem/subpart labels. Structured question matching uses a canonical ID
only when labels agree, otherwise an unambiguous label match; conflicting or
ambiguous matches are rejected.

Grading uses streaming inference, including independent reference generation.
Each stream closes as soon as its final-answer channel contains one complete JSON
object passing the full response schema. Rubric results must include every
criterion with valid points and reasons; a verdict alone cannot end a request.
Reasoning-channel text is ignored, and partial or invalid JSON never becomes a
grade. All three votes run in separate concurrent requests. No output-token cap is introduced.

Closing the connection requests cancellation on a best-effort basis; stopping
upstream generation or billing depends on the provider. Streaming cannot skip
reasoning before the final answer appears. Early closure often precedes final
usage metadata, so unavailable token counts stay unknown. Unsupported or failed
streams fail the attempt without an automatic nonstreaming retry. Standard solver,
PDF structuring and saved Python v1/v2 requests keep their existing nonstreaming
behavior. Python v3 solver runs use the stream recovery described above.

### Model exam score

The score uses the complete structured question inventory, including unanswered
questions. New assessments preserve known whole-problem totals and subpart point
allocations. Missing subpart allocations leave the score incomplete; unsupported
or conflicting marking rules make it unavailable. Equal weighting is used when
no official points are known. Historical inventories retain their saved fallback policy.

- Rubric grades contribute their earned fraction of the criterion total.
- Without a rubric, verdicts become estimated fractions: correct = 1,
  partially correct = 0.5, incorrect = 0. These are estimates, not official marks.
- Historical missing solver answers contribute zero and remain in the denominator.
- Recorded per-question solver failures or unfinished requests remain unscored;
  they never turn into an apparently completed exam score.
- Failed, unassessable or unfinished assessments leave the exam percentage
  unavailable. Assessing a subset does not produce a whole-exam score.
- Conflicting printed maxima and rubric totals also make the score unavailable.

The displayed percentage is always provisional. An informational review flag
alone does not withhold valid marks. A legacy Markdown run without a matching
question inventory has per-answer assessments only, with no model exam percentage.

#### Resolving missing point allocations

After official-solution grading finishes, individual runs and batches automatically
request estimates for eligible problems with a known total and missing subpart
weights. The saved grader (DeepSeek by default) proposes the weights without
seeing the candidate answers or grades. The harness checks that printed weights
are unchanged and the allocations sum to the printed total. In a separate
assessment, the grader then scores the affected problems using the saved answers
and official materials. A new numeric grade may differ from the first verdict.

Automatic estimation skips unsupported rules, conflicting weights, incomplete
problems and unknown totals. Older finished assessments stay unchanged. The
explicit **Resolve missing point allocations** action also supports estimating
an unknown parent total on eligible saved assessments. That estimate is
disclosed separately.

Scores that use estimates are labelled **Provisional score · estimated point
allocation**. Grouped assessments report **grading units**, including whole parent
questions, and retain the original answer-part count. A completed parent grade
does not mean every child answer received a separate grade. Only unresolved parent
groups are newly graded; unaffected grades, solver answers, frozen references and
earlier assessment history are preserved. Retrying a grouped assessment keeps its
saved grouping and allocation rather than inventing a new distribution each time.
Failed grades or missing solver work can still leave the result incomplete.

History records the model, prompt version, frozen input and per-part
results separately from solver runs and manual grades. A failed assessment has
no score. **Retry this grade** is available on every answer, including successful
and review-required grades. It repeats only that answer's assessment, reusing its
saved question, materials and printed-point reading. Other successful and failed
grades stay unchanged in the new history entry. The three votes for the selected
answer run afresh; no other answer is sent to the grader.
**Retry failed / unfinished** creates a new history entry and reuses
successful results; an already generated reference is reused if only its
comparison failed. A retried majority assessment collects three fresh votes
for each failed or unfinished answer. Historical single-call assessments keep
their original method on retry. These individual UI actions do not create a new
automatic retry loop; batch assessments follow their saved continuous or bounded
policy. Saved progress can be recovered after a server interruption. The provisional model score and any human-reviewed
score remain separate.
For structured runs solved one question at a time, **Retry this question** uses
only the saved target question, context and diagrams. For new raw Markdown runs,
**Retry this subquestion and its parts** resends the target (for example, 1.1) with all its
lettered parts, then reruns its dependent questions using fresh answers. Historical
whole-problem runs retain **Retry this problem**; historical individual-subquestion
runs retain **Retry this subquestion** and their saved dependency plans. Independent
answers and their manual marks are preserved. A blocked part directs you to retry
its failed prerequisite. Neither Markdown retry path repeats
preparation. These actions create a new solver run. Original runs
and assessments remain in history; old whole-exam requests cannot be retried by part.
New UI runs and retries record `budget: null`; older records retain their original
budgets. Retrying an older assessment removes its cap for newly requested parts
while keeping the parent record and other results unchanged.
**Human review** can prefill an untouched manual draft from the model exam score.
**Use proposed marks** copies a rubric result into the draft while preserving
notes. Saving or finalizing a manual version is optional.

### Test the grader with custom answers

Open **Test the grader** on a saved run. Enter deliberately wrong answers,
set or clear their multiple-choice selections, choose the questions to test,
and start the test with the same grader model. Read the majority verdict and
expand the individual votes to check why they accepted or rejected each answer.
Tests retain the question and reference materials, but save your replacement
answers in a separate assessment labelled **Test**. They never modify solver
answers, normal model scores, manual grades or default grading materials.
Retries keep that distinction and the frozen test answers.

Code boundaries are deliberately small:

- `grading_adapters.py`: converts question sources and labelled solver answers
  into a common case; replace adapters when either input format changes.
- `joint_solution_preparation.py` requests solution regions and printed marks
  together. `solution_pdf_preparation.py` crops and stores official references.
- `grading_preparation.py` applies the saved points and retains the separate
  reader for other grading paths.
- `structured_exams.py`: validates question/reference documents, renders solver
  inputs, and matches questions to answers for grading.
- `question_solver.py`: makes isolated structured-question solver requests
  without owning storage or credentials.
- `markdown_splitter.py`: identifies whole-problem source ranges and preserves
  exact Markdown chunks and their shared context.
- `markdown_split_store.py`: reuses validated boundaries for identical source text
  across model runs, independently of the original run's lifetime.
- `markdown_runs.py`: solves whole Markdown problems concurrently and retries
  individual problems using the saved split.
- `markdown_subquestions.py`: plans numbered-question ranges, child answer labels,
  givens, answer dependencies and inherited figure references. It caches
  plans by source content and preparation policy.
- `markdown_subquestion_runs.py`: runs numbered questions with their lettered
  parts together and retries dependencies, retaining historical subquestion support.
- `answer_formatter.py` retains the response policy and historical line mappings.
- `grouped_grading.py` validates three full-response votes and aggregates them by label.
- `python_solver.py` / `python_tool.py`: the streamed model/tool loop and isolated
  persistent Python sessions for new v3 runs, with saved v1/v2 behavior retained.
- `python_exam.py`: connects that loop to the existing question split
  and grading flow without exposing grading references to the solver.
- `python_pipeline.py`: standalone JSONL runs and monitoring, plus request-counting
  and limit-validation helpers shared by the exam pipeline.
- `exam_batches.py`: durable scheduling, bounded or opt-in continuous non-504 solver retries, continuous grading
  and explicit interruption recovery without replacing completed work.
- `solver_mode_comparison.py`: optional CLI probes of one saved question, with
  independent receipts and no mutation of campaign results.
- `exams.py`: discovers exams, freezes question snapshots, and links compatible
  saved Markdown runs to structured inventories.
- `exam_scoring.py`: combines per-answer assessments over the full inventory.
- `grading_contracts.py`: validates cases, supporting materials and results.
- `grading_pipeline.py` / `grading_strategies.py`: grading modes, prompts,
  independent voting, response validation and usage tracking; no files or
  credential loading.
- `grading_votes.py`: pure majority aggregation over the saved ballots.
- `assessment_store.py`: checkpoints and versioned history under
  `results/assessments/`, independent of manual marks in `results/exams/`.
- `ui_server.py` and `web/`: local actions and display. The offline demo disables
  live assessment; tests use invented cases and fake model responses.

Model requests and model listing have no application socket timeout or response-size
cap, including streaming responses. An existing `SWISSAI_TIMEOUT_SECONDS` entry
is accepted for compatibility but ignored, so no private configuration edits are
needed. Restart the UI server after updating the application. Swiss AI, its proxy
and the operating system can still end a connection or enforce their own limits.
Requests are never automatically retried; a disconnected request does not prove
the provider stopped processing the exam.

For GLM-5.3 and GLM-5.3-Flash, Run settings also offers explicit `low`, `high` or `max` reasoning
effort. Provider default omits that parameter and preserves the existing
baseline. The [official model card](https://huggingface.co/zai-org/GLM-5.3#note)
says GLM-5.3 defaults to `max`; it has no non-thinking mode. Reasoning can use
the service's output allowance before a final answer is produced. To investigate
an empty answer, try `low` effort and record the change
when comparing accuracy. Each run saves the selected effort in its history.
Other models must keep provider default for this control.

Standard batches accept the same optional `reasoning_effort` setting, preserve it
with the campaign, and send it on each solver run. An explicit setting requires
all selected solver models to be GLM-5.3 or GLM-5.3-Flash. The
[Flash model card](https://huggingface.co/zai-org/GLM-5.3-Flash#note)
also documents `low`, `high` and `max`. Grader settings are separate.

The client uses the documented top-level `reasoning_effort` request field.
Support depends on the selected endpoint; unsupported settings fail explicitly
without an automatic fallback. Empty-answer
runs now retain finish reason and token counts, distinguish token exhaustion
from a completed empty response, and keep reasoning separate from final answers.
Earlier failed runs keep their original records and cannot recover metadata
that the old client discarded. Development checks use invented responses only.

The server binds only to `127.0.0.1`; keep it local, without external web hosting,
public tunnels or cloud previews. Use `--port 8766` if needed. Stop it with Ctrl+C.

If Python on macOS has no default trusted certificates, the client loads the
system CA bundle at `/etc/ssl/cert.pem`. HTTPS certificate and hostname verification
stay enabled; configured `SSL_CERT_FILE`/`SSL_CERT_DIR` overrides are preserved.
Connection errors distinguish certificate problems, DNS failures and timeouts,
without exposing keys or provider response bodies. This uses OpenSSL's validation
with the system CA bundle, not the complete macOS Keychain trust-policy engine.

## Quick start — fully offline

Use the shared repository uv environment (Python 3.13.12). Run `uv sync --locked`
from the repository root once; subsequent baseline demos and tests are offline.
Run these commands from this folder:

```sh
uv run --locked --no-env-file python -m unittest discover -s tests -v
uv run --locked --no-env-file python -m eth_harness init
uv run --locked --no-env-file python -m eth_harness demo
```

Open `results/offline-demo/evaluation/report.md` locally. The demo uses **scripted,
invented responses**, not model inference. It proves the pipeline works; its scores
say nothing about model quality. Use `--name offline-demo-2` to repeat it.

## Legacy CLI: individual-problem baseline evaluation

The existing CLI still accepts structured JSONL problems and supports its
numerical/rubric grading commands. It is separate from the browser's extracted
exam catalog and model/manual grading workflow. CLI solver and grader requests also
default to no app-set output-token cap. The optional `--budget` and
`--grader-budget` flags remain available only for explicitly capped experiments;
omit them for the service default. Historical capped runs remain readable.

1. Edit `.env` locally with your Swiss AI key. Never paste it into a chat.
2. Run `uv run --locked --no-env-file python -m eth_harness models` to list exact model IDs, then set
   `SWISSAI_SOLVER_MODEL` locally. For figures, select a vision-capable model.
3. Prepare 5–10 questions in `private/questions.jsonl`. Keep official answers in
   **a separate** `private/answers.jsonl`. Use the schemas below.
4. Validate, run the baseline, and evaluate:

```sh
uv run --locked --no-env-file python -m eth_harness validate --questions private/questions.jsonl --answers private/answers.jsonl
uv run --locked --no-env-file python -m eth_harness run --questions private/questions.jsonl --name pilot-01 --mode baseline --split dev
uv run --locked --no-env-file python -m eth_harness evaluate --run results/pilot-01 --answers private/answers.jsonl --method numeric
```

Add `--vision` to `run` when using question images. Images are never silently dropped.
`run` is a **live, potentially billed** API operation. `validate` and numeric
evaluation are local. Omitting `--mode` also selects baseline. Explicit
`--mode harness` and `--mode both` requests stop with a placeholder message before
credentials are loaded or a model is called.

Read `results/pilot-01/evaluation/report.md` and the local prediction/grade files.
Solver failures earn zero and stay in the denominator. If an API outage affected
the run, fix the cause and rerun the batch under a fresh name; don't cherry-pick
retries. Incomplete grading produces no report.

## Legacy CLI input schemas

Copy the invented fixtures in `examples/` as a format guide, but put real material
only in `private/`. One JSON object per line. IDs must be unique and alphanumeric
with optional hyphens/underscores.

Question fields:

- `id`: stable question ID.
- `question`: complete question text, requested answer unit and relevant context.
- `images`: optional relative PNG/JPEG paths, resolved beside the questions file.
  Include only question figures, never solution pages. Up to eight images, 8 MB each.
- `split`: `dev` or `test`; defaults to `dev`. Tune on `dev`, evaluate once on `test`.

Unknown question fields, including `solution`, `reference_answer` and `rubric`,
are rejected. The solver command has no answer-file argument. This checks structure;
you must still ensure the question text and images themselves do not contain answers.
For this legacy CLI, prepare individual question text and figures locally,
retaining enough diagram detail and checking the extraction. Keep dependent
subparts together and include shared exam instructions in each relevant problem.
This JSONL schema does not support `exam_id`; the browser uses a separate adapter
for extracted Markdown and structured JSON bundles with per-exam history.

Answer fields:

- `id`: matching question ID.
- `numeric`: optional `{ "value": 36, "unit": "N", "atol": 0.01, "rtol": 0 }`.
  Used by local grading. A value passes within absolute/relative tolerance **and**
  the requested unit must match exactly (apart from surrounding whitespace).
  Unit conversion and symbolic equivalence are not inferred.
- `reference_answer`: optional official worked solution for rubric grading.
- `rubric`: optional list of `{ "id": "criterion-1", "description": "...", "max_points": 1 }`.

Use numeric grading for one unambiguous numerical target. For multi-part solutions,
proofs, explanations or partial credit, use rubric grading. Fix unit conventions,
rubrics and tolerances before evaluating held-out data.

## Legacy CLI rubric grading

Choose the grader with your supervisor; this project does not invent an official
grading model. Set `SWISSAI_GRADER_MODEL` explicitly. Only the fixed Swiss AI API is
supported, including for grading; closed-model grading is blocked by construction.

```sh
uv run --locked --no-env-file python -m eth_harness evaluate --run results/pilot-01 --questions private/questions.jsonl --answers private/answers.jsonl --method rubric --name rubric-evaluation
```

For question images, select a vision-capable grader and add `--vision`. The grader
receives the original question/figures, candidate answer, official solution and
rubric. It never receives the baseline/harness label, solver trace or other answers.
Criterion IDs, point bounds and response completeness are validated. Every model
score is provisional: manually audit a sample and include unflagged answers in
that audit. Historical comparison runs use the same grader and rubric for both
modes; comparison functionality is retained only for those saved runs.
Grade explanations and review flags remain local; they are never fed to the solver.

The original `../command_line_scoring` toolkit remains unchanged. Its default
Azure/OpenAI rubric upload workflow does not satisfy this project's supplied rule,
so this project does not call it. Its criterion-based scoring approach is reflected
here in a separate, smaller JSON interface.

## Results and reproducibility

Browser exam runs preserve the solver input and its fingerprint, the selected
model and request settings, the response and parsed answer parts. Structured
runs also freeze the question document. Grading history snapshots its materials
separately; manual grades are independently versioned. An exam's history can
therefore contain multiple models and repeated runs.

An existing Markdown run can use a subsequently created structured bundle without
rerunning the solver when `manifest.structuring.source_sha256.exam` matches the
run's saved `exam_sha256`. Answers must still match question IDs and labels.
Without a matching inventory, only per-answer assessment is available. Extraction
defects and missing figures can affect results even when model requests succeed.

Legacy CLI runs each use a new directory and record question/image fingerprints, source-code
fingerprint, model, temperature, token ceilings, response status, actual reported
tokens, runtime and final answers. Historical harness records also include calculator
operations. No keys are saved.
Modified prediction records and mismatched question inputs are rejected at grading.
Snapshots detect accidental changes; they are not a tamper-proof audit service.
Interrupted legacy CLI runs are preserved and must be restarted under a new name;
exam batches instead support the explicit checkpoint recovery described above.

Baseline reports include per-question scores, point-weighted scores, failures,
review flags and solver/grader usage. Paired score improvement and wins/ties/losses
apply only to historical comparison runs. Development
and test results are also separated in `report.json`. Unknown token counts remain
unknown; no fabricated cost estimate is given. Provider IDs/settings do not pin
an immutable model revision, and temperature zero need not be deterministic.

First check a small development batch. Then freeze the baseline settings and
grading policy, and evaluate unchanged held-out questions with `--split test` under
a fresh name. Report runtime/usage alongside accuracy. Small pilots are debugging
evidence; use enough representative questions and repeated runs for research claims.

## Retained legacy calculator prototype

The following compatibility code belongs to the earlier calculator prototype,
not the active Python pipelines:

- Harness prompts and orchestration in `eth_harness/solver.py`: a planning request,
  local calculator execution, then a final answer request with units/physics checks.
- `eth_harness/calculator.py`: bounded arithmetic and math functions, without file,
  shell or network access. The baseline does not use it.
- Paired experiment/reporting code and historical harness traces: retained so saved
  results remain readable. New `--mode harness` and `--mode both` runs are blocked.
- `solver.py` also contains parsing helpers used by current grading;
  `evaluation.py` supplies the active rubric grader as well as legacy reporting.
- `pdf_marking.py` preserves the old import name for the shared
  `grading_preparation.py` marking reader.

The historical prototype split a 4,096 output-token ceiling into 1,536 planning
and 2,560 final tokens, using at most two model requests without automatic retries.
Equal output ceilings did not imply equal total compute or cost. Its physics/unit
checks were model instructions, not independent verification. These details describe
the retained prototype, not an active or validated harness.

The current Python tool supports NumPy, SymPy and mpmath. Standard solving remains
available without tools. Optional `exam-compare-solvers` and `exam-python-probe`
commands run isolated diagnostics from saved inputs; they are distinct from the
disabled legacy paired mode and do not alter campaign answers or grades.
No model training or retrieval system is included.

## Privacy rules

- `private/`, `results/`, `.env`, PDFs and common data exports are Git-ignored.
  Only invented example files are allowed in Git. Any future remote must be private.
- Never put real exam data, solutions, rubrics or results in chats or cloud tools.
  Keep this folder outside cloud-synced storage; Git ignore does not stop file syncing.
- No telemetry, tracking service, shell tools or arbitrary API endpoints are used.
  Requests use TLS directly to Swiss AI; redirects and environment proxies are disabled.
- Never commit, paste or share a real key. The local `.env` has restrictive file
  permissions. Follow the organisers' key-incident process if exposure occurs.
- A source-only pre-commit guard is included. For a standalone checkout, enable
  it from this folder:

```sh
git init
git config core.hooksPath .githooks
```

When this project is inside `Data-Science-Lab-P21/eth_agent_harness`, do not create
a nested Git repository. If the parent repository has no existing hook setup,
enable the guard from the parent repository with:

```sh
git config core.hooksPath eth_agent_harness/.githooks
```

Preserve any existing parent hook setup and invoke this project's pre-commit hook
from it instead. The guard checks only files staged under this project folder;
it does not read or inspect staged content elsewhere, including PDF extractor
exams and output. The scoped check can also be run from the parent repository:

```sh
uv run --locked --no-env-file python eth_agent_harness/scripts/check_staged.py --project-root eth_agent_harness
```

The guard supplements `.gitignore`; it cannot prove that a source file or permitted
synthetic fixture contains no private content. Do not publish or add a remote until
you have verified its privacy and staged files locally.

API adapter verified against the [official Swiss AI guide](https://serving.swissai.svc.cscs.ch/guides/01-getting-started/openwebui).
The API base is `https://api.swissai.svc.cscs.ch/v1`; model availability and vision
support must be checked for the selected deployment. Check the
[service FAQ](https://serving.swissai.svc.cscs.ch/faq) and your course's authorisation
before processing institution-restricted material. No general confidentiality
guarantee is inferred from a model being open.
