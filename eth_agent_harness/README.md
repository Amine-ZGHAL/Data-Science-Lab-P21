# ETH exam baseline evaluation

Current scope: measure a model's accuracy on D-MAVT exams using a direct baseline.
No model training is needed. In the browser, the complete extracted exam is sent
in one model request, with no tools and no app-set output-token ceiling.
Answers are displayed by problem/subpart, with manual grading and optional
model assessment kept separate.

Solver and grader requests omit `max_tokens` by default. The service selects its
default allowance and still enforces its output and context limits; omitting
the field does not mean unlimited generation. There are no token-budget controls
in the UI. Timeouts are configured separately.

**Harness: placeholder. Comparison: placeholder.** The earlier harness prototype
is retained for later work and reading historical results, but new harness and
comparison runs are disabled. The UI, CLI and offline demo now run the baseline
only. No harness accuracy improvement has been established.

The app now lives in `Data-Science-Lab-P21/eth_agent_harness/`. It shares the
repository-root uv environment and lockfile with the PDF extractor. See
[shared environment setup](../UV_SETUP.md). Existing local inputs, results, and
configuration remain in this folder.

## Browser interface

From this folder, start the local UI and open <http://127.0.0.1:8765> in your browser:

```sh
uv run --locked --no-env-file python -m eth_harness ui
```

The sidebar lists Markdown exams already produced in
`../pdf_text_extractor/output/`. The extractor remains a separate program: the
UI does not start extraction or read source PDFs. Both programs use the shared
repository uv environment. To use a different extraction folder, start the UI
with `--extractor-output /absolute/path/to/extracted-markdown`.

For a session containing only invented examples and no live actions, use:

```sh
uv run --locked --no-env-file python -m eth_harness ui --demo-only
```

Demo-only mode uses a synthetic exam catalog and does not discover real extractor
outputs. Its scripted answers require no model, key or network access and do not
measure model quality.

For a real exam:

1. Select an extracted exam and review its source text locally. The extractor
   preserves text and equations but replaces figures with placeholders. Check
   equations, reading order, empty-page warnings and any diagram-dependent
   questions against your PDF. It does not remove printed solutions: ensure the
   selected Markdown contains only material the solver is allowed to receive.
2. Select a model and start the baseline. The **whole
   exam is sent once**, with instructions to label each problem and subpart.
   Previous answers, manual grades and notes are never added to the solver
   request. Each new run starts independently and preserves earlier runs.
3. Open a saved run to see its model, settings, answer parts, status, runtime and
   token usage. Previous outcomes and grades are grouped under their exam.
4. Grade each part manually as correct, incorrect or partial, with earned and
   maximum points and optional notes. For an MCQ, use its official point scheme;
   a simple one-point question can receive one or zero. For grading assistance,
   open **Model assessment** as described below. There is no numerical checker
   in the UI.
5. Check coverage against the exam. The model may omit or merge subparts. Add
   missing parts and assign their grades before finalizing. Save draft grades
   while working; an exam score is final only after every listed part has been
   graded and you have confirmed coverage. The score is total earned points
   divided by total available points, not an average of part percentages.

Manual grades and notes stay local and are versioned; saving a revision preserves
earlier grading versions. Ungraded work is not a completed accuracy result.
The legacy CLI also retains its numerical and rubric evaluation commands.
Harness development and comparisons remain placeholders.

Starting or browsing the UI makes no Swiss AI request and does not read credentials.
Live requests happen only when you start a baseline run, explicitly start/retry
model assessment, or load the model list.
Enter API keys only in your local `.env`, never in the browser interface. Extracted
exam text is sent to Swiss AI only for those explicit solve/assessment actions.
Assessment requests also include the selected answer and its supplied reference
materials. Solver requests never include those materials or grading feedback.
Answers, assessments, manual grades and notes stay in ignored local results.

## Model assessment

On a saved run with structured answers, expand **Model assessment**, select the
parts to assess, and choose a grader model. Leaving its model field blank uses
the local `SWISSAI_GRADER_MODEL` setting. Add optional question text to clarify
which part to assess; otherwise the saved exam text and problem label are used.
Question text supplements the full exam context, so shared data remains available.

| Supplied material | Assessment |
| --- | --- |
| Rubric, with or without a solution | Proposed points and evidence for each criterion. |
| Solution only | Qualitative verdict and reasoning; no invented points. |
| Neither | Generate an independent reference without the candidate answer, then compare against it. Always requires review. |

The grader uses Swiss AI only. Each selected part makes one request, or two when
generating an independent reference. Neither request has an app-set output-token
cap; the service's defaults and limits apply. Generated references and all
assessments are provisional; missing diagrams or ambiguous questions require
human review. Material reuse requires the same saved exam hash, answer ID and
problem/subpart labels;
check labels before assessing a different solver's output.

History records the model, prompt version, frozen input and per-part
results separately from solver runs and manual grades. A failed assessment has
no score. **Retry failed / unfinished** creates a new history entry and reuses
successful results; an already generated reference is reused if only its
comparison failed. No automatic retries occur. Saved progress can be retried
after a server interruption. Proposals never finalize an exam score.
New UI runs and retries record `budget: null`; older records retain their original
budgets. Retrying an older assessment removes its cap for newly requested parts
while keeping the parent record and completed results unchanged.
**Use proposed marks** copies rubric marks into an unsaved manual draft while
preserving notes; review the marks and exam coverage before saving/finalizing.

Code boundaries are deliberately small:

- `grading_adapters.py`: converts question sources and labelled solver answers
  into a common case; replace adapters when either input format changes.
- `grading_contracts.py`: validates cases, supporting materials and results.
- `grading_pipeline.py` / `grading_strategies.py`: grading modes, prompts,
  response validation and usage tracking; no files or credential loading.
- `assessment_store.py`: checkpoints and versioned history under
  `results/assessments/`, independent of manual marks in `results/exams/`.
- `ui_server.py` and `web/`: local actions and display. The offline demo disables
  live assessment; tests use invented cases and fake model responses.

Whole-exam requests wait up to 3600 seconds (one hour) of socket inactivity for
a response by default. Connection establishment and model listing have separate
30-second limits. An existing `SWISSAI_TIMEOUT_SECONDS` setting in `.env` overrides
the default; set it to `3600` locally for one hour, then restart the UI server.
Accepted values are greater than 0 and at most 3600 seconds; when omitted, the
default is 3600 seconds.
Timeouts distinguish a connection failure from waiting for an answer. Requests
are never automatically retried; a timeout does not prove the provider stopped
processing the exam.

For GLM-5.3, Run settings also offers explicit `low`, `high` or `max` reasoning
effort. Provider default omits that parameter and preserves the existing
baseline. The [official model card](https://huggingface.co/zai-org/GLM-5.3#note)
says GLM-5.3 defaults to `max`; it has no non-thinking mode. Reasoning can use
the service's output allowance before a final answer is produced. To investigate
an empty answer, try `low` effort and record the change
when comparing accuracy. Each run saves the selected effort in its history.
Other models must keep provider default for this control.

The client uses the documented top-level `reasoning_effort` request field.
Swiss AI gateway support has not been verified with a live request; unsupported
settings fail explicitly without an automatic fallback or retry. Empty-answer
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
exam catalog and manual grading workflow. CLI solver and grader requests also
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
for complete extracted Markdown exams and their per-exam history.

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

Browser exam runs preserve the selected Markdown snapshot and its fingerprint,
the selected model and request settings, the model response and parsed answer
parts, and versioned manual grading. An exam's history can therefore contain
multiple models and repeated runs. A Markdown extraction is not an authoritative
list of expected answer parts; manually confirm that all parts are represented
before finalizing the score. Extraction defects and missing figures can affect
the result even when the model request succeeds.

Legacy CLI runs each use a new directory and record question/image fingerprints, source-code
fingerprint, model, temperature, token ceilings, response status, actual reported
tokens, runtime and final answers. Historical harness records also include calculator
operations. No keys are saved.
Modified prediction records and mismatched question inputs are rejected at grading.
Snapshots detect accidental changes; they are not a tamper-proof audit service.
Interrupted runs are preserved and must be restarted under a new name.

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

## Harness — placeholder for later work

The following parts are retained from the earlier prototype and are outside the
current baseline work:

- Harness prompts and orchestration in `eth_harness/solver.py`: a planning request,
  local calculator execution, then a final answer request with units/physics checks.
- `eth_harness/calculator.py`: bounded arithmetic and math functions, without file,
  shell or network access. The baseline does not use it.
- Paired experiment/reporting code and historical harness traces: retained so saved
  results remain readable. New harness and comparison runs are blocked.
- Harness/comparison features: retained as placeholders and unavailable for new runs.

The historical prototype split a 4,096 output-token ceiling into 1,536 planning
and 2,560 final tokens, using at most two model requests without automatic retries.
Equal output ceilings did not imply equal total compute or cost. Its physics/unit
checks were model instructions, not independent verification. These details describe
the retained prototype, not an active or validated harness.

Future harness design, development and comparison are deferred. This version also
does not include symbolic algebra, retrieval, training or automatic rubric generation.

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
