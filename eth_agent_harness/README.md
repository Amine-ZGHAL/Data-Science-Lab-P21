# ETH exam baseline evaluation

Current scope: measure a model's accuracy on D-MAVT exam problems using a direct
baseline. No model training is needed. Each problem is one model request, with no
tools and a default 4,096 output-token ceiling.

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

Try the **offline demo** to inspect a baseline answer, runtime, token usage and
grading. It uses a fixed invented question and scripted responses, with no
model, key or network access; its scores do not measure model quality.
For development or a demo session with live actions disabled, start with
`uv run --locked --no-env-file python -m eth_harness ui --demo-only` instead.

For real questions, configure `.env` as described below. Compose a new question,
attach local PNG/JPEG question figures, and run **Baseline**. Harness and comparison
controls are marked as placeholders. Select a vision-capable model for figures.
Each question is independent: earlier questions and answers are not dialogue context.
The local history also shows existing CLI runs, with saved answers and evaluations.

Grading is a separate action after solving. Numeric grading stays local; rubric
grading uses the explicitly selected Swiss AI grader. Reference solutions and
rubrics belong only in the grading fields and never go to the solver. Scores appear
after grading; ungraded answers have no accuracy score. Historical comparison runs
remain readable and retain their earlier baseline/harness results.

Starting or browsing the UI makes no Swiss AI request and does not read credentials.
Live requests happen only when you click **Run**, **Load models**, or request
**rubric grading**. Enter API keys only in your local `.env`, never in the browser
interface. Questions, uploads and results stay in ignored local folders except
for the inputs explicitly sent to Swiss AI by those actions.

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

## Run the first baseline evaluation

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

## Input schemas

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
Use your existing PDF extraction to prepare individual question text and figures
locally, retaining enough diagram detail and checking the extraction. Keep dependent
subparts together and include shared exam instructions in each relevant problem.
This project does not include a PDF parser, an adapter for your extraction format,
or exam-level aggregation. The batch runner accepts the JSONL schema above; an
`exam_id` field is not currently supported.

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

## Rubric grading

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

Each run uses a new directory and records question/image fingerprints, source-code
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
- Harness/comparison UI controls and result labels: explicitly marked as placeholders.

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
