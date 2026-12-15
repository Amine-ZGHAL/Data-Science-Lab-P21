"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const token = document.querySelector('meta[name="ui-token"]').content;
  const QWEN_PYTHON_MODEL = "SwissAI-Research/Qwen/Qwen3.8-27B";
  const PYTHON_GRADER_MODEL = "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017";
  const PYTHON_MODELS = {qwen_python: QWEN_PYTHON_MODEL, deepseek_python: PYTHON_GRADER_MODEL};
  const PYTHON_LABELS = {qwen_python: "Qwen + Python", deepseek_python: "DeepSeek + Python"};
  const PLAN_VERIFY = "ple-plan-verify-v1";
  const PLAN_REQUIREMENTS = "Plan + verify requires a Markdown exam and local server support for the selected mode. Change the mode, exam or answer strategy to continue.";
  const state = {
    exams: [], exam: null, run: null, draft: [], dirty: false, saving: false,
    busy: false, demoOnly: true, loading: true, viewVersion: 0, markdownSolverMode: "subquestions", markdownAnswerFormatting: false, fullResponse: false,
    jobs: new Map(), jobTimers: new Map(), finishedJobs: [], submitting: false, maxActiveJobs: 4, rateLimit: 10, partSequence: 0, loadingModels: false, leaveResolve: null,
    assessments: [], materials: [], materialsDirty: false, assessmentLoading: false, fullAssessmentHistory: false,
    assessmentVersion: 0, gradingSetupVersion: 0, pendingMaterials: null, structured: null,
    customAnswers: [], customDirty: false, pendingTest: null,
    pdfMode: false, canAttachSolutionPages: false, solutionPages: emptyRunSolutionPages(),
    selectedRuns: new Set(), deletingRuns: false, pendingDeleteRuns: [], canDeleteRuns: false,
    canAcceptGraderScore: false, pendingAcceptedScore: null,
    canPythonSolver: false, canDeepSeekPython: false, canAnswerSelection: false, canPlanVerify: false, canPlanVerifyPython: false,
    standardSolverModel: null, standardGraderModel: null,
    standardReasoningEffort: null, standardReasoningHint: null, courseSelections: new Map(),
    pdf: {documents: [], document: null, solution: null, batches: [], sequence: 0, loading: false, libraryLoaded: false, previewLoading: false, previewVersion: 0, images: [], previewPages: [], dirty: false},
  };
  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }
  function errorAt(id, message = "") { $(id).textContent = message; $(id).hidden = !message; }
  function assessmentError(message = "") { errorAt("assessment-error", message); errorAt("model-score-error", message); }
  async function api(path, body) {
    const options = {headers: {"X-UI-Token": token}, cache: "no-store", credentials: "same-origin"};
    if (body !== undefined) {
      options.method = "POST";
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    let response;
    try { response = await fetch(path, options); }
    catch (_) { throw new Error("Cannot reach the local server. Check that it is running, then refresh."); }
    let result;
    try { result = await response.json(); }
    catch (_) { throw new Error("The local server returned an unreadable response. Refresh and try again."); }
    if (!response.ok) { const error = new Error(result.error || "The request could not be completed."); error.status = response.status; throw error; }
    return result;
  }
  function quantity(value, digits = 1) {
    return typeof value === "number" && Number.isFinite(value) ? value.toLocaleString(undefined, {maximumFractionDigits: digits}) : "—";
  }
  function datetime(value) {
    const date = new Date(value);
    return Number.isNaN(date.valueOf()) ? "Saved locally" : date.toLocaleString(undefined, {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit"});
  }
  function markLabel(summary, finalized = false) {
    if (finalized && typeof summary?.percent === "number") return `${quantity(summary.percent)}% · ${quantity(summary.points)} / ${quantity(summary.max_points)}`;
    return `${summary?.graded_count || 0} / ${summary?.item_count || 0} graded`;
  }
  function summaryOf(run) { return run?.grading?.summary || run?.summary || run?.latest_score || {}; }
  function isFinal(run) { return run?.grading?.finalized === true || run?.finalized === true; }
  function acceptedGraderSource(run = state.run) { return run?.grading?.source?.kind === "model_assessment" ? run.grading.source : null; }
  function groupedScore(score) { return Number.isInteger(score?.grouped_parent_count) && score.grouped_parent_count > 0; }
  function gradingUnitLabel(score, fallback = "questions") { return groupedScore(score) ? "grading units" : fallback; }
  function estimatedScore(score) { return score?.scoring_basis === "grader_estimated"; }
  function graderPolicyLabel(source) { return estimatedScore(source) ? "Grader-estimated point allocation" : source?.policy === "equal_weight" ? "Equal weight per question" : "Provided point allocations"; }
  function groupedScoreNote(score) {
    if (!groupedScore(score)) return "";
    const original = Number.isInteger(score.original_question_count) ? ` across ${score.original_question_count} original answer parts` : "";
    return `${score.grouped_parent_count} parent ${score.grouped_parent_count === 1 ? "question is" : "questions are"} graded as whole groups${original}. Grading-unit counts do not mean every answer part was individually scored.`;
  }
  function estimatedScoreNote(score) {
    if (!estimatedScore(score)) return "";
    const count = Number.isInteger(score.estimated_group_count) ? `${score.estimated_group_count} grading ${score.estimated_group_count === 1 ? "group uses" : "groups use"}` : "This score uses";
    const totals = Number.isInteger(score.estimated_total_count) && score.estimated_total_count > 0
      ? ` ${score.estimated_total_count} parent ${score.estimated_total_count === 1 ? "maximum is" : "maxima are"} also estimated; this percentage does not use entirely official weights.` : "";
    return `${count} grader-estimated point allocations. Known printed totals and weights are preserved; estimates are not official marks.${totals}`;
  }
  function pointResolutionEligible(assessment) {
    return !!assessment && !isTestAssessment(assessment) && assessment.status !== "running" && !assessment.grouped_scoring
      && !assessment.report_score && assessment.exam_score?.status === "incomplete" && !assessment.exam_score.conflict_count;
  }
  function reasoningLabel(run) { return `Reasoning: ${run?.reasoning_effort || "provider default"}`; }
  function pdfConcurrencyLabel(run) { return Number.isInteger(run?.solver_concurrency) && run.solver_concurrency > 1 ? `Up to ${run.solver_concurrency} simultaneous` : "Sequential requests"; }
  function assessmentConcurrencyLabel(assessment) { const units = gradingUnitLabel(assessment?.exam_score, "answers"); return Number.isInteger(assessment?.answer_concurrency) && assessment.answer_concurrency > 1 ? `Up to ${assessment.answer_concurrency} ${units} graded simultaneously` : `${units === "answers" ? "Answers" : "Grading units"} graded sequentially`; }
  function numberedGroups(run) { return run?.subquestion_plan?.policy === "markdown-numbered-groups-v1" || sharedDiagramPlan(run?.subquestion_plan); }
  function inheritedFigurePlan(plan) { return ["markdown-numbered-groups-diagrams-v4", "markdown-numbered-groups-diagrams-v5"].includes(plan?.policy); }
  function sharedDiagramPlan(plan) { return inheritedFigurePlan(plan) || ["markdown-numbered-groups-diagrams-v2", "markdown-numbered-groups-diagrams-v3"].includes(plan?.policy); }
  function pythonPipeline(pipeline) { return Object.hasOwn(PYTHON_MODELS, pipeline); }
  function pythonSelected() { return pythonPipeline($("solver-pipeline").value); }
  function pythonLabel(pipeline = $("solver-pipeline").value) { return PYTHON_LABELS[pipeline] || "Python"; }
  function pythonSupported(pipeline = $("solver-pipeline").value) { return state.canPythonSolver && (pipeline !== "deepseek_python" || state.canDeepSeekPython) && !!state.exam && !state.exam.structured_questions && state.exam.source_mode !== "pdf_pages"; }
  function selectionSelected() { return $("answer-strategy").value === "three-solver-judge-v1"; }
  function selectionSupported() { return state.canAnswerSelection && !!state.exam && !state.exam.structured_questions && state.exam.source_mode !== "pdf_pages"; }
  function planVerifySelected() { return $("answer-strategy").value === PLAN_VERIFY; }
  function planVerifySupported() {
    if (!state.canPlanVerify || !state.exam || state.exam.structured_questions || state.exam.source_mode === "pdf_pages") return false;
    return !$("solver-pipeline").value || (state.canPlanVerifyPython && pythonSelected() && pythonSupported());
  }
  function pythonLimitUnit() { return planVerifySelected() ? "stage" : selectionSelected() ? "candidate" : "subquestion"; }
  function selectionLabel(run) {
    if (run?.plan_verify === PLAN_VERIFY) return "Plan + verify (PLE)";
    return run?.answer_selection?.policy === "three-solver-judge-v1" ? "Three solvers + judge · same solver model · selected answer kept verbatim" : null;
  }
  function selectionOptions() {
    if (!$("answer-strategy").value) return {};
    if (planVerifySelected()) {
      if (!planVerifySupported()) throw new Error(PLAN_REQUIREMENTS);
      return {plan_verify: PLAN_VERIFY};
    }
    if (!selectionSelected() || !selectionSupported()) throw new Error("Three solvers + judge requires a Markdown exam and the updated local server.");
    return {answer_selection: {policy: "three-solver-judge-v1", candidate_count: 3, judge_policy: "same_as_solver", candidate_temperature: 0.7}};
  }
  function pythonCountsLabel(counts) {
    if (!counts || typeof counts !== "object") return "Solver call counts unavailable";
    return `Solver model calls: ${quantity(counts.model_calls, 0)} · HTTP attempts: ${quantity(counts.http_attempts, 0)} · Python runs: ${quantity(counts.python_calls, 0)}${counts.python_failures ? ` · Python errors: ${quantity(counts.python_failures, 0)}` : ""}`;
  }
  function syncSolverModeControls() {
    const python = pythonSelected();
    $("three-solver-option").disabled = !selectionSupported();
    $("plan-verify-option").disabled = !planVerifySupported();
    $("answer-strategy").disabled = state.loading || state.submitting || state.saving;
    $("answer-selection-settings").hidden = !selectionSelected();
    $("answer-strategy-note").textContent = planVerifySelected() ? (planVerifySupported()
      ? window.QuestionControls.planVerifyDescription($("solver-pipeline").value) : PLAN_REQUIREMENTS)
      : !selectionSelected() ? "One solver answers directly. Plan + verify is available for Markdown runs on an updated server."
      : !state.canAnswerSelection ? "Three solvers + judge requires the updated local server."
      : !selectionSupported() ? "Choose a Markdown exam for three solvers + judge."
      : "Three independent attempts per numbered subquestion. The judge selects one unchanged; failed candidates remain incomplete until retried.";
    $("qwen-python-option").disabled = !pythonSupported("qwen_python");
    $("deepseek-python-option").disabled = !pythonSupported("deepseek_python");
    $("solver-pipeline").disabled = state.loading || state.submitting || state.saving;
    $("python-settings").hidden = !python;
    $("python-model-limit-label").textContent = `Maximum model calls per ${pythonLimitUnit()}`;
    $("python-call-limit-label").textContent = `Maximum Python runs per ${pythonLimitUnit()}`;
    $("solver-mode-tag").textContent = python ? pythonLabel() : "Standard";
    $("solver-model").disabled = python || state.submitting;
    for (const id of ["python-model-limit", "python-call-limit"]) $(id).disabled = !python || state.submitting || state.saving;
    if (python) {
      $("solver-model").value = PYTHON_MODELS[$("solver-pipeline").value];
      $("models-note").textContent = `${pythonLabel()} fixes the solver model for this mode.`;
      if (state.standardReasoningEffort === null) {
        state.standardReasoningEffort = $("reasoning-effort").value;
        state.standardReasoningHint = $("reasoning-hint").textContent;
      }
      $("reasoning-effort").value = "";
      $("reasoning-hint").textContent = `${pythonLabel()} uses provider-default reasoning. This GLM setting applies only to Standard mode.`;
    } else if (state.standardReasoningEffort !== null) {
      $("reasoning-effort").value = state.standardReasoningEffort;
      $("reasoning-hint").textContent = state.standardReasoningHint;
      state.standardReasoningEffort = null; state.standardReasoningHint = null;
    }
    $("reasoning-effort").disabled = python;
    $("solver-pipeline-note").textContent = !state.canPythonSolver
      ? "Python solving requires the updated local server."
      : !pythonSupported() ? "This Python mode requires a supported local server and a Markdown exam. Choose Standard for this input."
      : python ? "Same exam pipeline, with Python available during solving. Call counts appear while it runs."
      : "Use your chosen solver, or select Qwen or DeepSeek with Python for calculation tools.";
  }
  function examRunPayload() {
    const payload = {exam_id: state.exam.id, model: $("solver-model").value.trim(), reasoning_effort: $("reasoning-effort").value || null, ...selectionOptions()};
    if (!$("course-chunks").disabled && $("course-chunks").value) payload.course_chunks = $("course-chunks").value;
    if (!pythonSelected()) return payload;
    if (!pythonSupported()) throw new Error("Python solving requires a Markdown exam and the updated local server.");
    const modelValue = $("python-model-limit").value, pythonValue = $("python-call-limit").value;
    const max_model_calls = Number(modelValue), max_python_calls = Number(pythonValue);
    if (!modelValue.trim() || !Number.isInteger(max_model_calls) || max_model_calls < 1 || max_model_calls > 100
      || !pythonValue.trim() || !Number.isInteger(max_python_calls) || max_python_calls < 0 || max_python_calls > 100) {
      throw new Error(`Use 1–100 model calls and 0–100 Python runs per ${pythonLimitUnit()}, as whole numbers.`);
    }
    return {...payload, model: PYTHON_MODELS[$("solver-pipeline").value], reasoning_effort: null, solver_pipeline: $("solver-pipeline").value, python_settings: {max_model_calls, max_python_calls}};
  }
  function syncGraderChoice() {
    const python = pythonPipeline(state.run?.solver_pipeline);
    if (python) {
      if (state.standardGraderModel === null) state.standardGraderModel = $("grader-model").value;
      $("grader-model").value = PYTHON_GRADER_MODEL;
    } else if (state.standardGraderModel !== null) {
      $("grader-model").value = state.standardGraderModel; state.standardGraderModel = null;
    }
    $("python-grader-note").hidden = !python;
    return python;
  }
  function renderPlanVerifySummary(run) {
    const container = $("run-plan-verify-summary"); container.replaceChildren();
    container.hidden = run?.plan_verify !== PLAN_VERIFY;
    if (container.hidden) return;
    container.append(element("strong", "", "Plan + verify (PLE)"),
      element("p", "python-counts", window.QuestionControls.planVerifyCounts(run.plan_verify_counts)),
      element("p", "field-hint", window.QuestionControls.planVerifyDescription(run.solver_pipeline)));
  }
  function renderPythonSummary(run) {
    const container = $("run-python-summary"); container.replaceChildren();
    container.hidden = !pythonPipeline(run?.solver_pipeline);
    if (container.hidden) return;
    container.append(element("strong", "", pythonLabel(run?.solver_pipeline)), element("p", "python-counts", pythonCountsLabel(run.python_counts)));
    const unit = run.plan_verify === PLAN_VERIFY ? "stage" : run.answer_selection ? "candidate" : "subquestion";
    if (run.python_settings) container.append(element("p", "field-hint", `Up to ${quantity(run.python_settings.max_model_calls, 0)} model calls and ${quantity(run.python_settings.max_python_calls, 0)} Python runs per ${unit}.`));
    container.append(element("p", "field-hint", "Solver-only counts. Splitting, legacy formatting and grading calls are separate. HTTP attempts include solver resends."));
  }
  function formattingRetry(run, part) { return run?.answer_formatting_policy === "verbatim-answer-format-v1" && part?.status !== "ok" && part?.solver_request?.status === "ok" && ["stop", "stream_interrupted"].includes(part.solver_request.finish_reason) && !!part.solver_request.raw_response?.trim() && !part.blocked_by?.length; }
  function executionLabel(run) { return run?.execution_mode === "page_batches" ? `Page groups · ${pdfConcurrencyLabel(run)}` : run?.execution_mode === "markdown_subquestions" ? `${numberedGroups(run) ? "Numbered subquestions" : "Markdown subquestions"} · ${pdfConcurrencyLabel(run)}` : run?.execution_mode === "markdown_questions" ? `Concurrent Markdown questions · ${pdfConcurrencyLabel(run)}` : run?.execution_mode === "per_question" ? "One request per question" : "Whole exam · one request"; }
  function markdownRunPreparation() {
    if (state.markdownSolverMode === "numbered_groups") return {
      note: `Each Markdown request contains one subquestion, such as 1.1, with its nested parts (a), (b), (c) together. Subquestions 1.2 and 1.3 are separate requests. Shared givens and diagrams are included. Up to four independent questions run concurrently; related questions wait for the earlier solver answers they need. Unchanged Markdown reuses its saved plan across models. ${state.fullResponse ? "Each of three grading votes reads the full response and scores every part separately. " : state.markdownAnswerFormatting ? "The solver answers freely; a separate Qwen formatter assigns its original text to the answer parts for grading. " : ""}All calls share the ${state.rateLimit} requests/minute queue. Choose a vision-capable solver for diagrams.`,
      stage: "Loading saved subquestions or preparing their plan…",
    };
    if (state.markdownSolverMode === "whole_problems") return {
      note: `The dedicated structuring model splits Markdown into whole numbered problems. Each solver request includes one problem with all its subparts, shared exam context and linked diagrams. Up to four problems run concurrently. Unchanged Markdown reuses its saved problem split across models; each run produces fresh answers, with answers and grades kept separate by subpart. All calls share the ${state.rateLimit} requests/minute queue. Choose a vision-capable solver for diagrams.`,
      stage: "Loading saved Markdown problems or splitting the exam…",
    };
    return {
      note: `The dedicated structuring model identifies whole problems, then plans individual subquestions, their givens and dependencies. Later runs reuse both saved plans for unchanged Markdown. Each run solves subquestions afresh: up to four independent requests at once; dependent parts wait for the earlier solver answers they need. Shared context and problem diagrams are included. All calls share the ${state.rateLimit} requests/minute queue. Choose a vision-capable solver for diagrams.`,
      stage: "Loading saved Markdown subquestions or preparing their plan…",
    };
  }
  function solverQuestions(run) { return run?.solver_questions || run?.structured_questions; }
  function runStatus(run) {
    if (["per_question", "page_batches", "markdown_questions", "markdown_subquestions"].includes(run?.execution_mode) && run.status === "truncated") return "Partially solved";
    return {ok: pythonPipeline(run?.solver_pipeline) ? pythonLabel(run.solver_pipeline) : "Baseline", failed: "Failed", truncated: "Truncated", invalid_output: "Review response", running: "Running"}[run?.status] || "Baseline";
  }
  async function canLeave(includePDF = false) {
    if (state.saving || state.deletingRuns || state.solutionPages.saving) return false;
    if (!state.dirty && !state.materialsDirty && !state.customDirty && !state.solutionPages.dirty && !(includePDF && state.pdf.dirty)) return true;
    if (state.leaveResolve) return false;
    $("unsaved-dialog").showModal();
    return new Promise((resolve) => { state.leaveResolve = resolve; });
  }
  function resolveLeave(discard) {
    $("unsaved-dialog").close();
    const resolve = state.leaveResolve; state.leaveResolve = null;
    if (resolve) resolve(discard);
  }
  function closeSidebar() {
    $("sidebar").classList.remove("open"); $("sidebar-scrim").hidden = true;
    $("menu-button").setAttribute("aria-expanded", "false");
  }
  function atCapacity() { return state.jobs.size >= state.maxActiveJobs; }
  function startingBlocked() { return state.submitting || state.deletingRuns || atCapacity(); }
  function currentAssessmentActive() { return [...state.jobs.values()].some((job) => job.kind === "assessment" && job.run_id === state.run?.id); }
  function currentSolverActive() { return [...state.jobs.values()].some((job) => job.kind !== "assessment" && (job.source_run_id === state.run?.id || job.run_id === state.run?.id)); }
  function runActive(run) {
    return run.status === "running" || [...state.jobs.values()].some((job) => job.run_id === run.id || job.source_run_id === run.id
      || (job.exam_id === state.exam?.id && !job.run_id && !job.source_run_id));
  }
  function runDeleteBlocked(run) { return !state.canDeleteRuns || state.deletingRuns || state.saving || state.submitting || (state.solutionPages.saving && run.id === state.run?.id) || runActive(run); }
  function syncRunDeleteControls() {
    const runs = state.exam?.runs || [];
    document.querySelectorAll(".run-delete,.run-select").forEach((control) => {
      const run = runs.find((item) => item.id === control.dataset.runId);
      control.disabled = !run || runDeleteBlocked(run);
    });
    const selected = runs.filter((run) => state.selectedRuns.has(run.id));
    $("delete-selected-runs").textContent = `Delete selected${selected.length ? ` (${selected.length})` : ""}`;
    $("delete-selected-runs").disabled = !selected.length || selected.some(runDeleteBlocked);
    const available = runs.filter((run) => !runDeleteBlocked(run));
    $("select-history-runs").textContent = available.length && available.every((run) => state.selectedRuns.has(run.id)) ? "Clear selection" : "Select all runs";
    $("select-history-runs").disabled = !runs.some((run) => !runDeleteBlocked(run));
    $("delete-runs-unavailable").hidden = state.loading || state.canDeleteRuns;
    $("confirm-delete-runs").disabled = state.deletingRuns;
    $("cancel-delete-runs").disabled = state.deletingRuns;
  }
  function solverRetryBlocked() { return !state.run || !!state.run.markdown_preflight_error || state.run.status === "running" || startingBlocked() || state.demoOnly || state.saving || currentSolverActive() || currentAssessmentActive(); }
  function syncSolverRetryControls() {
    document.querySelectorAll(".solver-part-retry").forEach((button) => { button.disabled = solverRetryBlocked(); });
  }
  function renderJobs() {
    const jobs = [...state.jobs.values()]; state.busy = !!jobs.length;
    const panel = $("job-status");
    panel.hidden = !jobs.length;
    if (!jobs.length) panel.open = false;
    const count = `${jobs.length} of ${state.maxActiveJobs} runs active`;
    if ($("job-stage").textContent !== count) $("job-stage").textContent = count;
    const preview = $("job-preview");
    preview.hidden = jobs.length !== 1;
    preview.textContent = jobs.length === 1 ? jobs[0].stage || "Starting request…" : "";
    $("job-limit").textContent = `Shared limit: ${state.rateLimit} API requests per minute. Waiting requests queue automatically.`;
    const list = $("job-list"); list.replaceChildren();
    jobs.forEach((job) => {
      const row = element("div", "job-row"); row.dataset.jobId = job.id;
      row.append(element("strong", "", [job.title || (job.kind === "assessment" ? "Grading" : job.kind === "pdf" ? "PDF exam" : "Exam"), job.model].filter(Boolean).join(" · ")),
        element("span", "", job.stage || "Starting request…"));
      if (job.python_metrics) row.append(element("span", "python-counts", pythonCountsLabel(job.python_metrics)));
      const questions = window.QuestionControls?.render(job, api, async (result) => {
        if (result && state.jobs.has(job.id)) {
          state.jobs.set(job.id, {...state.jobs.get(job.id), question_controls: result.question_controls});
          renderJobs();
        } else {
          try { const fresh = await api(`/api/jobs/${encodeURIComponent(job.id)}`); if (state.jobs.has(job.id)) { state.jobs.set(job.id, {...state.jobs.get(job.id), ...fresh}); renderJobs(); } }
          catch (_) { /* The existing job poll refreshes metadata and connection errors. */ }
        }
      });
      if (questions) row.append(questions);
      list.append(row);
    });
    const results = $("job-results"); results.replaceChildren(); results.hidden = !state.finishedJobs.length;
    state.finishedJobs.forEach((job) => {
      const row = element("div", "job-result-row"); row.dataset.jobId = job.id;
      row.append(element("span", "", `${job.title || job.model || "Run"} · ${job.error ? "Failed" : "Finished"}`));
      if (job.run_id && job.exam_id) {
        const button = element("button", "text-button", "Open results ↗"); button.type = "button";
        button.addEventListener("click", async () => { await selectExam(job.exam_id); if (state.exam?.id === job.exam_id) await selectRun(job.run_id); }); row.append(button);
      }
      results.append(row);
    });
  }
  function trackJob(job) {
    const existing = state.jobs.get(job.id);
    state.jobs.set(job.id, {...existing, ...job}); renderJobs(); syncControls();
    if (!existing) pollJob(job.id);
  }
  function syncControls() {
    syncSolverModeControls();
    $("course-chunks").disabled = $("course-context-controls").hidden || !state.exam?.course_chunk_files?.length
      || state.loading || state.submitting || state.saving;
    $("run-button").disabled = state.loading || startingBlocked() || state.saving || state.demoOnly || !state.exam || state.exam.available === false || (pythonSelected() && !pythonSupported()) || (planVerifySelected() && !planVerifySupported());
    $("run-button").textContent = atCapacity() ? "4 runs active" : planVerifySelected() ? "Run plan + verify ↗" : pythonSelected() ? `Run ${pythonLabel()} ↗` : "Run baseline ↗";
    $("load-models").disabled = state.demoOnly || state.loadingModels || pythonSelected();
    $("demo-button").disabled = startingBlocked() || state.loading || state.saving;
    $("refresh-exams").disabled = state.loading;
    $("save-grades").disabled = !state.run || state.run.status === "running" || state.saving || !state.dirty;
    $("add-part").disabled = !state.run || state.run.status === "running" || state.saving;
    $("finalize-grading").disabled = !state.run || state.run.status === "running" || state.saving || !state.draft.length;
    $("connection-label").textContent = state.loading ? "Connecting locally…" : state.demoOnly ? "Local · Demo mode" : "Local · Swiss AI";
    $("demo-notice").hidden = !state.demoOnly || state.loading;
    syncAssessmentControls();
    syncSolverRetryControls();
    syncPDFControls();
    syncRunDeleteControls();
    syncRunSolutionControls();
  }
  function renderExams() {
    const list = $("exam-list"); list.replaceChildren();
    $("exam-count").textContent = String(state.exams.length);
    if (!state.exams.length) { list.append(element("p", "empty-small", "No saved exams yet. Open PDF pages, or run the extractor and refresh this list.")); return; }
    state.exams.forEach((exam) => {
      const button = element("button", `exam-item${state.exam?.id === exam.id ? " active" : ""}`);
      button.type = "button"; button.setAttribute("aria-current", state.exam?.id === exam.id ? "page" : "false");
      button.append(element("span", "exam-icon", "▤"));
      const text = element("span", "exam-item-text");
      text.append(element("strong", "exam-item-title", exam.title || exam.filename));
      const count = exam.run_count || 0;
      text.append(element("span", "exam-item-meta", `${count} ${count === 1 ? "run" : "runs"}${exam.source_mode === "pdf_pages" ? " · PDF pages" : exam.available === false ? " · saved results only" : exam.structured ? " · Structured exam" : " · Markdown"}`));
      button.append(text); button.addEventListener("click", () => selectExam(exam.id)); list.append(button);
    });
  }
  function renderExam() {
    const exam = state.exam;
    $("welcome").hidden = !!exam || state.pdfMode; $("exam-workspace").hidden = !exam || state.pdfMode;
    $("pdf-workspace").hidden = !state.pdfMode;
    $("pdf-mode-button").classList.toggle("active", state.pdfMode);
    if (state.pdfMode) { $("topbar-label").textContent = "PDF pages"; syncControls(); return; }
    if (!exam) return;
    const pdf = exam.source_mode === "pdf_pages";
    const courseFiles = exam.course_chunk_files;
    $("course-context-controls").hidden = !Array.isArray(courseFiles);
    $("course-chunks").replaceChildren(element("option", "", "None"));
    $("course-chunks").firstChild.value = "";
    for (const name of courseFiles || []) {
      const option = element("option", "", name);
      option.value = name;
      $("course-chunks").append(option);
    }
    $("course-chunks").value = courseFiles?.includes(state.courseSelections.get(exam.id)) ? state.courseSelections.get(exam.id) : "";
    $("course-context-note").textContent = courseFiles?.length
      ? "Adds up to three course passages to each prepared question."
      : "Add a course chunks JSONL file to results/course_chunks, then refresh.";
    $("exam-preview").hidden = pdf; $("run-form").closest(".run-panel").hidden = pdf; $("pdf-edit-groups").hidden = !pdf;
    $("topbar-label").textContent = exam.title || exam.filename;
    $("exam-title").textContent = exam.title || exam.filename;
    const metadata = [exam.filename];
    if (exam.page_count) metadata.push(`${exam.page_count} ${exam.page_count === 1 ? "page" : "pages"}`);
    metadata.push(pdf ? "PDF pages · saved results" : exam.structured_questions ? "Structured exam · automatic grading" : "Markdown extraction");
    $("exam-meta").textContent = metadata.filter(Boolean).join(" · ");
    $("question-preparation-note").textContent = exam.structured_questions
      ? "Each question or subpart is solved separately, using its text, relevant shared context, and linked images. Choose a vision-capable model for diagrams."
      : markdownRunPreparation().note;
    $("exam-markdown").textContent = exam.markdown || "The current extraction is unavailable. Previous runs retain their original exam text.";
    renderExamImages(exam);
    const warnings = Array.isArray(exam.warnings) ? exam.warnings.slice() : [];
    if (exam.available === false && !pdf) warnings.push("This extraction is no longer available. You can still review saved runs.");
    if (exam.figures_omitted) warnings.push("This extraction reports omitted figures. Only linked diagram images can be sent with the questions.");
    $("exam-warnings").textContent = warnings.join(" "); $("exam-warnings").hidden = !warnings.length;
    renderHistory(); renderExams(); syncControls();
  }
  function renderHistory() {
    const history = $("run-history"); history.replaceChildren();
    const runs = state.exam?.runs || [];
    state.selectedRuns = new Set([...state.selectedRuns].filter((id) => runs.some((run) => run.id === id)));
    $("run-count").textContent = String(runs.length);
    if (!runs.length) { history.append(element("div", "empty-history", "No runs yet. Choose a model above to create this exam’s first baseline.")); syncRunDeleteControls(); return; }
    runs.forEach((run) => {
      const wrapper = element("div", "run-history-row"); wrapper.dataset.runId = run.id;
      const select = element("input", "run-select"); select.type = "checkbox"; select.dataset.runId = run.id;
      select.checked = state.selectedRuns.has(run.id); select.setAttribute("aria-label", `Select run ${run.model || "Baseline model"} from ${datetime(run.created_at)}`);
      select.addEventListener("change", () => { if (select.checked) state.selectedRuns.add(run.id); else state.selectedRuns.delete(run.id); syncRunDeleteControls(); });
      const row = element("button", `run-history-item${state.run?.id === run.id ? " active" : ""}`);
      row.type = "button"; row.setAttribute("aria-pressed", String(state.run?.id === run.id));
      const model = element("span", "history-model"); model.append(element("strong", "", run.model || "Baseline model"), element("small", "", [datetime(run.created_at), executionLabel(run), reasoningLabel(run), selectionLabel(run), run.course_retrieval ? "Course RAG" : null].filter(Boolean).join(" · ")));
      const score = element("span", "history-grade");
      const summary = summaryOf(run); const finalized = isFinal(run);
      const scoreLabel = finalized ? acceptedGraderSource(run) ? "Finalized grader score" : "Finalized" : "Manual grading";
      score.append(element("strong", finalized ? "final-mark" : "", markLabel(summary, finalized)), element("small", "", run.status !== "ok" ? `${runStatus(run)} · ${scoreLabel}` : scoreLabel));
      row.append(model, score, element("span", "history-arrow", "↗"));
      row.addEventListener("click", () => selectRun(run.id));
      const remove = element("button", "text-button run-delete", "Delete"); remove.type = "button"; remove.dataset.runId = run.id;
      remove.title = "Delete this run and its saved grades and assessments";
      remove.setAttribute("aria-label", `Delete run ${run.model || "Baseline model"} from ${datetime(run.created_at)}`);
      remove.addEventListener("click", () => requestRunDeletion([run.id]));
      wrapper.append(select, row, remove); history.append(wrapper);
    });
    syncRunDeleteControls();
  }
  function requestRunDeletion(ids) {
    const runs = (state.exam?.runs || []).filter((run) => ids.includes(run.id));
    if (!runs.length || runs.some(runDeleteBlocked)) return;
    state.pendingDeleteRuns = runs.map((run) => run.id);
    $("delete-runs-title").textContent = `Delete ${runs.length === 1 ? "this run" : `${runs.length} runs`}?`;
    $("delete-runs-current-draft").hidden = !runs.some((run) => run.id === state.run?.id) || !(state.dirty || state.materialsDirty || state.customDirty || state.solutionPages.dirty);
    $("delete-runs-list").replaceChildren(...runs.map((run) => element("li", "", `${run.model || "Baseline model"} · ${datetime(run.created_at)}`)));
    errorAt("run-delete-error"); $("delete-runs-dialog").showModal();
  }
  function cancelRunDeletion() {
    if (state.deletingRuns) return;
    state.pendingDeleteRuns = []; $("delete-runs-dialog").close();
  }
  function clearRunView() {
    state.run = null; state.draft = []; state.dirty = false; ++state.assessmentVersion;
    resetAssessments(); resetRunSolutionPages();
    for (const id of ["answer-list", "question-results", "assessment-history", "assessment-materials", "custom-test-history", "custom-test-answers", "score-summary", "model-score-summary", "grade-history"]) $(id).replaceChildren();
    for (const id of ["run-title", "run-meta", "run-status", "raw-response", "snapshot-markdown", "save-status", "question-results-summary"]) $(id).textContent = "";
    $("run-detail").hidden = true;
  }
  async function deleteRuns() {
    const ids = state.pendingDeleteRuns.slice(); const runs = state.exam?.runs || [];
    if (!ids.length || ids.some((id) => !runs.find((run) => run.id === id) || runDeleteBlocked(runs.find((run) => run.id === id)))) {
      cancelRunDeletion(); errorAt("run-delete-error", "An active run cannot be deleted. Wait for it to finish."); return;
    }
    const examId = state.exam.id;
    state.deletingRuns = true; ++state.viewVersion; syncControls(); errorAt("run-delete-error");
    try {
      const result = await api("/api/exam-runs-delete", {run_ids: ids});
      const removed = new Set(result.deleted_run_ids || []);
      const currentDeleted = removed.has(state.run?.id);
      if (currentDeleted) clearRunView();
      state.selectedRuns = new Set([...state.selectedRuns].filter((id) => !removed.has(id)));
      state.finishedJobs = state.finishedJobs.filter((job) => !removed.has(job.run_id));
      if (state.exam?.id === examId) state.exam.runs = state.exam.runs.filter((run) => !removed.has(run.id));
      renderHistory(); renderJobs();
      state.pendingDeleteRuns = []; $("delete-runs-dialog").close();
      $("run-delete-status").textContent = `${removed.size} ${removed.size === 1 ? "run deleted" : "runs deleted"}.${(result.warnings || []).length ? ` ${result.warnings.join(" ")}` : ""}`;
      await refreshState();
      if (state.exam?.id === examId) {
        if (state.exams.some((exam) => exam.id === examId)) {
          const updated = await api(`/api/exams/${encodeURIComponent(examId)}`);
          if (state.exam?.id === examId) {
            state.exam = updated; renderExam();
            if (currentDeleted && updated.runs?.length) await selectRun(updated.runs[0].id, false);
          }
        } else {
          state.exam = null; state.selectedRuns.clear(); $("topbar-label").textContent = "Exam workspace";
          renderExam(); renderExams();
        }
      }
    } catch (error) { $("delete-runs-dialog").close(); errorAt("run-delete-error", error.message); }
    finally { state.deletingRuns = false; syncControls(); }
  }
  function renderSummary() {
    const container = $("score-summary"); container.replaceChildren();
    if (!state.run) return;
    const graded = state.draft.filter((item) => item.points !== null && item.points !== "" && Number.isFinite(Number(item.points))).length;
    const saved = state.run.grading || {};
    const finalized = saved.finalized && !state.dirty;
    const accepted = finalized && acceptedGraderSource();
    const score = element("div", "score-primary");
    score.append(element("span", "eyebrow", accepted ? "FINALIZED GRADER SCORE" : finalized ? "HUMAN-REVIEWED SCORE" : "MANUAL GRADING"));
    score.append(element("strong", "", finalized && typeof saved.summary?.percent === "number" ? `${quantity(saved.summary.percent)}%` : `${graded} / ${state.draft.length}`));
    score.append(element("small", "", finalized ? `${quantity(saved.summary?.points)} of ${quantity(saved.summary?.max_points)} points` : "parts graded · score not finalized"));
    const explanation = element("div", "score-explanation");
    explanation.append(element("strong", "", state.dirty ? "Unsaved changes" : accepted ? "Accepted grader score" : finalized ? "Manually reviewed" : "Optional human review"));
    explanation.append(element("p", "", accepted ? `All marks were combined from the saved model assessment. ${graderPolicyLabel(accepted)}.${accepted.provisional ? " This remains a provisional model estimate." : ""}` : finalized ? "This score reflects the parts and maximum marks you confirmed for this exam." : "Edit marks if needed, then save your review. The automatic score remains separate."));
    container.append(score, explanation);
    renderAcceptedGraderScore();
  }
  function renderAcceptedGraderScore() {
    const banner = $("finalized-grader-score"); banner.replaceChildren();
    const source = acceptedGraderSource(); const summary = state.run?.grading?.summary;
    banner.hidden = !source || !state.run?.grading?.finalized || state.dirty;
    if (banner.hidden) return;
    banner.append(element("strong", "", `Finalized grader score · ${quantity(summary?.percent)}% · ${quantity(summary?.points)} / ${quantity(summary?.max_points)} points`),
      element("p", "", `${source.model || "Configured grader"} · ${graderPolicyLabel(source)}${source.provisional ? " · provisional model estimate" : ""}. Human review was not performed by accepting this score.`));
  }
  function dirty() {
    if (!state.dirty) errorAt("grade-error");
    state.dirty = true; $("finalize-grading").checked = false;
    $("save-status").textContent = "Unsaved changes · manual grading stays local";
    renderSummary(); syncControls();
  }
  function inputField(labelText, value, type, onChange) {
    const label = element("label", "", labelText);
    const input = element("input"); input.type = type || "text"; input.value = value ?? "";
    input.addEventListener("input", () => onChange(input.value)); label.append(input);
    return {label, input};
  }
  function partLabel(item) {
    const problem = item.problem ? `Problem ${item.problem}` : "Unlabelled problem";
    return item.subproblem ? `${problem} · ${item.subproblem}` : problem;
  }
  function previewableImages(images) {
    return (Array.isArray(images) ? images : []).filter((item) => item && ["image/png", "image/jpeg"].includes(item.mime_type)
      && typeof item.data_url === "string" && item.data_url.startsWith(`data:${item.mime_type};base64,`)
      && /^data:image\/(png|jpeg);base64,[A-Za-z0-9+/]+={0,2}$/.test(item.data_url));
  }
  function imageGallery(images, title = "Saved question diagrams") {
    const valid = previewableImages(images); if (!valid.length) return null;
    const gallery = element("details", "question-image-gallery");
    gallery.append(element("summary", "", `${title} · ${valid.length} ${valid.length === 1 ? "image" : "images"}`));
    const grid = element("div", "question-image-grid");
    valid.forEach((item, index) => {
      const figure = element("figure", "question-image");
      const label = typeof item.path === "string" && item.path ? item.path : `Diagram ${index + 1}`;
      const picture = element("img"); picture.src = item.data_url; picture.alt = label; picture.loading = "lazy"; picture.decoding = "async";
      picture.addEventListener("error", () => { picture.hidden = true; figure.append(element("p", "field-hint", "This saved image could not be displayed.")); }, {once: true});
      figure.append(picture, element("figcaption", "", label)); grid.append(figure);
    });
    gallery.append(grid); return gallery;
  }
  function pageList(text, count, allowEmpty = false) {
    const value = text.trim().replaceAll("–", "-").replaceAll("—", "-");
    if (!value && allowEmpty) return [];
    if (!value || !Number.isInteger(count) || count < 1) throw new Error("Choose a PDF and enter its page numbers.");
    const pages = new Set();
    for (const part of value.split(",")) {
      const match = part.trim().match(/^(\d+)(?:\s*-\s*(\d+))?$/);
      if (!match) throw new Error("Use page numbers or ranges, for example 1–3, 5.");
      const first = Number(match[1]); const last = Number(match[2] || match[1]);
      if (!Number.isSafeInteger(first) || !Number.isSafeInteger(last) || first < 1 || last < first || last > count) throw new Error(`Pages must be between 1 and ${count}, with ranges in ascending order.`);
      if (last - first >= 8) throw new Error("Choose at most 8 pages at a time.");
      for (let page = first; page <= last; page++) pages.add(page);
      if (pages.size > 8) throw new Error("Choose at most 8 pages at a time.");
    }
    return [...pages].sort((a, b) => a - b);
  }
  function pdfDocumentFor(source) { return source === "solution" ? state.pdf.solution : state.pdf.document; }
  function pdfChanged() { state.pdf.dirty = true; $("pdf-plan-status").textContent = "Unsaved page groups · save locally or start a run"; }
  function syncPDFControls() {
    const pdf = state.pdf; const locked = pdf.loading || state.saving;
    $("pdf-load-folder").disabled = locked;
    $("pdf-document").disabled = locked; $("pdf-solution-document").disabled = locked;
    $("pdf-add-batch").disabled = locked || !pdf.document;
    $("pdf-save-plan").disabled = locked || !pdf.document;
    $("pdf-run-button").disabled = locked || startingBlocked() || state.demoOnly || !pdf.document || !pdf.batches.length;
    $("pdf-load-models").disabled = state.demoOnly || state.loadingModels;
    $("pdf-run-button").textContent = atCapacity() ? "4 runs active" : "Run page groups ↗";
    $("pdf-batches").querySelectorAll("button,input").forEach((node) => { node.disabled = locked; });
    $("pdf-preview-button").disabled = pdf.previewLoading || pdf.loading || !pdfDocumentFor($("pdf-preview-source").value);
    $("pdf-preview-source").querySelector('[value="solution"]').disabled = !pdf.solution;
    const document = pdfDocumentFor($("pdf-preview-source").value); const last = Math.max(0, ...pdf.previewPages);
    $("pdf-preview-prev").disabled = pdf.previewLoading || !document || !pdf.previewPages.length || Math.min(...pdf.previewPages) <= 1;
    $("pdf-preview-next").disabled = pdf.previewLoading || !document || last >= document.page_count;
    $("pdf-page-preview").querySelectorAll("input").forEach((node) => { node.disabled = locked || !pdf.batches.length; });
  }
  async function openPDF() {
    if (!state.pdfMode && !(await canLeave())) return;
    if (!state.pdfMode && state.run) renderRun(state.run, true);
    ++state.viewVersion; state.pdfMode = true; renderExam(); closeSidebar(); $("main-scroll").scrollTop = 0;
    $("pdf-folder").focus();
    if (!state.pdf.libraryLoaded && !state.pdf.loading) {
      state.pdf.loading = true; syncPDFControls();
      try {
        const library = await api("/api/pdf-library"); state.pdf.documents = library.documents || []; state.pdf.libraryLoaded = true;
        $("pdf-folder").value = library.folder || ""; renderPDFDocuments();
      } catch (error) { errorAt("pdf-error", error.message); }
      finally { state.pdf.loading = false; syncPDFControls(); }
    }
  }
  function renderPDFDocuments() {
    const pdf = state.pdf;
    for (const [id, selected, empty] of [["pdf-document", pdf.document?.id, "Choose an exam PDF"], ["pdf-solution-document", pdf.solution?.id, "No solution PDF"]]) {
      const select = $(id); select.replaceChildren(); const placeholder = element("option", "", empty); placeholder.value = ""; select.append(placeholder);
      pdf.documents.forEach((document) => { const option = element("option", "", document.filename || document.title); option.value = document.id; select.append(option); });
      select.value = selected || "";
    }
    $("pdf-setup").hidden = !pdf.documents.length;
    $("pdf-document-meta").textContent = pdf.document ? `${pdf.document.page_count} pages` : "";
    $("pdf-solution-meta").textContent = pdf.solution ? `${pdf.solution.page_count} pages · only sent to the grader` : "Only sent to the grader.";
    const warnings = (Array.isArray(pdf.document?.warnings) ? pdf.document.warnings : []).filter((warning) => typeof warning === "string");
    $("pdf-document-warnings").textContent = warnings.join(" "); $("pdf-document-warnings").hidden = !warnings.length;
    syncPDFControls();
  }
  function newPDFBatch() {
    const used = new Set(state.pdf.batches.map((batch) => batch.id)); let id;
    do { id = `batch_${++state.pdf.sequence}`; } while (used.has(id));
    return {id, label: `Problem ${state.pdf.batches.length + 1}`, pages: "", solution_pages: ""};
  }
  function renderPDFBatches() {
    const pdf = state.pdf; const container = $("pdf-batches"); container.replaceChildren();
    const selected = $("pdf-preview-batch").value; $("pdf-preview-batch").replaceChildren();
    pdf.batches.forEach((batch) => {
      const card = element("section", "pdf-batch"); card.dataset.batchId = batch.id;
      const fields = element("div", "pdf-batch-fields");
      const label = inputField("Group label", batch.label, "text", (value) => { batch.label = value; pdfChanged(); const option = [...$("pdf-preview-batch").options].find((entry) => entry.value === batch.id); if (option) option.textContent = value || "Unnamed group"; }); label.input.maxLength = 80; label.input.dataset.field = "label";
      const pages = inputField("Exam pages", batch.pages, "text", (value) => { batch.pages = value; pdfChanged(); renderPDFPreview(); }); pages.input.placeholder = "1–3, 5"; pages.input.dataset.field = "pages";
      const solutions = inputField("Solution pages · grading only", batch.solution_pages, "text", (value) => { batch.solution_pages = value; pdfChanged(); renderPDFPreview(); }); solutions.input.placeholder = "Optional"; solutions.input.dataset.field = "solution_pages";
      fields.append(label.label, pages.label, solutions.label); card.append(fields);
      const actions = element("div", "pdf-batch-actions");
      for (const [source, caption] of [["exam", "Preview exam pages"], ["solution", "Preview solution pages"]]) {
        const button = element("button", "text-button", caption); button.type = "button";
        button.addEventListener("click", () => { $("pdf-preview-source").value = source; $("pdf-preview-batch").value = batch.id; $("pdf-preview-range").value = batch[source === "solution" ? "solution_pages" : "pages"] || "1"; previewPDF(); }); actions.append(button);
      }
      const remove = element("button", "text-button", "Remove group"); remove.type = "button";
      remove.addEventListener("click", () => { pdf.batches = pdf.batches.filter((item) => item.id !== batch.id); pdfChanged(); renderPDFBatches(); }); actions.append(remove); card.append(actions); container.append(card);
      const option = element("option", "", batch.label || "Unnamed group"); option.value = batch.id; $("pdf-preview-batch").append(option);
    });
    if (pdf.batches.some((batch) => batch.id === selected)) $("pdf-preview-batch").value = selected;
    renderPDFPreview(); syncPDFControls();
  }
  function renderPDFPreview() {
    const pdf = state.pdf; const container = $("pdf-page-preview"); container.replaceChildren();
    const source = $("pdf-preview-source").value; const document = pdfDocumentFor(source); const field = source === "solution" ? "solution_pages" : "pages";
    const batch = pdf.batches.find((item) => item.id === $("pdf-preview-batch").value);
    let selected = []; try { selected = pageList(batch?.[field] || "", document?.page_count, true); } catch (_) { /* Invalid range remains editable. */ }
    pdf.images.forEach((image, index) => {
      if (!previewableImages([image]).length) return;
      const page = pdf.previewPages[index]; const card = element("label", "pdf-page-card");
      const heading = element("span", "check-label"); const checkbox = element("input"); checkbox.type = "checkbox"; checkbox.checked = selected.includes(page); checkbox.disabled = !batch || pdf.loading;
      checkbox.setAttribute("aria-label", `Add ${source === "solution" ? "solution" : "exam"} page ${page} to ${batch?.label || "a group"}`);
      checkbox.addEventListener("change", () => {
        if (!batch) return;
        try {
          const current = new Set(pageList(batch[field], document.page_count, true)); if (checkbox.checked) current.add(page); else current.delete(page);
          if (current.size > 8) throw new Error("A group can contain at most 8 pages from each document.");
          batch[field] = [...current].sort((a, b) => a - b).join(", "); pdfChanged(); errorAt("pdf-error"); renderPDFBatches();
        } catch (error) { checkbox.checked = !checkbox.checked; errorAt("pdf-error", error.message); }
      });
      heading.append(checkbox, element("span", "", `Page ${page}`)); const picture = element("img"); picture.src = image.data_url; picture.alt = `${source === "solution" ? "Solution" : "Exam"} page ${page}`; picture.loading = "lazy";
      card.append(heading, picture); container.append(card);
    });
    if (!container.children.length) container.append(element("p", "field-hint", pdf.previewLoading ? "Rendering the selected pages locally…" : "Choose a document and preview its pages."));
  }
  async function previewPDF() {
    const pdf = state.pdf; const source = $("pdf-preview-source").value; const document = pdfDocumentFor(source); let pages;
    const version = ++pdf.previewVersion; errorAt("pdf-error");
    try { pages = pageList($("pdf-preview-range").value, document?.page_count); }
    catch (error) { pdf.previewLoading = false; pdf.images = []; pdf.previewPages = []; $("pdf-preview-status").textContent = ""; renderPDFPreview(); syncPDFControls(); errorAt("pdf-error", error.message); return; }
    pdf.previewLoading = true; pdf.images = []; pdf.previewPages = pages; renderPDFPreview(); syncPDFControls();
    try {
      const result = await api("/api/pdf-preview", {document_id: document.id, pages});
      if (version !== pdf.previewVersion) return;
      if (!Array.isArray(result.images) || result.images.length !== pages.length || result.images.some((image) => !previewableImages([image]).length)) throw new Error("The local server returned an invalid page preview.");
      pdf.images = result.images; $("pdf-preview-status").textContent = `${source === "solution" ? "Solutions" : "Exam"} · pages ${pages.join(", ")} of ${document.page_count}`;
      $("pdf-preview-panel").open = true;
    } catch (error) { if (version === pdf.previewVersion) errorAt("pdf-error", error.message); }
    finally { if (version === pdf.previewVersion) { pdf.previewLoading = false; renderPDFPreview(); syncPDFControls(); } }
  }
  async function selectPDFDocument(id) {
    const pdf = state.pdf; if (!id) { $("pdf-document").value = pdf.document?.id || ""; return; } if (id === pdf.document?.id) return;
    if (!(await canLeave(true))) { $("pdf-document").value = pdf.document?.id || ""; return; }
    pdf.loading = true; syncPDFControls(); errorAt("pdf-error");
    try {
      const document = await api(`/api/pdf-documents/${encodeURIComponent(id)}`);
      const plan = document.plan; let solution = null;
      if (plan?.solution_document_id && pdf.documents.some((item) => item.id === plan.solution_document_id)) solution = await api(`/api/pdf-documents/${encodeURIComponent(plan.solution_document_id)}`);
      pdf.document = document; pdf.solution = solution;
      pdf.batches = (plan?.batches || []).map((batch) => ({id: batch.id, label: batch.label, pages: (batch.pages || []).join(", "), solution_pages: (batch.solution_pages || []).join(", ")}));
      if (!pdf.batches.length) pdf.batches.push(newPDFBatch());
      pdf.dirty = false; $("pdf-plan-status").textContent = plan ? "Saved page groups loaded." : "Page groups stay local; saving makes no model request.";
      $("pdf-preview-source").value = "exam"; $("pdf-preview-range").value = `1-${Math.min(8, document.page_count)}`;
      pdf.images = []; pdf.previewPages = []; renderPDFDocuments(); renderPDFBatches(); await previewPDF();
    } catch (error) { errorAt("pdf-error", error.message); $("pdf-document").value = pdf.document?.id || ""; }
    finally { pdf.loading = false; syncPDFControls(); }
  }
  function pdfPayload() {
    const pdf = state.pdf;
    if (!pdf.document || !pdf.batches.length) throw new Error("Choose an exam PDF and add at least one page group.");
    return {document_id: pdf.document.id, solution_document_id: pdf.solution?.id || null,
      batches: pdf.batches.map((batch) => {
        if (!batch.label.trim() || batch.label.length > 80) throw new Error("Give every page group a label of at most 80 characters.");
        if (batch.solution_pages.trim() && !pdf.solution) throw new Error("Choose a solutions PDF before assigning solution pages.");
        return {id: batch.id, label: batch.label.trim(), pages: pageList(batch.pages, pdf.document.page_count), solution_pages: pageList(batch.solution_pages, pdf.solution?.page_count, true)};
      })};
  }
  async function savePDFPlan(startRun = false) {
    const pdf = state.pdf; if (pdf.loading || (startRun && (startingBlocked() || state.demoOnly))) return;
    errorAt("pdf-error"); let payload;
    try { payload = pdfPayload(); } catch (error) { errorAt("pdf-error", error.message); return; }
    if (startRun && !settingsValid()) { $("settings-dialog").showModal(); return; }
    if (startRun && !(await canLeave())) return;
    const overlap = payload.batches.flatMap((batch) => batch.pages);
    const submitted = {title: pdf.document.title || pdf.document.filename, model: $("pdf-solver-model").value.trim(),
      originVersion: state.viewVersion, originPDF: pdf.document.id, pdfSnapshot: JSON.stringify(payload)};
    pdf.loading = true; if (startRun) state.submitting = true; syncControls();
    try {
      await api("/api/pdf-plan", payload); pdf.dirty = false;
      pdf.document.warnings = []; renderPDFDocuments();
      $("pdf-plan-status").textContent = overlap.length !== new Set(overlap).size ? "Saved locally. Some exam pages appear in several groups; keep overlaps only when they provide shared context." : "Page groups saved locally.";
      if (startRun) {
        const result = await api("/api/pdf-run", {...payload, model: submitted.model, reasoning_effort: $("reasoning-effort").value || null});
        trackJob({id: result.job_id, kind: "pdf", ...submitted, stage: "Starting PDF page groups · up to 4 at once…"});
      }
    } catch (error) { errorAt("pdf-error", error.message); }
    finally { pdf.loading = false; if (startRun) state.submitting = false; syncControls(); }
  }
  function renderExamImages(exam) {
    const container = $("exam-image-preview"); container.replaceChildren();
    const byId = new Map((exam.structured_questions?.questions || []).map((question) => [question.question_id, question]));
    Object.entries(exam.question_images || {}).forEach(([id, images]) => {
      const question = byId.get(id);
      const gallery = imageGallery(images, question ? `${partLabel(question)} · diagrams` : `Question ${id} · diagrams`);
      if (gallery) container.append(gallery);
    });
    container.hidden = !container.children.length;
  }
  function emptyRunSolutionPages() {
    return {runId: null, document: null, documents: [], groups: [], ranges: {}, matchingPdf: null, useMatchingPdf: true, loaded: false, libraryLoaded: false, loading: false, libraryLoading: false, documentLoading: false, saving: false, dirty: false, saved: false, images: [], previewPages: [], previewLoading: false, previewVersion: 0, setupVersion: 0, setups: []};
  }
  function resetRunSolutionPages() {
    closeSolutionPageSetups();
    state.solutionPages.previewVersion++;
    state.solutionPages = emptyRunSolutionPages();
    $("run-solution-panel").open = false;
    $("run-solution-preview-status").textContent = "";
    $("run-solution-status").textContent = "Saving makes no model request. Start a new assessment to use these pages; existing assessment retries keep their original materials.";
    errorAt("run-solution-error"); renderRunSolutionPages();
  }
  function solutionPagesPending() {
    const pages = state.solutionPages;
    return pages.dirty || pages.saving || pages.loading || pages.libraryLoading || pages.documentLoading;
  }
  function solutionPagesLocked() {
    const pages = state.solutionPages;
    return !state.canAttachSolutionPages || state.demoOnly || !assessmentAllowed() || currentAssessmentActive() || currentSolverActive() || state.saving || state.submitting || state.deletingRuns || pages.loading || pages.libraryLoading || pages.documentLoading || pages.saving;
  }
  function solutionPagesForAnswer(id) {
    const pages = state.solutionPages;
    return pages.groups.some((group) => group.answer_ids.includes(id) && (pages.ranges[group.id] || "").trim());
  }
  function syncSolutionMaterialModes() {
    document.querySelectorAll(".assessment-material-details>summary[data-answer-id]").forEach((summary) => {
      const item = state.materials.find((entry) => entry.answer_id === summary.dataset.answerId);
      if (item) summary.textContent = assessmentMode(item);
    });
  }
  function runSolutionChanged() {
    state.solutionPages.dirty = true; errorAt("run-solution-error");
    $("run-solution-status").textContent = "Unsaved solution pages · save or discard before grading. Existing assessment retries keep their original materials.";
    syncSolutionMaterialModes(); syncControls();
  }
  function syncRunSolutionControls() {
    const pages = state.solutionPages; const locked = solutionPagesLocked();
    const visible = assessmentAllowed();
    $("run-solution-panel").hidden = !visible;
    $("run-solution-panel").querySelectorAll("input, select, button").forEach((node) => { node.disabled = locked; });
    $("run-solution-groups").querySelectorAll("input, button").forEach((node) => { node.disabled = locked || !pages.document; });
    $("run-solution-save").disabled = locked || !pages.document || !pages.dirty || !Object.values(pages.ranges).some((value) => value.trim());
    $("run-solution-reuse").disabled = locked || !pages.loaded;
    $("run-solution-discard").hidden = !pages.dirty;
    $("run-solution-preview-button").disabled = locked || pages.previewLoading || !pages.document;
    $("run-solution-preview-prev").disabled = locked || pages.previewLoading || !pages.document || !pages.previewPages.length || Math.min(...pages.previewPages) <= 1;
    $("run-solution-preview-next").disabled = locked || pages.previewLoading || !pages.document || Math.max(0, ...pages.previewPages) >= pages.document.page_count;
    $("run-solution-page-preview").querySelectorAll("input").forEach((node) => { node.disabled = locked || !pages.groups.length; });
    $("run-solution-availability").textContent = !state.canAttachSolutionPages ? "Solution page selection will be available after the local server restarts."
      : state.demoOnly ? "Solution PDF attachment is disabled in synthetic demo mode."
      : pages.loading ? "Loading this run’s solution page selections…"
      : pages.saving ? "Saving solution pages locally…"
      : currentAssessmentActive() || currentSolverActive() ? "Wait for this run’s current request to finish before changing solution pages."
      : pages.dirty && !Object.values(pages.ranges).some((value) => value.trim()) ? "Select solution pages for at least one problem."
      : pages.saved ? "Saved solution pages are ready for a new assessment."
      : pages.document ? "Solution pages already supplied with this run are shown below. Save any changes before grading."
      : "You can add solution pages now, even if none were supplied before solving.";
  }
  function renderRunSolutionDocuments() {
    const pages = state.solutionPages; const select = $("run-solution-document");
    select.replaceChildren(); const empty = element("option", "", "Choose a solutions PDF"); empty.value = ""; select.append(empty);
    const documents = pages.documents.slice();
    if (pages.document && !documents.some((item) => item.id === pages.document.id)) documents.unshift(pages.document);
    documents.forEach((item) => { const option = element("option", "", item.filename || item.title || "Solutions PDF"); option.value = item.id; select.append(option); });
    select.value = pages.document?.id || "";
    $("run-solution-document-meta").textContent = pages.document ? `${pages.document.page_count} pages · grading only` : pages.libraryLoaded && !documents.length ? "No PDFs found. Open your local exams folder above." : "Only sent to the grader.";
  }
  function renderRunSolutionPages() {
    const pages = state.solutionPages; renderRunSolutionDocuments();
    const groups = $("run-solution-groups"); groups.replaceChildren();
    const selector = $("run-solution-preview-group"); const selected = selector.value; selector.replaceChildren();
    pages.groups.forEach((group) => {
      const option = element("option", "", group.label); option.value = group.id; selector.append(option);
      const row = element("div", "run-solution-group"); row.dataset.groupId = group.id;
      const field = inputField(`${group.label} · solution pages`, pages.ranges[group.id] || "", "text", (value) => { pages.ranges[group.id] = value; runSolutionChanged(); renderRunSolutionPreview(); });
      field.input.placeholder = "Optional · for example 2–3, 5"; field.input.dataset.groupId = group.id;
      if (group.answer_ids.length > 1) field.label.append(element("span", "field-hint", `Used for all ${group.answer_ids.length} returned subparts in this group.`));
      const preview = element("button", "text-button", "Preview / select pages"); preview.type = "button";
      preview.addEventListener("click", () => { selector.value = group.id; $("run-solution-preview-range").value = pages.ranges[group.id] || "1"; previewRunSolutions(); });
      row.append(field.label, preview); groups.append(row);
    });
    if (pages.groups.some((group) => group.id === selected)) selector.value = selected;
    $("run-solution-preview-panel").hidden = !pages.document || !pages.groups.length;
    renderRunSolutionPreview(); syncRunSolutionControls(); syncSolutionMaterialModes();
  }
  function setMatchingSolution(pages, selection) {
    pages.matchingPdf = typeof selection.matching_official_pdf === "string" && !selection.assignments?.length
      ? selection.matching_official_pdf : null;
  }
  function hasEnteredSolution() { return state.materials.some((item) => item.reference_solution?.trim()); }
  function matchingSolutionEnabled() {
    return !!state.solutionPages.matchingPdf && state.solutionPages.useMatchingPdf
      && !pythonPipeline(state.run?.solver_pipeline) && !hasEnteredSolution();
  }
  async function refreshMatchingSolution() {
    const pages = state.solutionPages, runId = state.run?.id;
    if (!runId || pages.runId !== runId || !pages.loaded) return;
    pages.matchingPdf = null; pages.loading = true; syncAssessmentControls();
    try {
      const selection = await api(`/api/run-solution-pages/${encodeURIComponent(runId)}`);
      if (state.solutionPages === pages && state.run?.id === runId) setMatchingSolution(pages, selection);
    } finally {
      if (state.solutionPages === pages) {
        pages.loading = false; syncAssessmentControls(); syncSolutionMaterialModes();
      }
    }
  }
  function applyRunSolutionSelection(selection, {draft = false} = {}) {
    const pages = state.solutionPages;
    pages.runId = selection.run_id; pages.document = selection.document || null;
    pages.groups = (selection.groups || []).map((group) => ({id: group.id, label: group.label || group.id, answer_ids: group.answer_ids || []}));
    const byAnswer = new Map((selection.assignments || []).map((item) => [item.answer_id, item.pages || []]));
    pages.ranges = Object.fromEntries(pages.groups.map((group) => [group.id, [...new Set(group.answer_ids.flatMap((id) => byAnswer.get(id) || []))].sort((a, b) => a - b).join(", ")]));
    pages.loaded = true; pages.saved = selection.saved === true; pages.dirty = draft;
    setMatchingSolution(pages, selection);
    pages.images = []; pages.previewPages = []; pages.previewLoading = false; ++pages.previewVersion;
    $("run-solution-preview-range").value = pages.document ? `1-${Math.min(8, pages.document.page_count)}` : "1";
    $("run-solution-preview-status").textContent = ""; renderRunSolutionPages();
  }
  function closeSolutionPageSetups() {
    const pages = state.solutionPages;
    pages.setupVersion++; pages.setups = [];
    const dialog = $("solution-page-setup-dialog");
    if (dialog.open) dialog.close();
  }
  async function openSolutionPageSetups() {
    const pages = state.solutionPages;
    if (solutionPagesLocked() || !pages.loaded) return;
    const version = ++pages.setupVersion;
    const select = $("solution-page-setup-select");
    select.replaceChildren(); select.disabled = $("apply-solution-page-setup").disabled = true;
    $("solution-page-setup-status").textContent = "Looking for saved page assignments for this exam…";
    errorAt("solution-page-setup-error");
    $("solution-page-setup-dialog").showModal();
    try {
      const {setups} = await api(`/api/run-solution-page-setups/${encodeURIComponent(pages.runId)}`);
      if (state.solutionPages !== pages || version !== pages.setupVersion) return;
      pages.setups = setups;
      for (const setup of setups) {
        const label = `${datetime(setup.created_at)} · ${setup.model} · ${setup.document.filename} · ${setup.group_count}/${pages.groups.length} groups`;
        const option = element("option", "", label);
        option.value = setup.source_run_id; select.append(option);
      }
      select.disabled = $("apply-solution-page-setup").disabled = !setups.length;
      $("solution-page-setup-status").textContent = setups.length
        ? "Review and save the loaded page ranges for this run."
        : "No other run of this exam version has matching saved page assignments.";
    } catch (error) {
      if (state.solutionPages !== pages || version !== pages.setupVersion) return;
      $("solution-page-setup-status").textContent = "";
      errorAt("solution-page-setup-error", error.message);
    }
  }
  function loadSolutionPageSetup() {
    const pages = state.solutionPages;
    if (solutionPagesLocked()) return;
    const chosen = pages.setups.find((item) => item.source_run_id === $("solution-page-setup-select").value);
    if (!chosen || (pages.dirty && !window.confirm("Replace the unsaved solution page selections?"))) return;
    errorAt("run-solution-error");
    applyRunSolutionSelection({run_id: pages.runId, groups: pages.groups,
      document: chosen.document, assignments: chosen.assignments}, {draft: true});
    $("run-solution-status").textContent = `Loaded ${chosen.group_count} of ${pages.groups.length} groups. Review the ranges and click Save solution pages.`;
    closeSolutionPageSetups();
    syncControls();
  }
  async function loadRunSolutionPages(force = false) {
    if (!state.canAttachSolutionPages || !assessmentAllowed()) return;
    const pages = state.solutionPages; const runId = state.run.id;
    if (pages.loading || pages.saving || (!force && pages.loaded && pages.runId === runId)) return;
    pages.runId = runId; pages.loading = true; syncControls(); errorAt("run-solution-error");
    try {
      const selection = await api(`/api/run-solution-pages/${encodeURIComponent(runId)}`);
      if (state.solutionPages !== pages || state.run?.id !== runId) return;
      applyRunSolutionSelection(selection);
    } catch (error) { if (state.solutionPages === pages && state.run?.id === runId) errorAt("run-solution-error", error.message); }
    finally { if (state.solutionPages === pages && state.run?.id === runId) { pages.loading = false; syncControls(); if (pages.loaded && $("run-solution-panel").open && !pages.libraryLoaded && !pages.libraryLoading) loadRunSolutionLibrary(); } }
  }
  async function loadRunSolutionLibrary(folder = null, refreshMatch = false) {
    const pages = state.solutionPages; if (solutionPagesLocked()) return;
    if (folder !== null && !folder.trim()) { errorAt("run-solution-error", "Enter a local folder path."); return; }
    pages.libraryLoading = true; syncControls(); errorAt("run-solution-error");
    try {
      const library = await api(folder === null ? "/api/pdf-library" : "/api/pdf-folder", folder === null ? undefined : {folder: folder.trim()});
      if (state.solutionPages !== pages) return;
      pages.documents = library.documents || []; pages.libraryLoaded = true;
      $("run-solution-folder").value = library.folder || folder || "";
      if (folder !== null) state.pdf.libraryLoaded = false;
      renderRunSolutionDocuments();
      if (folder !== null || refreshMatch) await refreshMatchingSolution();
    } catch (error) { if (state.solutionPages === pages) errorAt("run-solution-error", error.message); }
    finally { if (state.solutionPages === pages) { pages.libraryLoading = false; syncControls(); } }
  }
  async function selectRunSolutionDocument(id) {
    const pages = state.solutionPages;
    if (solutionPagesLocked() || !id || id === pages.document?.id) { $("run-solution-document").value = pages.document?.id || ""; return; }
    pages.documentLoading = true; ++pages.previewVersion; pages.images = []; pages.previewPages = []; pages.previewLoading = false; syncControls(); errorAt("run-solution-error");
    try {
      const document = await api(`/api/pdf-documents/${encodeURIComponent(id)}`);
      if (state.solutionPages !== pages) return;
      pages.document = document; pages.ranges = Object.fromEntries(pages.groups.map((group) => [group.id, ""]));
      $("run-solution-preview-range").value = `1-${Math.min(8, document.page_count)}`;
      $("run-solution-preview-status").textContent = ""; runSolutionChanged(); renderRunSolutionPages();
    } catch (error) { if (state.solutionPages === pages) { errorAt("run-solution-error", error.message); renderRunSolutionDocuments(); } }
    finally { if (state.solutionPages === pages) { pages.documentLoading = false; syncControls(); } }
  }
  function renderRunSolutionPreview() {
    const pages = state.solutionPages; const container = $("run-solution-page-preview"); container.replaceChildren();
    const group = pages.groups.find((item) => item.id === $("run-solution-preview-group").value);
    let selected = []; try { selected = pageList(pages.ranges[group?.id] || "", pages.document?.page_count, true); } catch (_) { /* Keep invalid ranges editable. */ }
    pages.images.forEach((image, index) => {
      if (!previewableImages([image]).length) return;
      const page = pages.previewPages[index]; const card = element("label", "pdf-page-card");
      const heading = element("span", "check-label"); const checkbox = element("input"); checkbox.type = "checkbox"; checkbox.checked = selected.includes(page); checkbox.disabled = solutionPagesLocked() || !group;
      checkbox.setAttribute("aria-label", `Assign solution page ${page} to ${group?.label || "a problem"}`);
      checkbox.addEventListener("change", () => {
        if (!group || solutionPagesLocked()) return;
        try {
          const current = new Set(pageList(pages.ranges[group.id] || "", pages.document.page_count, true));
          if (checkbox.checked) current.add(page); else current.delete(page);
          if (current.size > 8) throw new Error("Choose at most 8 solution pages per problem.");
          pages.ranges[group.id] = [...current].sort((a, b) => a - b).join(", "); runSolutionChanged(); renderRunSolutionPages();
        } catch (error) { checkbox.checked = !checkbox.checked; errorAt("run-solution-error", error.message); }
      });
      heading.append(checkbox, element("span", "", `Page ${page}`)); const picture = element("img"); picture.src = image.data_url; picture.alt = `Solution page ${page}`; picture.loading = "lazy";
      card.append(heading, picture); container.append(card);
    });
    if (!container.children.length) container.append(element("p", "field-hint", pages.previewLoading ? "Rendering the selected pages locally…" : "Preview pages, then tick the pages belonging to the selected problem."));
  }
  async function previewRunSolutions() {
    if (solutionPagesLocked() || !state.solutionPages.document) return;
    const pages = state.solutionPages; const document = pages.document; const version = ++pages.previewVersion; let selected;
    errorAt("run-solution-error");
    try { selected = pageList($("run-solution-preview-range").value, document.page_count); }
    catch (error) { pages.images = []; pages.previewPages = []; pages.previewLoading = false; $("run-solution-preview-status").textContent = ""; renderRunSolutionPreview(); syncRunSolutionControls(); errorAt("run-solution-error", error.message); return; }
    pages.previewLoading = true; pages.images = []; pages.previewPages = selected; renderRunSolutionPreview(); syncRunSolutionControls();
    try {
      const result = await api("/api/pdf-preview", {document_id: document.id, pages: selected});
      if (state.solutionPages !== pages || version !== pages.previewVersion || pages.document?.id !== document.id) return;
      if (!Array.isArray(result.images) || result.images.length !== selected.length || result.images.some((image) => !previewableImages([image]).length)) throw new Error("The local server returned an invalid page preview.");
      pages.images = result.images; $("run-solution-preview-status").textContent = `Solutions · pages ${selected.join(", ")} of ${document.page_count}`;
    } catch (error) { if (state.solutionPages === pages && version === pages.previewVersion) errorAt("run-solution-error", error.message); }
    finally { if (state.solutionPages === pages && version === pages.previewVersion) { pages.previewLoading = false; renderRunSolutionPreview(); syncRunSolutionControls(); } }
  }
  function moveRunSolutionPreview(direction) {
    const pages = state.solutionPages; if (!pages.document) return;
    const first = direction < 0 ? Math.max(1, Math.min(...pages.previewPages) - 8) : Math.max(0, ...pages.previewPages) + 1;
    $("run-solution-preview-range").value = `${first}-${Math.min(pages.document.page_count, first + 7)}`; previewRunSolutions();
  }
  async function saveRunSolutionPages() {
    const pages = state.solutionPages; if (solutionPagesLocked() || !pages.document || !pages.dirty) return;
    errorAt("run-solution-error"); let assignments;
    try {
      assignments = pages.groups.flatMap((group) => {
        const selected = pageList(pages.ranges[group.id] || "", pages.document.page_count, true);
        return selected.length ? group.answer_ids.map((id) => ({answer_id: id, pages: selected})) : [];
      });
      if (!assignments.length) throw new Error("Select solution pages for at least one problem.");
    } catch (error) { errorAt("run-solution-error", error.message); return; }
    const runId = state.run.id; const documentId = pages.document.id; pages.saving = true; syncControls();
    try {
      const selection = await api("/api/run-solution-pages", {run_id: runId, document_id: documentId,
        document_sha256: pages.document.sha256, assignments});
      if (state.solutionPages !== pages || state.run?.id !== runId || pages.document?.id !== documentId) return;
      applyRunSolutionSelection(selection);
      $("run-solution-status").textContent = "Saved. Start a new assessment to use these pages. Retrying an existing assessment keeps its original materials.";
    } catch (error) { if (state.solutionPages === pages && state.run?.id === runId) errorAt("run-solution-error", error.message); }
    finally { if (state.solutionPages === pages && state.run?.id === runId) { pages.saving = false; syncControls(); } }
  }
  function hasStructuredRun() {
    return Array.isArray(solverQuestions(state.run)?.questions) || state.structured?.available === true;
  }
  function isTestAssessment(assessment) { return assessment?.kind === "test"; }
  function latestGrading() { return state.assessments.find((assessment) => !isTestAssessment(assessment)); }
  function latestExamScore() { return latestGrading()?.exam_score || null; }
  function completeGraderScore(assessment = latestGrading()) {
    const score = assessment?.exam_score;
    return !!assessment && !isTestAssessment(assessment) && assessment.status === "complete" && score?.status === "complete"
      && Number.isFinite(score.points) && Number.isFinite(score.max_points) && score.max_points > 0 && score.points >= 0 && score.points <= score.max_points
      && Number.isFinite(score.percent) && score.percent >= 0 && score.percent <= 100
      && Number.isInteger(score.total) && score.total > 0 && Array.isArray(score.items) && score.items.length === score.total
      && score.items.every((item) => Number.isFinite(item.points) && Number.isFinite(item.max_points) && item.max_points > 0 && item.points >= 0 && item.points <= item.max_points);
  }
  function acceptGraderScoreBlocked() {
    return !state.run || !state.canAcceptGraderScore || state.loading || state.saving || state.submitting || state.deletingRuns
      || state.assessmentLoading || state.run.status === "running" || currentAssessmentActive() || currentSolverActive()
      || solutionPagesPending() || !completeGraderScore();
  }
  function acceptedScoreContextMatches(pending) {
    return pending && state.viewVersion === pending.version && state.run?.id === pending.runId
      && (state.run.grading?.revision || 0) === pending.revision && latestGrading()?.id === pending.assessmentId
      && JSON.stringify(state.draft) === pending.draftSnapshot && state.dirty === pending.dirty;
  }
  function syncAcceptedGraderScore() {
    const assessment = latestGrading(); const score = assessment?.exam_score;
    const accepted = !state.dirty && isFinal(state.run) && acceptedGraderSource()?.assessment_id === assessment?.id;
    const button = $("accept-grader-score"); button.hidden = !assessment;
    button.disabled = acceptGraderScoreBlocked() || accepted;
    button.textContent = accepted ? "Grader score finalized" : "Use grader score as final";
    const hint = $("accept-grader-score-hint"); hint.hidden = !assessment;
    hint.textContent = !state.canAcceptGraderScore ? "Finalizing the grader score is available after the local server update loads. Refresh afterward."
      : accepted ? "All marks from this assessment are saved as the final score. You can still edit them in Human review."
      : !completeGraderScore() ? "A complete exam score is needed before it can be finalized. Retry any failed or unfinished grades first."
      : solutionPagesPending() ? "Save or discard solution PDF page changes before finalizing the score."
      : `${quantity(score.points)} / ${quantity(score.max_points)} points (${quantity(score.percent)}%) across all ${score.total} ${gradingUnitLabel(score)}.${estimatedScore(score) ? " Includes estimated point allocations." : ""} Saves the combined score locally; no model request.`;
    $("confirm-accept-grader-score").disabled = state.saving;
    $("cancel-accept-grader-score").disabled = state.saving;
  }
  function requestAcceptGraderScore() {
    if (acceptGraderScoreBlocked()) return;
    const assessment = latestGrading(); const score = assessment.exam_score;
    const pending = {runId: state.run.id, assessmentId: assessment.id, revision: state.run.grading?.revision || 0,
      version: state.viewVersion, draftSnapshot: JSON.stringify(state.draft), dirty: state.dirty};
    state.pendingAcceptedScore = pending; assessmentError();
    const hasSavedMarks = !!state.run.grading?.revision || state.run.grading?.finalized
      || (state.run.grading?.items || []).some((item) => item.points !== null && item.points !== undefined || item.notes?.trim());
    if (state.dirty || hasSavedMarks) {
      $("accept-grader-score-total").textContent = `${quantity(score.points)} / ${quantity(score.max_points)} points · ${quantity(score.percent)}% · all ${score.total} ${gradingUnitLabel(score)}`;
      $("accept-grader-score-copy").textContent = `${assessment.model || "Configured grader"} · ${graderPolicyLabel(score)}. This replaces your current marks with the grader’s combined marks. Saved notes and grading history are preserved.${state.dirty ? " Unsaved manual marks and notes will be discarded." : ""} Other assessment materials and selections stay as they are.`;
      $("accept-grader-score-dialog").showModal();
    } else return acceptGraderScore();
  }
  function cancelAcceptGraderScore() {
    if (state.saving) return;
    state.pendingAcceptedScore = null; $("accept-grader-score-dialog").close();
  }
  async function acceptGraderScore() {
    const pending = state.pendingAcceptedScore;
    if (!acceptedScoreContextMatches(pending) || acceptGraderScoreBlocked()) {
      cancelAcceptGraderScore(); assessmentError("The run or assessment changed. Review the current score, then choose Use grader score as final again."); return;
    }
    const examId = state.exam?.id;
    state.pendingAcceptedScore = null; $("accept-grader-score-dialog").close();
    state.saving = true; syncControls(); assessmentError();
    $("grade-form").querySelectorAll("input, textarea, button").forEach((node) => { node.disabled = true; });
    try {
      const run = await api("/api/exam-assessment-accept", {run_id: pending.runId, assessment_id: pending.assessmentId, revision: pending.revision});
      if (state.viewVersion === pending.version && state.run?.id === pending.runId) {
        renderRun(run); $("save-status").textContent = `Accepted grader score · revision ${run.grading?.revision || 0}`;
        $("grade-form").querySelectorAll("input, textarea, button").forEach((node) => { node.disabled = true; });
      }
      if (examId) {
        const exam = await api(`/api/exams/${encodeURIComponent(examId)}`);
        if (state.viewVersion === pending.version && state.exam?.id === examId) { state.exam = exam; renderExam(); }
      }
      await refreshState();
    } catch (error) {
      if (state.viewVersion === pending.version && state.run?.id === pending.runId) {
        assessmentError(error.message); $("reload-run").hidden = false;
      }
    } finally {
      state.saving = false;
      $("grade-form").querySelectorAll("input, textarea, button").forEach((node) => { node.disabled = false; });
      syncControls();
    }
  }
  // A separate comparison using unchanged binary verdicts, never a substitute
  // for a numeric rubric or a way to invent marks for partial/missing grades.
  function weightedOriginalVerdicts(assessment) {
    const groups = assessment?.grouped_scoring?.groups;
    if (!groups?.length || !estimatedScore(assessment.exam_score)) return null;
    const history = new Map(state.assessments.map((a) => [a.id, a]));
    let original = assessment;
    while (original?.grouped_scoring) {
      history.delete(original.id);
      original = history.get(original.parent_id);
    }
    if (!original || original.status !== "complete" || original.run_id !== state.run.id ||
        isTestAssessment(original)) return null;
    const inventory = original.grading_context?.inventory || [];
    const grades = new Map(original.results.map((r) => [r.question_id, r]));
    const weights = new Map();
    let points = 0, total = 0;
    for (const group of groups) {
      if (group.total_basis !== "printed" || !Number.isFinite(group.total)) return null;
      let sum = 0;
      for (const part of group.allocations) {
        if (!Number.isFinite(part.max_points) || part.max_points < 0 || weights.has(part.question_id)) return null;
        weights.set(part.question_id, part.max_points);
        sum += part.max_points;
      }
      if (Math.abs(sum - group.total) > 1e-8) return null;
      total += group.total;
    }
    if (!total || weights.size !== inventory.length || grades.size !== inventory.length ||
        Math.abs(total - assessment.exam_score.max_points) > 1e-8) return null;
    for (const part of inventory) {
      const grade = grades.get(part.answer_id);
      if (!weights.has(part.question_id) || !grade || grade.points != null ||
          !["graded", "needs_review"].includes(grade.status) ||
          !["correct", "incorrect"].includes(grade.verdict)) return null;
      if (grade.verdict === "correct") points += weights.get(part.question_id);
      weights.delete(part.question_id);
      grades.delete(part.answer_id);
    }
    return {points, total, count: inventory.length};
  }
  function renderModelScore() {
    const container = $("model-score-summary"); container.replaceChildren();
    if (!state.run) return;
    const structured = hasStructuredRun(); const assessment = latestGrading();
    const score = assessment?.report_score || latestExamScore();
    const complete = score?.status === "complete" && Number.isFinite(score.percent);
    const weightsMissing = score?.status === "incomplete" && score.items?.some((item) => item.status === "points_unknown");
    const estimating = assessment?.status === "running" && assessment.grouped_scoring;
    const primary = element("div", "model-score-primary");
    primary.append(element("span", "eyebrow", estimatedScore(score) ? "Provisional score · estimated point allocation" : structured ? "PROVISIONAL EXAM SCORE" : "ANSWER ASSESSMENT"));
    const value = complete ? `${quantity(score.percent, assessment?.report_score ? 2 : 1)}%`
      : estimating ? "Estimating points"
      : score?.status === "incomplete" ? "Incomplete"
      : score?.status === "unavailable" ? "Unavailable"
      : state.assessmentLoading && !assessment ? "Loading…"
      : assessment && !structured ? "Answers assessed" : "Not graded yet";
    primary.append(element("strong", `model-score-value${complete ? " complete" : ""}`, value));
    if (assessment?.report_score) primary.append(element("small", "", `${quantity(score.points, 2)} / ${quantity(score.max_points, 2)} points · ${score.graded_count} / ${score.total} parts graded`));
    else if (complete) primary.append(element("small", "", `${quantity(score.points)} / ${quantity(score.max_points)} points · ${score.total} ${gradingUnitLabel(score)}`));
    else if (score) primary.append(element("small", "", `${score.graded_count || 0} / ${score.total || 0} ${gradingUnitLabel(score)} scored`));
    else if (structured) primary.append(element("small", "", `${state.structured?.question_count ?? solverQuestions(state.run)?.questions?.length ?? 0} questions in the exam`));
    else primary.append(element("small", "", "No full exam inventory available"));
    const explanation = element("div", "model-score-explanation");
    const previous = weightedOriginalVerdicts(assessment);
    if (previous) {
      // A running older coordinator may lack the batch aggregate. Transfer
      // only the derived numbers, in this tab, on an explicit Results link.
      const params = new URLSearchParams(window.location?.hash?.slice(1) || "");
      const batch = params.get("returnBatch");
      if (/^batch_[0-9a-f]{32}$/.test(batch) && params.get("run") === state.run.id &&
          assessment.run_id === state.run.id && !state.assessmentLoading) {
        try {
          window.sessionStorage.setItem(`original-score:${state.run.id}:${assessment.id}`, JSON.stringify(previous));
          window.location.replace(`/batch-results#batch=${batch}`);
        } catch { /* If tab storage is disabled, keep the score visible here. */ }
      }
      explanation.append(element("strong", "", `Original grades · ${quantity(previous.points)} / ${quantity(previous.total)} (${quantity(100 * previous.points / previous.total)}%) · provisional`),
        element("p", "", `Applies the estimated subpart weights to all ${previous.count} original verdicts. Correct earns full credit and incorrect earns zero. The separate numeric regrade appears alongside.`));
    }
    if (!structured) {
      explanation.append(element("strong", "", "Review individual answers"), element("p", "", "This Markdown run has no structured question inventory. Model assessments stay at answer level; they do not produce a full exam percentage."));
    } else if (!score) {
      explanation.append(element("strong", "", "Ready to grade the exam"), element("p", "", "Questions and any available solutions or rubrics are loaded automatically. Grade the run to see a provisional score across the full exam, including unanswered questions."));
    } else {
      explanation.append(element("strong", "", weightsMissing ? "Point weights missing" : graderPolicyLabel(score)));
      explanation.append(element("p", "", complete ? "A model estimate across the full question inventory. Human review is optional."
        : estimating ? "The grader is estimating missing weights and preserving known marks."
        : weightsMissing ? "Some graded answers still need point weights before an exam percentage can be calculated."
        : score.status === "unavailable" ? "Conflicting point allocations prevent an exam percentage."
        : "No exam percentage yet. Failed, unassessable, or ungraded questions remain unresolved."));
      if (groupedScore(score)) explanation.append(element("p", "", groupedScoreNote(score)));
      if (estimatedScore(score)) explanation.append(element("p", "model-score-warning", estimatedScoreNote(score)));
      if ((score.items || []).some((item) => item.basis === "estimated_verdict")) explanation.append(element("p", "", "Without rubric marks, correct earns full credit, partly correct earns half, and incorrect earns zero."));
      const counts = [];
      if (score.missing_count) counts.push(`${score.missing_count} unanswered · counted as zero`);
      if (score.failed_count) counts.push(assessment?.report_score ? `${score.failed_count} unanswered · counted as zero` : `${score.failed_count} failed`);
      if (score.unassessable_count) counts.push(`${score.unassessable_count} unassessable`);
      if (counts.length) explanation.append(element("p", "model-score-progress", counts.join(" · ")));
    }
    if (assessment) explanation.append(element("p", "model-score-source", `${assessment.model || "Configured grader"} · ${datetime(assessment.created_at)}`));
    if (assessment?.printed_marking) explanation.append(element("p", "model-score-source", assessment.printed_marking.policy === "pdf-printed-points-v1"
      ? "Printed points were checked from the saved exam pages. See the reading details and any warnings in assessment history."
      : "Printed points and marking instructions were checked from the saved question and available official solution materials. See the reading details and any warnings in assessment history."));
    const warnings = [...(state.structured?.warnings || []), ...(score?.warnings || [])];
    if (state.run.execution_mode === "page_batches") warnings.push("This score covers the subparts identified in the selected page groups. Check coverage if a response omitted a subpart.");
    if (state.run.execution_mode === "markdown_questions") warnings.push("This score covers the subpart answers returned for the saved whole problems. Check coverage if a solver omitted a subpart.");
    if (state.run.execution_mode === "markdown_subquestions") warnings.push("This score covers the saved subquestion plan. Check that its labels and source text cover the exam.");
    if (["markdown_questions", "markdown_subquestions"].includes(state.run.execution_mode) && score?.policy === "equal_weight") warnings.push("A complete set of point allocations was not available for this assessment; the score uses provisional equal weights. Start a new assessment to read points from newly attached solution pages.");
    if (warnings.length) explanation.append(element("p", "model-score-warning", [...new Set(warnings)].join(" ")));
    container.append(primary, explanation);
    $("assessment-intro").textContent = structured
      ? "Questions and available grading materials are filled from the structured exam. You can edit them or assess a subset below. The full exam score still includes every question; ungraded answers leave it incomplete."
      : "Review answers with a Swiss AI grader. Add a rubric for proposed marks, a solution for a qualitative review, or neither for an assessment with a generated reference. These assessments stay separate from manual grades.";
    $("manual-grade-hint").textContent = structured
      ? "Human review is optional. An untouched draft can start from the model’s score, including unanswered questions. Your saved marks and notes are preserved."
      : "Maximum marks start at 1; adjust them to the exam’s allocation. Add missing parts so they count toward your reviewed score.";
    $("pdf-grading-points-hint").hidden = false;
    syncAssessmentControls();
  }
  function openHumanReview() {
    if (!state.run || state.saving) return;
    const score = latestExamScore();
    const untouched = !state.dirty && !state.run.grading?.revision && !state.run.grading?.finalized
      && state.draft.every((item) => (item.points === null || item.points === "") && !item.notes?.trim());
    if (untouched && Array.isArray(score?.items) && score.items.length) {
      const existing = new Map(state.draft.map((item) => [item.id, item]));
      state.draft = score.items.map((item) => {
        const maximum = Number.isFinite(item.max_points) && item.max_points > 0 && item.max_points <= 10000 ? item.max_points : null;
        return {
          id: item.answer_id || item.question_id, problem: item.problem || "", subproblem: item.subproblem || "",
          points: maximum !== null && Number.isFinite(item.points) && item.points >= 0 && item.points <= maximum ? item.points : null,
          max_points: maximum, notes: existing.get(item.answer_id || item.question_id)?.notes || "",
        };
      });
      dirty(); renderAnswers(); $("save-status").textContent = "Model score copied to your manual draft · edit and save if needed";
    }
    $("human-review-panel").open = true;
  }
  function assessmentAllowed() {
    return !!state.run && ["ok", "truncated"].includes(state.run.status) && !!state.run.answers?.length;
  }
  function syncAssessmentControls() {
    const disabled = state.demoOnly || startingBlocked() || currentAssessmentActive() || currentSolverActive() || state.saving || state.assessmentLoading || solutionPagesPending() || !assessmentAllowed();
    $("assessment-form").querySelectorAll("input, textarea, button").forEach((node) => { node.disabled = disabled; });
    $("custom-test-form").querySelectorAll("input, textarea, button").forEach((node) => { node.disabled = disabled; });
    $("test-custom-answers").disabled = disabled || !state.customAnswers.some((item) => item.selected);
    $("assess-answers").disabled = disabled || !state.materials.some((item) => item.selected);
    $("grade-exam").disabled = disabled || !state.materials.length;
    $("grade-exam").textContent = currentAssessmentActive() ? "Grading this run…" : hasStructuredRun() ? "Grade exam" : "Assess answers";
    $("grader-model").disabled = syncGraderChoice() || disabled;
    const pages = state.solutionPages;
    const hasTextReference = hasEnteredSolution();
    const matching = !!pages.matchingPdf && !pythonPipeline(state.run?.solver_pipeline);
    $("matching-solution-choice").hidden = !matching;
    $("matching-solution-name").textContent = matching
      ? pages.matchingPdf + (hasTextReference ? " · Using entered reference text" : "") : "";
    $("use-matching-solution").disabled = disabled || !matching || hasTextReference;
    $("use-matching-solution").checked = matchingSolutionEnabled();
    $("human-review").hidden = !latestExamScore();
    $("human-review").disabled = state.saving || state.submitting || currentAssessmentActive();
    $("refresh-assessments").disabled = !state.run || state.assessmentLoading;
    $("refresh-tests").disabled = !state.run || state.assessmentLoading;
    document.querySelectorAll("#assessment-history button[data-action], #custom-test-history button[data-action]").forEach((node) => {
      node.disabled = state.saving || state.submitting || currentAssessmentActive() || (["retry", "resolve-points"].includes(node.dataset.action) && disabled);
    });
    $("assessment-availability").textContent = state.demoOnly ? "Live model assessments are disabled in synthetic demo mode. Manual grading remains available."
      : !assessmentAllowed() ? "Choose a completed or truncated baseline run with structured answers to assess it."
      : solutionPagesPending() ? "Save or discard solution PDF page changes before grading; wait for any page selection to finish loading."
      : state.assessmentLoading ? "Loading saved assessment materials…"
      : currentAssessmentActive() ? "This run is being graded. You can open another exam and start it."
      : atCapacity() ? "Four runs are active. Wait for a slot before starting another."
      : hasStructuredRun() ? "Missing questions remain in the full exam total. Materials below apply only to the solver’s returned answers."
      : "Only the answers listed below are assessed. Check for omitted questions separately before finalizing your reviewed score.";
    $("assessment-material-status").textContent = state.materialsDirty ? "Unsaved materials · saved when you start an assessment" : "Materials are saved when you start an assessment.";
    $("custom-test-status").textContent = state.customDirty ? "Unsaved custom answers · run a test to save selected answers" : "Custom answers are saved only when you run a test.";
    syncAcceptedGraderScore();
  }
  function assessmentMode(item) {
    if (matchingSolutionEnabled()) return item.rubric.length ? "Rubric + matching official solution PDF" : "Matching official solution PDF";
    const pdfSolution = solutionPagesForAnswer(item.answer_id);
    return item.rubric.length ? (pdfSolution ? "Rubric + PDF solution · proposed marks" : "Rubric · proposed marks")
      : pdfSolution ? "PDF solution · qualitative review" : item.reference_solution.trim() ? "Solution · qualitative review" : "No reference · provisional assessment";
  }
  function materialChanged() {
    state.materialsDirty = true; state.pendingMaterials = null; assessmentError(); syncAssessmentControls();
  }
  function resetAssessments() {
    state.assessmentVersion++; state.assessments = []; state.materials = []; state.materialsDirty = false; state.assessmentLoading = false; state.pendingMaterials = null; state.structured = null;
    state.fullAssessmentHistory = false;
    state.customAnswers = []; state.customDirty = false; state.pendingTest = null;
    closeGradingSetups();
    $("grading-setup-note").hidden = true;
    errorAt("custom-test-error"); $("custom-test-panel").open = false;
    assessmentError(); $("assessment-panel").open = false; $("human-review-panel").open = false;
    $("assessment-warnings").textContent = ""; $("assessment-warnings").hidden = true;
  }
  function useMaterials(saved = []) {
    const byId = new Map(saved.map((item) => [item.answer_id, item]));
    state.materials = (state.run?.answers || []).map((answer) => {
      const previous = byId.get(answer.id);
      return {
        answer_id: answer.id, selected: true,
        question: previous?.question || "", reference_solution: previous?.reference_solution || "",
        rubric: (previous?.rubric || []).map((criterion) => ({id: criterion.id, description: criterion.description, max_points: criterion.max_points})),
      };
    });
    renderMaterials();
  }
  function closeGradingSetups() {
    state.gradingSetupVersion++;
    const dialog = $("grading-setup-dialog");
    if (dialog.open) dialog.close();
  }
  async function openGradingSetups() {
    if (!assessmentAllowed() || $("reuse-grading-setup").disabled) return;
    const version = ++state.gradingSetupVersion;
    const runId = state.run.id;
    const select = $("grading-setup-select");
    select.replaceChildren();
    select.disabled = $("apply-grading-setup").disabled = true;
    $("grading-setup-status").textContent = "Looking for saved setups for this exam…";
    errorAt("grading-setup-error");
    $("grading-setup-dialog").showModal();
    try {
      const {setups} = await api(`/api/exam-grading-setups/${encodeURIComponent(runId)}`);
      if (version !== state.gradingSetupVersion) return;
      for (const setup of setups) {
        const label = `${datetime(setup.created_at)} · ${setup.model} · Run ${setup.run_id.slice(-8)} · ${setup.answer_count}/${state.materials.length} answers`;
        const option = element("option", "", label);
        option.value = setup.id; select.append(option);
      }
      select.disabled = $("apply-grading-setup").disabled = !setups.length;
      $("grading-setup-status").textContent = setups.length
        ? "Load the saved solutions, rubric criteria, and maximum marks for matching answers."
        : "No completed assessment with matching grading materials was found for this exam version.";
    } catch (error) {
      if (version !== state.gradingSetupVersion) return;
      $("grading-setup-status").textContent = "";
      errorAt("grading-setup-error", error.message);
    }
  }
  async function applyGradingSetup() {
    const select = $("grading-setup-select");
    const assessmentId = select.value;
    const apply = $("apply-grading-setup");
    if (!assessmentId || apply.disabled || !assessmentAllowed()) return;
    const version = ++state.gradingSetupVersion;
    const runId = state.run.id;
    select.disabled = apply.disabled = true;
    errorAt("grading-setup-error");
    try {
      const {materials} = await api(`/api/exam-grading-setups/${encodeURIComponent(runId)}/${encodeURIComponent(assessmentId)}`);
      if (version !== state.gradingSetupVersion) return;
      if (state.materialsDirty && !window.confirm("Replace unsaved grading materials for the matching answers?")) return;
      const byId = new Map(materials.map((item) => [item.answer_id, item]));
      state.materials = state.materials.map((item) => {
        const saved = byId.get(item.answer_id);
        return {...item, ...saved, selected: !!saved};
      });
      materialChanged();
      renderMaterials();
      const note = $("grading-setup-note");
      note.textContent = `Loaded materials for ${materials.length} of ${state.materials.length} answers. Review the selection, then choose Assess selected answers.`;
      note.hidden = false;
      closeGradingSetups();
    } catch (error) {
      if (version === state.gradingSetupVersion) errorAt("grading-setup-error", error.message);
    } finally {
      if (version === state.gradingSetupVersion) select.disabled = apply.disabled = false;
    }
  }
  function useSolverAnswers() {
    state.customAnswers = (state.run?.answers || []).map((answer) => ({answer_id: answer.id, selected: true, text: answer.answer || "", selected_option: answer.selected_option || ""}));
    renderCustomAnswers();
  }
  function customChanged() {
    state.customDirty = true; state.pendingTest = null; errorAt("custom-test-error"); syncAssessmentControls();
  }
  function renderCustomAnswers() {
    const container = $("custom-test-answers"); container.replaceChildren();
    const originals = new Map((state.run?.answers || []).map((answer) => [answer.id, answer]));
    if (!state.customAnswers.length) container.append(element("p", "field-hint", "Choose a baseline run with returned answers to test the grader."));
    state.customAnswers.forEach((item) => {
      const original = originals.get(item.answer_id) || {};
      const card = element("div", "assessment-material custom-answer-card");
      const heading = element("div", "custom-answer-heading");
      const select = element("label", "check-label assessment-part-select");
      const checkbox = element("input"); checkbox.type = "checkbox"; checkbox.checked = item.selected;
      checkbox.addEventListener("change", () => { item.selected = checkbox.checked; syncAssessmentControls(); });
      select.append(checkbox, element("strong", "", partLabel(original))); heading.append(select);
      const actions = element("div", "custom-answer-actions");
      const restore = element("button", "text-button", "Use solver answer"); restore.type = "button";
      const clear = element("button", "text-button", "Clear"); clear.type = "button";
      actions.append(restore, clear); heading.append(actions); card.append(heading);
      const body = element("div", "assessment-material-body");
      const textLabel = element("label", "assessment-text-label", "Custom answer");
      const textarea = element("textarea"); textarea.rows = 4; textarea.value = item.text;
      textarea.placeholder = "Write the answer you want to test";
      textarea.addEventListener("input", () => { item.text = textarea.value; customChanged(); }); textLabel.append(textarea);
      const option = inputField("Chosen MCQ option (optional)", item.selected_option, "text", (value) => { item.selected_option = value; customChanged(); });
      option.input.placeholder = "For example, B";
      body.append(textLabel, option.label); card.append(body);
      restore.addEventListener("click", () => { item.text = original.answer || ""; item.selected_option = original.selected_option || ""; textarea.value = item.text; option.input.value = item.selected_option; customChanged(); });
      clear.addEventListener("click", () => { item.text = ""; item.selected_option = ""; textarea.value = ""; option.input.value = ""; customChanged(); textarea.focus(); });
      container.append(card);
    });
    syncAssessmentControls();
  }
  function materialText(labelText, value, placeholder, onChange) {
    const label = element("label", "assessment-text-label", labelText);
    const input = element("textarea"); input.rows = 3; input.value = value; input.placeholder = placeholder;
    input.addEventListener("input", () => { onChange(input.value); materialChanged(); }); label.append(input);
    return label;
  }
  function renderMaterials() {
    const container = $("assessment-materials"); container.replaceChildren();
    const answers = new Map((state.run?.answers || []).map((answer) => [answer.id, answer]));
    if (!state.materials.length) container.append(element("p", "field-hint", "No structured answers are available for model assessment."));
    state.materials.forEach((item) => {
      const answer = answers.get(item.answer_id) || {};
      const card = element("div", "assessment-material");
      const select = element("label", "check-label assessment-part-select");
      const checkbox = element("input"); checkbox.type = "checkbox"; checkbox.checked = item.selected;
      checkbox.addEventListener("change", () => { item.selected = checkbox.checked; syncAssessmentControls(); });
      select.append(checkbox, element("strong", "", partLabel(answer))); card.append(select);
      const details = element("details", "assessment-material-details");
      const summary = element("summary", "", assessmentMode(item)); summary.dataset.answerId = item.answer_id; details.append(summary);
      const body = element("div", "assessment-material-body");
      body.append(materialText("Question and relevant context (optional)", item.question, "Leave blank to use the original exam text and this answer’s problem label.", (value) => { item.question = value; }));
      body.append(element("p", "field-hint", "Include any shared instructions or data this answer needs. Available saved diagrams and PDF pages are sent with the question."));
      body.append(materialText("Reference solution (optional)", item.reference_solution, "An existing solution for this problem or subpart", (value) => { item.reference_solution = value; syncSolutionMaterialModes(); }));
      const rubricHeading = element("div", "assessment-material-heading"); rubricHeading.append(element("h4", "", "Rubric (optional)"));
      const add = element("button", "text-button", "＋ Add criterion"); add.type = "button"; rubricHeading.append(add); body.append(rubricHeading);
      const criteria = element("div", "assessment-criteria"); body.append(criteria);
      function renderCriteria() {
        criteria.replaceChildren();
        if (!item.rubric.length) criteria.append(element("p", "field-hint", "Add criteria with maximum marks to receive a points proposal. Without a rubric, the grader provides a qualitative assessment."));
        item.rubric.forEach((criterion) => {
          const row = element("div", "assessment-criterion");
          const description = materialText("Criterion", criterion.description, "What earns these points?", (value) => { criterion.description = value; });
          description.querySelector("textarea").rows = 2;
          const points = inputField("Maximum points", criterion.max_points, "number", (value) => { criterion.max_points = value === "" ? null : Number(value); materialChanged(); });
          points.input.min = "0.000001"; points.input.max = "1000"; points.input.step = "any";
          const remove = element("button", "text-button", "Remove"); remove.type = "button";
          remove.setAttribute("aria-label", `Remove rubric criterion ${criterion.id}`);
          remove.addEventListener("click", () => {
            item.rubric = item.rubric.filter((entry) => entry.id !== criterion.id); renderCriteria(); summary.textContent = assessmentMode(item); materialChanged();
          });
          row.append(description, points.label, remove); criteria.append(row);
        });
        syncAssessmentControls();
      }
      add.addEventListener("click", () => {
        const used = new Set(item.rubric.map((criterion) => criterion.id)); let number = 1;
        while (used.has(`criterion-${number}`)) number++;
        item.rubric.push({id: `criterion-${number}`, description: "", max_points: 1});
        renderCriteria(); summary.textContent = assessmentMode(item); materialChanged();
        criteria.lastElementChild?.querySelector("textarea")?.focus();
      });
      renderCriteria(); details.append(body); card.append(details); container.append(card);
    });
    syncAssessmentControls();
  }
  function resultMode(mode) {
    return {rubric: "Rubric assessment", solution: "Solution-based review", reference_free: "Provisional assessment", "reference-free": "Provisional assessment"}[mode] || "Model assessment";
  }
  function materialSnapshot(materials) {
    return JSON.stringify(materials.map((item) => ({
      answer_id: item.answer_id, question: item.question || "", reference_solution: item.reference_solution || "",
      rubric: (item.rubric || []).map((criterion) => ({id: criterion.id, description: criterion.description, max_points: criterion.max_points})),
    })).sort((a, b) => a.answer_id.localeCompare(b.answer_id)));
  }
  function savedMaterialsMatch(assessment, submittedSnapshot) {
    if (materialSnapshot(assessment.materials || []) === submittedSnapshot) return true;
    const markingPolicy = assessment.printed_marking?.policy;
    if (markingPolicy !== "printed-points-v2" && markingPolicy !== "joint-solution-points-v1" && !(state.run?.source_mode === "pdf_pages" && markingPolicy === "pdf-printed-points-v1")) return false;
    const submitted = new Map(JSON.parse(submittedSnapshot).map((item) => [item.answer_id, item]));
    const printed = new Map(); const duplicates = new Set();
    (assessment.printed_marking.batches || []).filter((batch) => batch.supported && ["read", "needs_review"].includes(batch.status)).forEach((batch) => {
      (batch.questions || []).forEach((question) => { if (printed.has(question.question_id)) duplicates.add(question.question_id); printed.set(question.question_id, question); });
    });
    const cases = new Map((assessment.cases || []).map((item) => [item.question_id, item]));
    const normalized = (assessment.materials || []).map((item) => {
      const original = submitted.get(item.answer_id); const rubric = item.rubric || []; const maximum = printed.get(item.answer_id)?.max_points;
      const savedCase = cases.get(item.answer_id)?.rubric || [];
      if (original?.rubric.length === 0 && rubric.length === 1 && rubric[0].id === "printed_points"
        && Number.isFinite(maximum) && maximum > 0 && rubric[0].max_points === maximum && !duplicates.has(item.answer_id)
        && savedCase.length === 1 && savedCase[0].id === rubric[0].id && savedCase[0].max_points === maximum && savedCase[0].description === rubric[0].description) return {...item, rubric: []};
      return item;
    });
    return materialSnapshot(normalized) === submittedSnapshot;
  }
  function customSnapshot(answers) {
    return JSON.stringify(answers.map((item) => ({answer_id: item.answer_id, text: item.text, selected_option: item.selected_option || null})).sort((a, b) => a.answer_id.localeCompare(b.answer_id)));
  }
  function gradingFailure(diagnostic, failed = false) {
    if (!diagnostic || typeof diagnostic.message !== "string" || !diagnostic.message.trim()) {
      return failed ? element("p", "field-hint assessment-failure-detail", "Failure details were not retained in this older assessment; its exact cause is unavailable.") : null;
    }
    const metadata = [];
    if (Number.isInteger(diagnostic.http_status)) metadata.push(`HTTP ${diagnostic.http_status}`);
    if (typeof diagnostic.finish_reason === "string" && diagnostic.finish_reason) metadata.push(`finish: ${diagnostic.finish_reason}`);
    const line = element("p", "assessment-review-note assessment-failure-detail", `Cause: ${diagnostic.message}${metadata.length ? ` (${metadata.join(" · ")})` : ""}`);
    return line;
  }
  function renderVotes(result, criteria) {
    if (!result.voting) return null;
    const voting = result.voting;
    const ballots = Array.isArray(voting.ballots) ? voting.ballots : [];
    const details = element("details", "assessment-reference assessment-votes");
    const winner = voting.winner ? String(voting.winner).replaceAll("_", " ") : null;
    details.append(element("summary", "", winner
      ? `Majority: ${winner} · ${voting.agreement_count || 0} / ${voting.total || 3} votes agree`
      : ballots.length ? "No majority · answer remains unscored" : "No votes · reference preparation did not complete"));
    const body = element("div", "assessment-vote-list");
    if (voting.group_question_ids?.length > 1) body.append(element("p", "field-hint", `Each vote scored ${voting.group_question_ids.length} parts of the full response. This decision applies to this part alone. Shared request usage is counted once.`));
    if (ballots.length) body.append(element("p", "field-hint assessment-vote-concurrency", Number.isInteger(voting.concurrency) && voting.concurrency > 1 ? `Up to ${voting.concurrency} independent votes run simultaneously` : "Votes run sequentially"));
    ballots.forEach((ballot, index) => {
      const row = element("section", "assessment-ballot");
      const verdict = ballot.status === "failed" ? "Failed" : ballot.verdict ? String(ballot.verdict).replaceAll("_", " ") : "Unassessable";
      row.append(element("strong", "", `Vote ${index + 1} · ${verdict}`));
      if (ballot.status !== "failed" && Number.isFinite(ballot.points) && Number.isFinite(ballot.max_points)) row.append(element("p", "assessment-score", `${quantity(ballot.points)} / ${quantity(ballot.max_points)} points`));
      if (ballot.reason) row.append(element("p", "assessment-reason", ballot.reason));
      const failure = gradingFailure(ballot.error, ballot.status === "failed"); if (failure) row.append(failure);
      if (ballot.review_reason) row.append(element("p", "field-hint", ballot.review_reason));
      if (ballot.scores?.length) {
        const scores = element("ul", "assessment-score-list");
        ballot.scores.forEach((score) => {
          const criterion = criteria.get(score.criterion_id); const line = element("li");
          line.append(element("strong", "", `${criterion?.description || score.criterion_id}: ${quantity(score.points)}${criterion ? ` / ${quantity(criterion.max_points)}` : ""}`));
          if (score.reason) line.append(element("p", "", score.reason)); scores.append(line);
        }); row.append(scores);
      }
      body.append(row);
    });
    if (!ballots.length && voting.reference_generation?.reason) body.append(element("p", "assessment-reason", voting.reference_generation.reason));
    const referenceFailure = gradingFailure(voting.reference_generation?.error, voting.reference_generation?.status === "failed"); if (referenceFailure) body.append(referenceFailure);
    if (result.mode === "rubric" && winner) body.append(element("p", "field-hint", "For two agreeing votes, marks are averaged. For three, the middle-scoring vote supplies the marks."));
    body.append(element("p", "field-hint", "Failed votes do not count as incorrect answers."));
    details.append(body); return details;
  }
  function canUseMarks(result) {
    return result.mode === "rubric" && result.status !== "failed" && Number.isFinite(result.points) && Number.isFinite(result.max_points)
      && result.max_points > 0 && result.max_points <= 10000 && result.points >= 0 && result.points <= result.max_points
      && state.draft.some((item) => item.id === result.question_id);
  }
  function renderPrintedMarking(assessment) {
    const marking = assessment.printed_marking; if (!marking || !Array.isArray(marking.batches)) return null;
    const section = element("section", "printed-marking");
    const reusedGroups = marking.batches.filter((batch) => batch.reused === true).length;
    if (reusedGroups) section.append(element("p", "field-hint", `Reused printed marking information for ${reusedGroups} of ${marking.batches.length} problem groups.`));
    section.append(element("p", "field-hint", marking.policy === "joint-solution-points-v1"
      ? "The solution splitter located the official solution regions and read printed points in one shared request. Supplied rubrics are preserved."
      : marking.policy === "pdf-printed-points-v1"
      ? "Printed points source: saved exam PDF pages, read by the grader before the grading votes. Supplied rubrics are preserved."
      : "Printed points source: saved question text/images and available official solution text/pages, read by the grader before the grading votes. Supplied rubrics are preserved."));
    if (assessment.parent_id) section.append(element("p", "field-hint", "This retry reuses the saved reading pass; no new points-reading request was made."));
    const warnings = (marking.warnings || []).filter((warning) => typeof warning === "string");
    if (warnings.length) section.append(element("p", "assessment-review-note printed-marking-warnings", warnings.join(" ")));
    const details = element("details", "assessment-reference printed-marking-details"); details.append(element("summary", "", "Printed points · reading details"));
    const body = element("div", "assessment-vote-list");
    function total(getValue) {
      const values = marking.batches.map(getValue); return values.every((value) => Number.isFinite(value) && value >= 0) ? values.reduce((sum, value) => sum + value, 0) : null;
    }
    const calls = total((batch) => batch.api_calls); const seconds = total((batch) => batch.latency_seconds);
    const input = total((batch) => batch.usage?.input_tokens); const output = total((batch) => batch.usage?.output_tokens);
    if (calls === 0 && marking.policy === "joint-solution-points-v1") body.append(element("p", "field-hint", "This assessment reused saved solution crops and printed points."));
    body.append(element("p", "field-hint printed-marking-usage", [calls === null ? "Reading request count unavailable" : `${quantity(calls, 0)} reading ${calls === 1 ? "request" : "requests"}`,
      seconds === null ? "request time unavailable" : `${quantity(seconds)} s total request time`, input === null ? "input tokens unavailable" : `${quantity(input, 0)} input tokens`, output === null ? "output tokens unavailable" : `${quantity(output, 0)} output tokens`].join(" · ") + ". Separate from the grading votes."));
    const batches = new Map([...(state.run?.pdf_batches || []), ...(state.run?.markdown_split?.questions || [])].map((batch) => [batch.id, batch]));
    const sourceLabels = {question_text: "Question text", question_images: "Question pages / diagrams", solution_text: "Official solution text", solution_images: "Official solution pages"};
    marking.batches.forEach((batch) => {
      const block = element("section", "assessment-ballot printed-marking-batch");
      const status = {read: batch.reused ? "Reused" : "Read", needs_review: "Check extracted points", failed: "Reading failed"}[batch.status] || "Saved";
      block.append(element("strong", "", `${batches.get(batch.batch_id)?.label || batch.batch_id} · ${status}`));
      if (Array.isArray(batch.source_kinds)) {
        const sources = [...new Set(batch.source_kinds)].filter((kind) => Object.hasOwn(sourceLabels, kind)).map((kind) => sourceLabels[kind]);
        if (sources.length) block.append(element("p", "field-hint printed-marking-sources", `Read from: ${sources.join(" · ")}.`));
      }
      if (batch.reason) block.append(element("p", "assessment-reason", batch.reason));
      if (batch.supported === false) block.append(element("p", "assessment-review-note", "The printed rules could not be applied automatically. Review the warning before interpreting the score."));
      if (Number.isFinite(batch.problem_max_points)) block.append(element("p", "field-hint", `Printed problem total: ${quantity(batch.problem_max_points)} points. This total is not copied to each subpart.`));
      if (batch.problem_evidence) block.append(element("p", "assessment-reason", `Problem-total evidence: ${batch.problem_evidence}`));
      if (batch.marking_instructions) block.append(element("p", "assessment-reason", `Printed group instructions: ${batch.marking_instructions}`));
      const questions = element("ul", "assessment-score-list");
      (batch.questions || []).forEach((question) => {
        const item = element("li"); const answer = assessment.answer_labels?.[question.question_id] || state.run?.answers?.find((answer) => answer.id === question.question_id);
        item.append(element("strong", "", `${answer ? partLabel(answer) : question.question_id}: ${Number.isFinite(question.max_points) ? `${quantity(question.max_points)} points maximum` : "maximum not read"}`));
        if (question.evidence) item.append(element("p", "", `Printed evidence: ${question.evidence}`));
        if (question.marking_instructions) item.append(element("p", "", `Printed instructions: ${question.marking_instructions}`));
        questions.append(item);
      });
      block.append(questions); body.append(block);
    });
    details.append(body); section.append(details); return section;
  }
  function renderAssessmentHistory() {
    const container = $("assessment-history"); container.replaceChildren();
    const tests = $("custom-test-history"); tests.replaceChildren();
    $("refresh-assessments").textContent = state.fullAssessmentHistory ? "Refresh history" : "Load full history";
    $("refresh-tests").textContent = state.fullAssessmentHistory ? "Refresh test history" : "Load test history";
    const answers = new Map((state.run?.answers || []).map((answer) => [answer.id, answer]));
    if (!latestGrading()) container.append(element("p", "empty-history", "No model assessments for this run yet. Your manual grades remain independent."));
    if (!state.assessments.some(isTestAssessment)) tests.append(element("p", "empty-history", state.fullAssessmentHistory
      ? "No custom-answer tests yet." : "Load test history to see saved custom-answer tests."));
    state.assessments.forEach((assessment) => {
      const isTest = isTestAssessment(assessment); const target = isTest ? tests : container;
      const entry = element("details", "assessment-record"); entry.open = target.children.length === 0;
      const summary = element("summary");
      const title = element("span", "assessment-record-title");
      title.append(element("strong", "", `${isTest ? "Custom-answer test · " : ""}${assessment.model || "Configured grader"}`), element("small", "", `${datetime(assessment.created_at)}${assessment.parent_id ? " · retry" : ""}`));
      const status = {running: "Running", complete: "Complete", partial: "Partially complete", failed: "Failed"}[assessment.status] || "Saved";
      summary.append(title, element("span", `tag${assessment.status === "failed" || assessment.status === "partial" ? " failed" : ""}`, status)); entry.append(summary);
      const body = element("div", "assessment-record-body");
      const cases = new Map((assessment.cases || []).map((item) => [item.question_id, item]));
      if (!isTest && assessment.exam_score) {
        const examScore = assessment.report_score || assessment.exam_score;
        body.append(element("p", "assessment-score", examScore.status === "complete" && Number.isFinite(examScore.percent)
          ? `${estimatedScore(examScore) ? "Provisional score · estimated point allocation" : "Provisional exam score"}: ${quantity(examScore.percent, assessment.report_score ? 2 : 1)}% · ${quantity(examScore.points)} / ${quantity(examScore.max_points)} points`
          : `Exam score ${examScore.status === "unavailable" ? "unavailable" : "incomplete"} · ${examScore.graded_count || 0} / ${examScore.total || 0} ${gradingUnitLabel(examScore)} scored`));
        if (assessment.report_score) body.append(element("p", "field-hint", `${examScore.graded_count} / ${examScore.total} parts graded · ${examScore.failed_count} unanswered counted as zero.`));
        if (groupedScore(examScore)) body.append(element("p", "field-hint", groupedScoreNote(examScore)));
        if (estimatedScore(examScore)) body.append(element("p", "field-hint", estimatedScoreNote(examScore)));
      }
      if (assessment.summary) body.append(element("p", "field-hint", `${assessment.summary.completed || 0} of ${assessment.summary.total || 0} ${gradingUnitLabel(assessment.exam_score, "answers")} assessed · ${assessment.summary.failed || 0} failed. ${isTest ? "Test only · original answers and grades unchanged." : "Manual grades stay separate."}`));
      if (pointResolutionEligible(assessment)) {
        const resolve = element("button", "secondary-button", "Resolve missing point allocations"); resolve.type = "button"; resolve.dataset.action = "resolve-points";
        resolve.addEventListener("click", () => resolveAssessmentPoints(assessment.id)); body.append(resolve);
        body.append(element("p", "field-hint", "Grades unresolved parent questions as whole groups, estimating only missing point allocations. Known totals and weights, saved answers, references and earlier assessments are preserved. Estimated allocations are not official marks."));
      }
      body.append(element("p", "field-hint assessment-answer-concurrency", assessmentConcurrencyLabel(assessment)));
      const printedMarking = renderPrintedMarking(assessment); if (printedMarking) body.append(printedMarking);
      if (isTest) (assessment.cases || []).forEach((item) => {
        const candidate = element("details", "assessment-reference custom-answer-snapshot");
        const label = assessment.answer_labels?.[item.question_id] || answers.get(item.question_id);
        candidate.append(element("summary", "", `Submitted custom answer · ${label ? partLabel(label) : item.question_id}`));
        if (item.answer?.selected_option) candidate.append(element("p", "custom-snapshot-option", `Chosen option: ${item.answer.selected_option}`));
        candidate.append(element("pre", "markdown-source", item.answer?.text || "(Blank answer)"));
        const diagrams = imageGallery(item.images, "Diagrams saved for this test"); if (diagrams) candidate.append(diagrams);
        body.append(candidate);
      });
      (assessment.results || []).forEach((result) => {
        const answer = assessment.answer_labels?.[result.question_id] || answers.get(result.question_id);
        const card = element("section", "assessment-result");
        const heading = element("div", "assessment-result-heading");
        heading.append(element("h4", "", answer ? partLabel(answer) : result.question_id), element("span", "assessment-mode", resultMode(result.mode))); card.append(heading);
        const diagrams = imageGallery(cases.get(result.question_id)?.images, "Diagrams saved for this assessment"); if (diagrams) card.append(diagrams);
        const referencePages = imageGallery(cases.get(result.question_id)?.reference_images, "Solution pages · grading only"); if (referencePages) card.append(referencePages);
        const failed = result.status === "failed";
        const verdict = result.verdict ? String(result.verdict).replaceAll("_", " ") : failed ? "Assessment failed" : "Review required";
        card.append(element("strong", failed ? "assessment-verdict failed" : "assessment-verdict", verdict));
        if (result.reason) card.append(element("p", "assessment-reason", result.reason));
        const recordedVoteError = result.voting?.reference_generation?.error || result.voting?.ballots?.some((ballot) => ballot.error);
        const failure = gradingFailure(result.error, failed && !recordedVoteError); if (failure) card.append(failure);
        if (result.review_required || result.review_reason) card.append(element("p", "assessment-review-note", result.review_reason || "Review this assessment before accepting any proposed marks."));
        if (result.mode === "rubric" && Number.isFinite(result.points) && Number.isFinite(result.max_points) && !failed) {
          card.append(element("p", "assessment-score", `Proposed marks: ${quantity(result.points)} / ${quantity(result.max_points)}`));
        }
        const criteria = new Map((cases.get(result.question_id)?.rubric || (assessment.materials || []).find((item) => item.answer_id === result.question_id)?.rubric || []).map((criterion) => [criterion.id, criterion]));
        if (result.scores?.length) {
          const scores = element("ul", "assessment-score-list");
          result.scores.forEach((score) => {
            const criterion = criteria.get(score.criterion_id);
            const line = element("li");
            line.append(element("strong", "", `${criterion?.description || score.criterion_id}: ${quantity(score.points)}${criterion ? ` / ${quantity(criterion.max_points)}` : ""}`));
            if (score.reason) line.append(element("p", "", score.reason)); scores.append(line);
          }); card.append(scores);
        }
        const votes = renderVotes(result, criteria); if (votes) card.append(votes);
        if (typeof result.reference_solution === "string" && result.reference_solution) {
          const reference = element("details", "assessment-reference");
          const generated = ["reference_free", "reference-free"].includes(result.mode);
          const referenceLabel = generated ? `Generated reference${result.reference_reused ? " · reused from the previous assessment" : ""} · provisional, may contain errors` : "Reference used for this assessment";
          reference.append(element("summary", "", referenceLabel), element("pre", "markdown-source", result.reference_solution)); card.append(reference);
        }
        const retry = element("button", "secondary-button assessment-part-retry", "Retry this grade"); retry.type = "button"; retry.dataset.action = "retry"; retry.dataset.questionId = result.question_id;
        retry.title = "Grade only this answer again, using the saved model and materials. Other results and the original assessment are preserved.";
        retry.addEventListener("click", () => retryAssessment(assessment.id, result.question_id)); card.append(retry);
        if (!isTest && canUseMarks(result)) {
          const use = element("button", "secondary-button", "Use proposed marks"); use.type = "button"; use.dataset.action = "copy";
          use.title = "Replace this part’s marks in your manual draft. Notes are preserved; nothing is saved or finalized.";
          use.addEventListener("click", () => {
            if (state.saving || currentAssessmentActive()) return;
            const item = state.draft.find((draft) => draft.id === result.question_id);
            if (!item) return;
            item.points = result.points; item.max_points = result.max_points; dirty(); renderAnswers();
            $("human-review-panel").open = true;
            $("save-status").textContent = "Proposed marks copied to your manual draft · review and save to apply";
          }); card.append(use);
        }
        body.append(card);
      });
      if (assessment.status === "running" || (assessment.results || []).some((result) => result.status === "failed" || result.verdict === "unassessable")) {
        const retry = element("button", "secondary-button assessment-retry", "Retry unresolved answers"); retry.type = "button"; retry.dataset.action = "retry";
        retry.addEventListener("click", () => retryAssessment(assessment.id)); body.append(retry);
        body.append(element("p", "field-hint", "Available when this run is not being graded. Creates a new assessment with the same model and materials; resolved grades are reused and only failed, unfinished or unassessable answers are requested again."));
      }
      entry.append(body); target.append(entry);
    });
    syncAssessmentControls();
  }
  async function loadAssessments(prefill = false, fullHistory = state.fullAssessmentHistory) {
    if (!state.run) return;
    const runId = state.run.id; const version = ++state.assessmentVersion;
    state.assessmentLoading = true; syncAssessmentControls();
    try {
      const data = await api(`/api/exam-assessments/${encodeURIComponent(runId)}${fullHistory ? "" : "/latest"}`);
      if (state.run?.id !== runId || version !== state.assessmentVersion) return;
      state.fullAssessmentHistory = fullHistory;
      state.assessments = data.assessments || [];
      state.structured = data.structured || null;
      const pending = state.pendingMaterials;
      const confirmed = pending && pending.run_id === runId && pending.editorSnapshot === JSON.stringify(state.materials)
        && state.assessments.find((assessment) => !isTestAssessment(assessment) && !pending.knownIds.has(assessment.id) && assessment.run_id === runId
          && assessment.budget === pending.budget && (!pending.model || assessment.model === pending.model)
          && savedMaterialsMatch(assessment, pending.savedSnapshot));
      if (confirmed) {
        state.materialsDirty = false; state.pendingMaterials = null;
        const saved = new Map((confirmed.materials || []).map((item) => [item.answer_id, item]));
        state.materials.forEach((item) => { if (!item.rubric.length && saved.get(item.answer_id)?.rubric.length) item.rubric = saved.get(item.answer_id).rubric.map((criterion) => ({...criterion})); });
        renderMaterials();
      }
      const pendingTest = state.pendingTest;
      if (pendingTest && pendingTest.run_id === runId && pendingTest.editorSnapshot === JSON.stringify(state.customAnswers)
        && state.assessments.some((assessment) => isTestAssessment(assessment) && !pendingTest.knownIds.has(assessment.id) && assessment.run_id === runId
          && assessment.budget === null && (!pendingTest.model || assessment.model === pendingTest.model)
          && savedMaterialsMatch(assessment, pendingTest.materialSnapshot)
          && customSnapshot((assessment.cases || []).map((item) => ({answer_id: item.question_id, text: item.answer?.text || "", selected_option: item.answer?.selected_option}))) === pendingTest.savedSnapshot)) {
        state.customDirty = false; state.pendingTest = null;
      }
      const warnings = Array.isArray(data.warnings) ? data.warnings : [];
      $("assessment-warnings").textContent = warnings.join(" "); $("assessment-warnings").hidden = !warnings.length;
      if (prefill && !state.materialsDirty) useMaterials(data.materials || []);
      renderAssessmentHistory(); renderModelScore();
    } catch (error) {
      if (state.run?.id === runId && version === state.assessmentVersion) assessmentError(error.message);
    } finally {
      if (state.run?.id === runId && version === state.assessmentVersion) { state.assessmentLoading = false; renderModelScore(); }
    }
  }
  async function retryAssessment(id, questionId = null) {
    if (startingBlocked() || currentAssessmentActive() || currentSolverActive() || state.demoOnly || state.saving || state.assessmentLoading || solutionPagesPending() || !assessmentAllowed()) return;
    const runId = state.run.id; const examId = state.exam?.id; const title = state.exam?.title;
    state.submitting = true; syncControls(); assessmentError();
    try {
      const result = await api("/api/exam-assess-retry", {assessment_id: id, ...(questionId ? {question_id: questionId} : {})});
      trackJob({id: result.job_id, exam_id: examId, run_id: runId, kind: "assessment", title, stage: questionId ? "Retrying this grade…" : "Retrying failed assessments…"});
      if (state.run?.id === runId) await loadAssessments();
    } catch (error) { assessmentError(error.message); }
    finally { state.submitting = false; syncControls(); }
  }
  async function resolveAssessmentPoints(id) {
    const assessment = state.assessments.find((entry) => entry.id === id);
    if (!pointResolutionEligible(assessment) || startingBlocked() || currentAssessmentActive() || currentSolverActive() || state.demoOnly || state.saving || state.assessmentLoading || solutionPagesPending() || !assessmentAllowed()) return;
    const runId = state.run.id; const examId = state.exam?.id; const title = state.exam?.title;
    state.submitting = true; syncControls(); assessmentError();
    try {
      const result = await api("/api/assessment-point-resolution", {assessment_id: id});
      trackJob({id: result.job_id, exam_id: examId, run_id: runId, kind: "assessment", title, stage: "Resolving missing point allocations…"});
      if (state.run?.id === runId) await loadAssessments();
    } catch (error) { assessmentError(error.message); }
    finally { state.submitting = false; syncControls(); }
  }
  function solverPartRetry(run, part, batch = false) {
    const markdown = run.execution_mode === "markdown_questions";
    const subquestion = run.execution_mode === "markdown_subquestions";
    const grouped = numberedGroups(run);
    const button = element("button", "secondary-button solver-part-retry", batch ? "Retry this page group" : grouped ? "Retry this subquestion and its parts" : subquestion ? "Retry this subquestion" : markdown ? "Retry this problem" : "Retry this question"); button.type = "button";
    button.dataset[batch ? "batchId" : "questionId"] = batch ? part.batch_id : part.question_id;
    button.title = batch ? "Send only this page group again. All its subparts are replaced together; other groups and the original run are preserved." : grouped ? "Solve this subquestion again with all its nested parts, then rerun subquestions that depend on it. Independent answers and the original run are preserved." : subquestion ? "Solve this saved subquestion and its dependent descendants again, using the saved plan and model. Independent answers and the original run are preserved." : markdown ? "Solve only this saved whole problem again, including its subparts. Markdown is not split again; other problems and the original run are preserved." : "Solve only this question again, using the saved model and inputs. Other answers and the original run are preserved.";
    if (formattingRetry(run, part)) {
      button.textContent = "Retry formatting";
      button.title = "Format the saved solver response again without rerunning this solver request. Dependent subquestions can then continue.";
    }
    button.disabled = solverRetryBlocked(); button.addEventListener("click", () => retrySolverPart(run, part, batch)); return button;
  }
  async function retrySolverPart(run, part, batch) {
    if (state.run?.id !== run.id || solverRetryBlocked() || !(await canLeave())) return;
    if (state.run?.id !== run.id || solverRetryBlocked()) return;
    const version = state.viewVersion; const examId = state.exam?.id; const title = state.exam?.title;
    const submittedDraft = JSON.stringify([state.draft, state.materials, state.customAnswers]);
    state.submitting = true; syncControls(); errorAt("page-error");
    try {
      const result = await api("/api/exam-run-retry", {run_id: run.id, [batch ? "batch_id" : "question_id"]: batch ? part.batch_id : part.question_id});
      if (version === state.viewVersion && state.run?.id === run.id && submittedDraft === JSON.stringify([state.draft, state.materials, state.customAnswers])) renderRun(run, true);
      trackJob({id: result.job_id, exam_id: examId, run_id: run.id, source_run_id: run.id, kind: batch ? "pdf" : "exam", title, model: run.model, originVersion: version,
        stage: formattingRetry(run, part) ? "Formatting the saved solver answer…" : batch ? "Retrying this page group…" : numberedGroups(run) ? "Retrying this subquestion, its nested parts and dependent subquestions…" : run.execution_mode === "markdown_subquestions" ? "Retrying this subquestion and dependent parts…" : run.execution_mode === "markdown_questions" ? "Retrying this whole problem…" : "Retrying this question…"});
    } catch (error) { errorAt("page-error", error.message); }
    finally { state.submitting = false; syncControls(); }
  }
  function renderAnswers() {
    const list = $("answer-list"); list.replaceChildren();
    const answers = new Map((state.run?.answers || []).map((answer) => [answer.id, answer]));
    if (!state.draft.length) list.append(element("div", "empty-history", "No structured answers were returned. Review the full response and add every problem or subpart for manual grading."));
    state.draft.forEach((item) => {
      const answer = answers.get(item.id);
      const card = element("article", "answer-card");
      const heading = element("div", "answer-heading");
      const title = element("h3", "", partLabel(item)); heading.append(title);
      if (answer?.selected_option) heading.append(element("span", "option-badge", `Selected: ${answer.selected_option}`));
      else if (!answer) {
        const actions = element("span", "missing-part-actions");
        const remove = element("button", "text-button", "Remove part"); remove.type = "button";
        remove.addEventListener("click", () => { state.draft = state.draft.filter((entry) => entry.id !== item.id); dirty(); renderAnswers(); });
        actions.append(element("span", "missing-badge", "Missing answer"), remove); heading.append(actions);
      }
      card.append(heading);
      const body = element("p", `answer-text${answer ? "" : " missing-answer"}`, answer?.answer || "No answer returned. Award zero if this part was required but unanswered."); card.append(body);
      const grade = element("div", "part-grading");
      if (!answer) {
        const labels = element("div", "part-label-fields");
        const problem = inputField("Problem", item.problem, "text", (value) => { item.problem = value; title.textContent = partLabel(item); dirty(); });
        const subproblem = inputField("Subpart (optional)", item.subproblem, "text", (value) => { item.subproblem = value; title.textContent = partLabel(item); dirty(); });
        problem.input.maxLength = 80; subproblem.input.maxLength = 80;
        labels.append(problem.label, subproblem.label); grade.append(labels);
      }
      const row = element("div", "points-row");
      const points = inputField("Points earned", item.points, "number", (value) => { item.points = value === "" ? null : Number(value); dirty(); syncQuickMarks(); });
      points.input.min = "0"; points.input.step = "any";
      const maximum = inputField("Maximum points", item.max_points, "number", (value) => { item.max_points = value === "" ? null : Number(value); dirty(); syncQuickMarks(); });
      maximum.input.min = "0.000001"; maximum.input.max = "10000"; maximum.input.step = "any";
      const quick = element("div", "quick-marks"); quick.setAttribute("role", "group"); quick.setAttribute("aria-label", `Quick grading for ${partLabel(item)}`);
      const correct = element("button", "quick-correct", "✓ Correct"); correct.type = "button";
      const incorrect = element("button", "quick-incorrect", "× Incorrect"); incorrect.type = "button";
      function syncQuickMarks() {
        const valid = typeof item.max_points === "number" && item.max_points > 0;
        const full = valid && item.points === item.max_points;
        const zero = item.points === 0;
        correct.disabled = !valid; correct.classList.toggle("selected", full); correct.setAttribute("aria-pressed", String(full));
        incorrect.classList.toggle("selected", zero); incorrect.setAttribute("aria-pressed", String(zero));
      }
      correct.addEventListener("click", () => { item.points = item.max_points; points.input.value = item.points; dirty(); syncQuickMarks(); });
      incorrect.addEventListener("click", () => { item.points = 0; points.input.value = "0"; dirty(); syncQuickMarks(); });
      syncQuickMarks(); quick.append(correct, incorrect); row.append(points.label, maximum.label, quick); grade.append(row);
      const notes = element("label", "notes-label", "Notes (optional)"); const textarea = element("textarea"); textarea.rows = 2; textarea.maxLength = 4000; textarea.value = item.notes || ""; textarea.placeholder = "Why these marks?";
      textarea.addEventListener("input", () => { item.notes = textarea.value; dirty(); }); notes.append(textarea); grade.append(notes);
      card.append(grade); list.append(card);
    });
  }
  function renderBatchResults(run, reset) {
    const panel = $("question-results-panel"); panel.hidden = false; if (reset) panel.open = false;
    panel.querySelector("summary>span").replaceChildren(document.createTextNode("Page-group responses "), element("small", "", pdfConcurrencyLabel(run)));
    const container = $("question-results"); container.replaceChildren();
    const saved = Array.isArray(run.batch_results) ? run.batch_results : [];
    const batches = Array.isArray(run.pdf_batches) ? run.pdf_batches : [];
    const byId = new Map(saved.map((item) => [item.batch_id, item]));
    const results = batches.map((batch) => byId.get(batch.id) || {...batch, batch_id: batch.id, status: "pending"}).concat(saved.filter((item) => !batches.some((batch) => batch.id === item.batch_id)));
    const complete = results.filter((item) => item.status === "ok").length;
    const failed = results.filter((item) => ["failed", "invalid_output", "truncated"].includes(item.status)).length;
    const unfinished = results.length - complete - failed;
    $("question-results-summary").textContent = `${complete} / ${results.length} page groups answered${failed ? ` · ${failed} request ${failed === 1 ? "error" : "errors"}` : ""}${unfinished ? ` · ${unfinished} unfinished` : ""}. Each group receives one fresh request; subparts are graded separately. Completed groups stay in the original order.`;
    results.forEach((item) => {
      const record = element("details", "question-response pdf-batch-response");
      const summary = element("summary");
      summary.append(element("span", "question-response-title", `${item.label || item.batch_id} · pages ${(item.pages || []).join(", ")}`), element("span", `tag${["failed", "invalid_output", "truncated"].includes(item.status) ? " failed" : ""}`, {ok: "Answered", truncated: "Incomplete", failed: "Failed", invalid_output: "Review response", running: "Running", pending: "Pending"}[item.status] || "Unfinished")); record.append(summary);
      const body = element("div", "question-response-body"); const usage = item.usage || {};
      const metadata = [Number.isFinite(item.latency_seconds) ? `${quantity(item.latency_seconds)} s` : null, Number.isFinite(usage.output_tokens ?? usage.completion_tokens) ? `${quantity(usage.output_tokens ?? usage.completion_tokens, 0)} output tokens` : null, item.finish_reason ? `Finish: ${item.finish_reason}` : null];
      body.append(element("p", "field-hint", metadata.filter(Boolean).join(" · ")));
      const pages = imageGallery(run.pdf_batch_images?.[item.batch_id], "Exam pages sent to the solver"); if (pages) body.append(pages);
      if (item.error) body.append(element("p", "inline-error", item.error));
      (item.answers || []).forEach((answer) => {
        const answerBlock = element("section", "pdf-subpart-answer"); answerBlock.append(element("h4", "", partLabel(answer)));
        if (answer.selected_option) answerBlock.append(element("p", "question-selected-option", `Selected option: ${answer.selected_option}`));
        answerBlock.append(element("p", "answer-text question-answer-text", answer.answer || "No answer returned.")); body.append(answerBlock);
      });
      const raw = element("details", "assessment-reference"); raw.append(element("summary", "", "Original response"), element("pre", "markdown-source", item.raw_response || "No response was saved for this page group."));
      body.append(raw);
      if (["failed", "truncated", "invalid_output", "pending", "running", "missing"].includes(item.status)) {
        body.append(solverPartRetry(run, item, true), element("p", "field-hint", "Only this page group is requested again. All its subparts are replaced together in a new run; other groups are reused."));
      }
      record.append(body); container.append(record);
    });
  }
  function renderMarkdownQuestionResults(run, reset) {
    const panel = $("question-results-panel"); panel.hidden = false; if (reset) panel.open = false;
    panel.querySelector("summary>span").replaceChildren(document.createTextNode("Markdown problem responses "), element("small", "", pdfConcurrencyLabel(run)));
    const container = $("question-results"); container.replaceChildren();
    const split = run.markdown_split || {};
    renderContextScopes(container, split);
    const preparation = run.question_preparation;
    const reused = preparation?.source === "cached";
    const questions = Array.isArray(split.questions) ? split.questions : [];
    const saved = Array.isArray(run.markdown_results) ? run.markdown_results : [];
    const byId = new Map(saved.map((item) => [item.question_id, item]));
    const results = questions.map((question) => ({question, result: byId.get(question.id) || {question_id: question.id, problem: question.problem, status: "pending"}}));
    const complete = results.filter(({result}) => result.status === "ok").length;
    const failed = results.filter(({result}) => ["failed", "invalid_output", "truncated"].includes(result.status)).length;
    const unfinished = results.length - complete - failed;
    $("question-results-summary").textContent = questions.length
      ? `${complete} / ${questions.length} whole problems answered${failed ? ` · ${failed} request ${failed === 1 ? "error" : "errors"}` : ""}${unfinished ? ` · ${unfinished} unfinished` : ""}. ${pdfConcurrencyLabel(run)}. Each request includes every subpart of one numbered problem; answers and grades remain separate by subpart. ${reused ? "Reused saved split for unchanged Markdown; no splitting request was made for this run." : "Questions are saved in source order before solving."}`
      : "No saved problem split is available. Review the splitting response below; no solving requests are sent when splitting fails.";
    if (run.structuring_model) container.append(element("p", "field-hint", `${reused ? "Original splitting model" : "Splitting model"}: ${run.structuring_model}`));
    if (run.markdown_preflight_error) container.append(element("p", "inline-error", run.markdown_preflight_error), element("p", "field-hint", "Adjust the linked diagrams and start a new run. This saved split remains available to review; individual problem retries are unavailable for this run."));
    if (typeof split.context === "string" && split.context) {
      const context = element("details", "assessment-reference");
      context.append(element("summary", "", "Shared exam context sent with each problem"), element("pre", "markdown-source", split.context)); container.append(context);
    }
    if (Array.isArray(split.warnings) && split.warnings.length) container.append(element("p", "field-hint", split.warnings.join(" ")));
    if (preparation?.source === "model" || reused) {
      const record = element("details", "assessment-reference");
      record.open = preparation.status !== "ok";
      record.append(element("summary", "", reused ? "Saved splitting response · Reused" : `Markdown splitting response · ${{ok: "Saved", running: "Running", failed: "Failed", truncated: "Incomplete", invalid_output: "Invalid format"}[preparation.status] || "Pending"}`));
      if (reused) record.append(element("p", "field-hint", "This is the original boundary response. Reusing it makes no splitting API call and adds no splitting tokens to this run."));
      if (preparation.error) record.append(element("p", "inline-error", preparation.error));
      record.append(element("pre", "markdown-source", preparation.raw_response || "No splitting response was saved.")); container.append(record);
    }
    results.forEach(({question, result: item}) => {
      const record = element("details", "question-response markdown-question-response");
      const summary = element("summary");
      const status = {ok: "Answered", truncated: "Incomplete", failed: "Failed", invalid_output: "Review response", running: "Running", pending: "Pending"}[item.status] || "Unfinished";
      summary.append(element("span", "question-response-title", partLabel({problem: question.problem})), element("span", `tag${["failed", "invalid_output", "truncated"].includes(item.status) ? " failed" : ""}`, status)); record.append(summary);
      const body = element("div", "question-response-body"); const usage = item.usage || {};
      const metadata = [Number.isInteger(question.start_line) && Number.isInteger(question.end_line) ? `Source lines ${question.start_line}–${question.end_line}` : null,
        Array.isArray(question.source_pages) && question.source_pages.length ? `Source pages ${question.source_pages.join(", ")}` : null,
        Number.isFinite(item.latency_seconds) ? `${quantity(item.latency_seconds)} s` : null,
        Number.isFinite(usage.output_tokens ?? usage.completion_tokens) ? `${quantity(usage.output_tokens ?? usage.completion_tokens, 0)} output tokens` : null,
        item.finish_reason ? `Finish: ${item.finish_reason}` : null].filter(Boolean);
      if (metadata.length) body.append(element("p", "field-hint question-response-meta", metadata.join(" · ")));
      const source = element("details", "assessment-reference");
      source.append(element("summary", "", "Saved whole problem Markdown"), element("pre", "markdown-source", question.markdown || "No question text was saved.")); body.append(source);
      const diagrams = imageGallery(run.markdown_question_images?.[question.id], "Problem diagrams sent to the solver"); if (diagrams) body.append(diagrams);
      if (item.error) body.append(element("p", "inline-error", item.error));
      (item.answers || []).forEach((answer) => {
        const answerBlock = element("section", "pdf-subpart-answer"); answerBlock.append(element("h4", "", partLabel(answer)));
        if (answer.selected_option) answerBlock.append(element("p", "question-selected-option", `Selected option: ${answer.selected_option}`));
        answerBlock.append(element("p", "answer-text question-answer-text", answer.answer || "No answer returned.")); body.append(answerBlock);
      });
      const raw = element("details", "assessment-reference"); raw.append(element("summary", "", "Original solver response"), element("pre", "markdown-source", item.raw_response || "No solver response was saved for this problem.")); body.append(raw);
      if (!run.markdown_preflight_error && ["failed", "truncated", "invalid_output", "pending", "running", "missing"].includes(item.status)) body.append(solverPartRetry(run, item), element("p", "field-hint", "Retry uses this saved problem and shared context without splitting Markdown again. All its subparts are replaced together in a new run; other problems are reused."));
      record.append(body); container.append(record);
    });
  }
  function markdownPreparationRecord(preparation, title) {
    if (!preparation) return null;
    const reused = preparation.source === "cached";
    const record = element("details", "assessment-reference"); record.open = preparation.status !== "ok";
    record.append(element("summary", "", `${title} · ${reused ? "Reused" : {ok: "Saved", running: "Running", failed: "Failed", truncated: "Incomplete", invalid_output: "Invalid format"}[preparation.status] || "Pending"}`));
    if (reused) record.append(element("p", "field-hint", "This is the original preparation response. Reusing the saved plan makes no preparation API call and adds no preparation tokens to this run."));
    if (preparation.error) record.append(element("p", "inline-error", preparation.error));
    record.append(element("pre", "markdown-source", preparation.raw_response || "No preparation response was saved."));
    return record;
  }
  function renderContextScopes(container, split) {
    if (!split.context_ranges?.length) return;
    const panel = element("details", "assessment-reference");
    panel.append(element("summary", "", "Questions sharing context and figures"));
    for (const range of split.context_ranges) {
      const scope = range.applies_to?.length ? range.applies_to.join(", ") : "All questions";
      panel.append(element("p", "field-hint", `Lines ${range.start_line}–${range.end_line} · ${scope}`));
    }
    container.append(panel);
  }
  function diagramDescriptionDetails(description, title = "Saved diagram description") {
    const details = element("details", "assessment-reference diagram-description");
    const location = [Number.isInteger(description.start_line) && Number.isInteger(description.end_line)
      ? `Source lines ${description.start_line}–${description.end_line}` : null,
      Array.isArray(description.source_pages) && description.source_pages.length
        ? `Source pages ${description.source_pages.join(", ")}` : null].filter(Boolean);
    details.append(element("summary", "", title));
    if (location.length) details.append(element("p", "field-hint", location.join(" · ")));
    if (description.applies_to?.length) details.append(element("p", "field-hint",
      `Shared by ${description.applies_to.join(", ")}`));
    details.append(element("pre", "markdown-source", description.text || "No description text was saved."));
    return details;
  }
  function diagramContextOverview(plan) {
    if (!sharedDiagramPlan(plan)) return null;
    const section = element("section", "diagram-context-coverage");
    const descriptions = Array.isArray(plan.diagram_descriptions) ? plan.diagram_descriptions : [];
    const coverage = plan.diagram_coverage || {};
    const unmapped = Array.isArray(coverage.unmapped_refs) ? [...new Set(coverage.unmapped_refs)] : [];
    const ambiguous = Array.isArray(coverage.ambiguous_refs) ? [...new Set(coverage.ambiguous_refs)] : [];
    const inherited = inheritedFigurePlan(plan);
    const selection = inherited || plan.policy === "markdown-numbered-groups-diagrams-v3" ? plan.source_selection : null;
    const sourceBlocked = selection?.status === "blocked";
    const blocked = coverage.status === "blocked" || unmapped.length || ambiguous.length;
    section.append(element("h4", "", "Shared diagram context"));
    section.append(element("p", blocked || sourceBlocked ? "inline-error" : "field-hint", sourceBlocked
      ? "Solving has not started: question and solution boundaries need review. Uncertain material is withheld from solver inputs."
      : blocked
      ? `Solving has not started: diagram mappings need review. ${unmapped.length} unmapped · ${ambiguous.length} ambiguous.`
      : descriptions.length ? `${descriptions.length} question ${descriptions.length === 1 ? "description is" : "descriptions are"} mapped to the saved subquestions.`
        : "No figure-description blocks were found in the question text."));
    if (Number.isInteger(coverage.excluded_count) && coverage.excluded_count > 0)
      section.append(element("p", "field-hint", `${coverage.excluded_count} solution ${coverage.excluded_count === 1 ? "description was" : "descriptions were"} excluded from solver context.`));
    const exclusions = Array.isArray(selection?.excluded_ranges) ? selection.excluded_ranges.length : 0;
    if (exclusions) section.append(element("p", "field-hint", `${exclusions} identified solution ${exclusions === 1 ? "region was" : "regions were"} excluded, including its text and linked images. These exclusions do not by themselves block solving.`));
    section.append(element("p", "field-hint", inherited
      ? "Each numbered subquestion inherits the figures in its parent problem and in shared context that applies to that problem. Only an explicit restriction validated against the source can narrow this scope. A problem without numbered subquestions stays together."
      : "Descriptions are copied verbatim from the question extraction. Shared and later figures can be attached to several subquestions, independently of earlier-answer dependencies."));
    if (inherited && plan.figure_exceptions?.length) {
      const panel = element("details", "assessment-reference");
      panel.append(element("summary", "", `Validated figure restrictions · ${plan.figure_exceptions.length}`));
      for (const rule of plan.figure_exceptions) {
        const parent = plan.questions?.find((q) => q.parent_id === rule.parent_id);
        panel.append(element("p", "field-hint",
          `Figure line ${rule.figure_line} · Parent ${parent?.problem || rule.parent_id} · Only ${rule.subproblems.join(", ")} · Evidence line ${rule.evidence_line}`));
      }
      section.append(panel);
    }
    if (inherited && coverage.outside_refs?.length) {
      const panel = element("details", "assessment-reference");
      panel.append(element("summary", "", `Descriptions outside selected ranges · ${coverage.outside_refs.length}`),
        element("p", "field-hint", "These descriptions fall outside all problem and shared context ranges. They are omitted from solver inputs and do not block solving."));
      for (const id of coverage.outside_refs) {
        const lines = /^diagram_(\d+)_(\d+)$/.exec(id);
        panel.append(element("p", "field-hint", lines ? `${id} · Source lines ${lines[1]}–${lines[2]}` : id));
      }
      section.append(panel);
    }
    const byId = new Map(descriptions.map((description) => [description.id, description]));
    [...new Set([...unmapped, ...ambiguous])].forEach((id) => {
      const description = byId.get(id);
      if (description) section.append(diagramDescriptionDetails(description,
        `${unmapped.includes(id) ? "Unmapped" : "Ambiguous"} description · ${id}`));
    });
    return section;
  }
  function attachedDiagramContext(plan, question) {
    if (!sharedDiagramPlan(plan)) return null;
    const section = element("section", "attached-diagram-context");
    const byId = new Map((Array.isArray(plan.diagram_descriptions) ? plan.diagram_descriptions : []).map((description) => [description.id, description]));
    const refs = Array.isArray(question.diagram_refs) ? [...new Set(question.diagram_refs)] : [];
    section.append(element("h4", "", "Attached diagram descriptions"));
    if (!refs.length) section.append(element("p", "field-hint", "No diagram descriptions are attached to this subquestion."));
    refs.forEach((id) => {
      const description = byId.get(id);
      if (description) section.append(diagramDescriptionDetails(description,
        `${inheritedFigurePlan(plan) ? "Inherited figure" : "Diagram description"} · ${id}`));
      else section.append(element("p", "inline-error", "An attached diagram description is missing from this saved plan."));
    });
    if (refs.length) section.append(element("p", "field-hint", "Each referenced description is included once in each candidate’s input, the selection judge’s input when used, and the grader’s context."));
    return section;
  }
  function attachedCoursePassages(passages) {
    if (!Array.isArray(passages) || !passages.length) return null;
    const section = element("section", "attached-diagram-context");
    section.append(element("h4", "", "Attached course passages"));
    for (const passage of passages) {
      const details = element("details", "assessment-reference");
      const pages = Number.isInteger(passage.page_start)
        ? Number.isInteger(passage.page_end) && passage.page_end !== passage.page_start
          ? `Pages ${passage.page_start}–${passage.page_end}`
          : `Page ${passage.page_start}`
        : null;
      const location = [passage.source, pages, passage.heading].filter(Boolean).join(" · ");
      details.append(element("summary", "", passage.topic || passage.id));
      if (location) details.append(element("p", "field-hint", location));
      details.append(element("pre", "markdown-source", passage.content));
      section.append(details);
    }
    return section;
  }
  function renderMarkdownSubquestionResults(run, reset) {
    const panel = $("question-results-panel"); panel.hidden = false; if (reset) panel.open = false;
    const grouped = numberedGroups(run);
    panel.querySelector("summary>span").replaceChildren(document.createTextNode(grouped ? "Numbered subquestion responses " : "Markdown subquestion responses "), element("small", "", pdfConcurrencyLabel(run)));
    const container = $("question-results"); container.replaceChildren();
    const plan = run.subquestion_plan || {}; const split = run.markdown_split || {};
    renderContextScopes(container, split);
    const questions = Array.isArray(plan.questions) ? plan.questions : [];
    const byQuestion = new Map(questions.map((question) => [question.id, question]));
    const byResult = new Map((run.markdown_results || []).map((item) => [item.question_id, item]));
    const results = questions.map((question) => ({question, result: byResult.get(question.id) || {question_id: question.id, status: "pending"}}));
    const complete = results.filter(({result}) => result.status === "ok").length;
    const blocked = results.filter(({result}) => result.blocked_by?.length).length;
    const failed = results.filter(({result}) => !result.blocked_by?.length && !(formattingRetry(run, result) && !result.formatting) && ["failed", "invalid_output", "truncated"].includes(result.status)).length;
    const unfinished = results.length - complete - blocked - failed;
    const label = (id) => byQuestion.has(id) ? partLabel(byQuestion.get(id)) : id;
    $("question-results-summary").textContent = questions.length
      ? `${complete} / ${questions.length} ${grouped ? "numbered subquestions" : "subquestions"} answered${failed ? ` · ${failed} request ${failed === 1 ? "error" : "errors"}` : ""}${blocked ? ` · ${blocked} blocked by earlier failures` : ""}${unfinished ? ` · ${unfinished} unfinished` : ""}. ${pdfConcurrencyLabel(run)}. ${grouped ? "Each request keeps its nested parts together. Grades remain separate by part. " : ""}Independent questions run together; dependent questions wait and receive only the required earlier solver answers. ${run.subquestion_preparation?.source === "cached" ? "Reused the saved question boundaries and dependencies." : "Questions, givens and dependencies are saved before solving."}`
      : "No saved subquestion plan is available yet. Subquestions are planned before solving; check the preparation responses below.";
    if (run.structuring_model) container.append(element("p", "field-hint", `Boundary model: ${run.structuring_model}`));
    const fullResponse = run.answer_formatting_policy === "full-response-v1";
    if (fullResponse) container.append(element("p", "field-hint", "Each grading vote reads the full solver response and scores each part separately."));
    else if (run.answer_formatting_policy) container.append(element("p", "field-hint", `Answer formatter: ${run.formatter_model || "Qwen"}. The solver answers freely; formatting keeps its original wording. Missing answers are marked, never filled in.`));
    if (run.subquestion_preparation && (run.subquestion_structuring_model || run.structuring_model)) container.append(element("p", "field-hint", `Subquestion planning model: ${run.subquestion_structuring_model || run.structuring_model}`));
    if (run.markdown_preflight_error) container.append(element("p", "inline-error", run.markdown_preflight_error), element("p", "field-hint", "Adjust the linked diagrams or description mappings and start a new run. The saved plans remain available to review; individual retries are unavailable for this run."));
    const diagramCoverage = diagramContextOverview(plan); if (diagramCoverage) container.append(diagramCoverage);
    if (split.context) {
      const shared = element("details", "assessment-reference");
      shared.append(element("summary", "", "Saved shared exam context"), element("pre", "markdown-source", split.context)); container.append(shared);
    }
    const warnings = [...(split.warnings || []), ...(plan.warnings || [])];
    if (warnings.length) container.append(element("p", "field-hint", [...new Set(warnings)].join(" ")));
    [markdownPreparationRecord(run.question_preparation, "Whole-problem boundary response"), markdownPreparationRecord(run.subquestion_preparation, "Subquestion planning response")].filter(Boolean).forEach((record) => container.append(record));
    results.forEach(({question, result: item}) => {
      const record = element("details", "question-response markdown-question-response"); const summary = element("summary");
      const lastStage = run.plan_verify === PLAN_VERIFY && item.status === "ok"
        ? run.plan_verify_results?.[question.id]?.attempts?.at(-1)?.stage : null;
      const check = lastStage === "verifier" ? "Solver check passed" : lastStage === "fix" ? "Final fix unverified" : null;
      const status = item.blocked_by?.length ? "Blocked by earlier failure" : formattingRetry(run, item) ? (item.formatting ? "Formatting failed" : "Awaiting formatting") : {ok: "Answered", truncated: "Incomplete", failed: "Failed", invalid_output: "Review response", running: "Running", pending: "Waiting"}[item.status] || "Unfinished";
      summary.append(element("span", "question-response-title", partLabel(question)), element("span", `tag${!(formattingRetry(run, item) && !item.formatting) && ["failed", "invalid_output", "truncated"].includes(item.status) ? " failed" : ""}`, check || status)); record.append(summary);
      const body = element("div", "question-response-body"); const usage = item.usage || {};
      const metadata = [Number.isInteger(question.start_line) && Number.isInteger(question.end_line) ? `Source lines ${question.start_line}–${question.end_line}` : null,
        question.source_pages?.length ? `Source pages ${question.source_pages.join(", ")}` : null,
        Number.isFinite(item.latency_seconds) ? `${quantity(item.latency_seconds)} s` : null,
        Number.isFinite(usage.output_tokens ?? usage.completion_tokens) ? `${quantity(usage.output_tokens ?? usage.completion_tokens, 0)} output tokens` : null,
        item.finish_reason ? `Finish: ${item.finish_reason}` : null].filter(Boolean);
      if (metadata.length) body.append(element("p", "field-hint question-response-meta", metadata.join(" · ")));
      body.append(element("p", "field-hint", question.depends_on?.length ? `Requires earlier solver answers: ${question.depends_on.map(label).join(" · ")}.` : "Independent question; it does not receive earlier solver answers."));
      if (grouped && question.answer_labels?.some(Boolean)) body.append(element("p", "field-hint", `Parts sent together: ${question.answer_labels.filter(Boolean).join(" · ")}. Each part is graded separately.`));
      const source = element("details", "assessment-reference");
      source.append(element("summary", "", grouped ? "Saved subquestion with all its nested parts" : "Saved target subquestion"), element("pre", "markdown-source", question.markdown || "No question text was saved.")); body.append(source);
      if (question.context) {
        const givens = element("details", "assessment-reference");
        givens.append(element("summary", "", "Selected problem givens"), element("pre", "markdown-source", question.context)); body.append(givens);
      }
      const descriptions = attachedDiagramContext(plan, question); if (descriptions) body.append(descriptions);
      const course = attachedCoursePassages(run.course_passages?.[question.id]); if (course) body.append(course);
      const sentImages = grouped ? (run.question_images?.[`${question.id}_part_1`] || []) : (run.question_images?.[question.id] || run.markdown_question_images?.[question.parent_id]);
      const diagrams = imageGallery(sentImages, "Diagrams sent with this subquestion"); if (diagrams) body.append(diagrams);
      if (item.dependency_context?.length) {
        const dependencies = element("details", "assessment-reference"); dependencies.append(element("summary", "", "Earlier solver answers sent as context"));
        item.dependency_context.forEach((previous) => {
          const previousAnswer = element("section", "pdf-subpart-answer"); previousAnswer.append(element("h4", "", partLabel(previous)));
          if (previous.question) previousAnswer.append(element("pre", "markdown-source", previous.question));
          const previousParts = Array.isArray(previous.answers) ? previous.answers : [previous.answer || {}];
          (fullResponse ? previousParts.slice(0, 1) : previousParts).forEach((answer) => {
            if (!fullResponse && Array.isArray(previous.answers)) previousAnswer.append(element("h5", "", partLabel(answer)));
            if (answer.selected_option) previousAnswer.append(element("p", "question-selected-option", `Selected option: ${answer.selected_option}`));
            previousAnswer.append(element("p", "answer-text question-answer-text", answer.answer || answer.text || "No answer text was saved."));
          }); dependencies.append(previousAnswer);
        }); body.append(dependencies);
      }
      if (item.error) body.append(element("p", "inline-error", item.error));
      if (item.blocked_by?.length) body.append(element("p", "field-hint", `No solver request was sent: ${item.blocked_by.map(label).join(" · ")} did not complete. Retry the failed prerequisite; its dependent parts will run afterward.`));
      if (fullResponse && item.answers?.length) {
        body.append(element("h4", "", item.answers.map(partLabel).join(" · ")),
                    element("p", "answer-text question-answer-text", item.raw_response));
      } else (item.answers || []).forEach((answer) => {
        const answerBlock = element("section", "pdf-subpart-answer"); answerBlock.append(element("h4", "", partLabel(answer)));
        if (answer.selected_option) answerBlock.append(element("p", "question-selected-option", `Selected option: ${answer.selected_option}`));
        answerBlock.append(element("p", "answer-text question-answer-text", answer.answer || "No answer returned.")); body.append(answerBlock);
      });
      if (!fullResponse || !item.answers?.length) {
        const raw = element("details", "assessment-reference"); raw.append(element("summary", "", "Original solver response"), element("pre", "markdown-source", item.raw_response || "No solver response was saved for this subquestion.")); body.append(raw);
      }
      if (item.formatting) {
        const formatting = item.formatting;
        body.append(element("p", "field-hint", `Formatting: ${formatting.model} · ${formatting.status === "ok" ? "Ready for grading" : "Failed"} · ${quantity(formatting.latency_seconds)} s · ${quantity(formatting.usage?.output_tokens, 0)} output tokens`));
        if (formatting.missing_answer_ids?.length) body.append(element("p", "field-hint", `${formatting.missing_answer_ids.length} part(s) had no answer in the solver response. No replacement answer was generated.`));
        const mapping = element("details", "assessment-reference");
        mapping.append(element("summary", "", "Formatter response"), element("pre", "markdown-source", formatting.raw_response || "No formatter response was saved.")); body.append(mapping);
      }
      if (!run.markdown_preflight_error && !item.blocked_by?.length && ["failed", "truncated", "invalid_output", "pending", "running", "missing"].includes(item.status)) body.append(solverPartRetry(run, item), element("p", "field-hint", formattingRetry(run, item) ? "Retry uses the saved answer and repeats only formatting for this subquestion. Dependent subquestions can then continue." : grouped ? "Retry sends this entire subquestion with all its nested parts, then reruns dependent subquestions with fresh answers. Independent answers and the original run are preserved; no new preparation is needed." : "Retry uses the saved plan and reruns this subquestion and its dependent descendants with fresh dependency answers. Independent answers are reused in the new run; the original run is preserved."));
      record.append(body); container.append(record);
    });
  }
  function renderQuestionResults(run, reset = false) {
    if (run.execution_mode === "page_batches") { renderBatchResults(run, reset); return; }
    if (run.execution_mode === "markdown_subquestions") { renderMarkdownSubquestionResults(run, reset); return; }
    if (run.execution_mode === "markdown_questions") { renderMarkdownQuestionResults(run, reset); return; }
    const savedResults = Array.isArray(run.question_results) ? run.question_results : [];
    const panel = $("question-results-panel"); const container = $("question-results"); container.replaceChildren();
    panel.querySelector("summary>span").replaceChildren(document.createTextNode("Question responses "), element("small", "", "Separate requests"));
    panel.hidden = run.execution_mode !== "per_question" && !savedResults.length;
    if (reset) panel.open = false;
    if (panel.hidden) return;
    const inventory = solverQuestions(run)?.questions || [];
    const byId = new Map(inventory.map((question) => [question.question_id, question]));
    const savedById = new Map(savedResults.map((item) => [item.question_id, item]));
    const results = inventory.map((question) => savedById.get(question.question_id) || {
      question_id: question.question_id, problem: question.problem, subproblem: question.subproblem, status: "pending",
    }).concat(savedResults.filter((item) => !byId.has(item.question_id)));
    const total = results.length;
    const answered = results.filter((item) => item.status === "ok").length;
    const failed = results.filter((item) => ["failed", "invalid_output", "truncated"].includes(item.status)).length;
    const remaining = Math.max(0, total - answered - failed);
    $("question-results-summary").textContent = total
      ? `${answered} / ${total} questions answered${failed ? ` · ${failed} request ${failed === 1 ? "error" : "errors"}` : ""}${remaining ? ` · ${remaining} unfinished` : ""}. Each question uses a separate request.${run.question_preparation?.source === "model" ? " Questions were first prepared from Markdown." : ""}`
      : "No question responses were saved. Check the run’s error above for a preparation or connection failure.";
    results.forEach((item) => {
      const question = byId.get(item.question_id);
      const record = element("details", "question-response");
      const summary = element("summary");
      const title = element("span", "question-response-title", partLabel(item.problem ? item : question || item));
      const status = {ok: "Answered", truncated: "Incomplete", failed: "Failed", invalid_output: "Review response", running: "Running", pending: "Not started"}[item.status] || "Unfinished";
      summary.append(title, element("span", `tag${["failed", "invalid_output", "truncated"].includes(item.status) ? " failed" : ""}`, status)); record.append(summary);
      const body = element("div", "question-response-body");
      const usage = item.usage || {}; const outputTokens = usage.output_tokens ?? usage.completion_tokens;
      const metadata = [Number.isFinite(item.latency_seconds) ? `${quantity(item.latency_seconds)} s` : null,
        Number.isFinite(outputTokens) ? `${quantity(outputTokens, 0)} output tokens` : null,
        item.finish_reason ? `Finish: ${item.finish_reason}` : null].filter(Boolean);
      if (metadata.length) body.append(element("p", "field-hint question-response-meta", metadata.join(" · ")));
      const diagrams = imageGallery(run.question_images?.[item.question_id]); if (diagrams) body.append(diagrams);
      if (item.error) body.append(element("p", "inline-error", item.error));
      if (item.answer && typeof item.answer.answer === "string") {
        if (item.answer.selected_option) body.append(element("p", "question-selected-option", `Selected option: ${item.answer.selected_option}`));
        body.append(element("p", "answer-text question-answer-text", item.answer.answer));
      }
      const raw = element("details", "assessment-reference");
      raw.append(element("summary", "", "Original response"), element("pre", "markdown-source", item.raw_response || "No response was saved for this question."));
      body.append(raw);
      if (run.execution_mode === "per_question" && ["failed", "truncated", "invalid_output", "pending", "running", "missing"].includes(item.status)) body.append(solverPartRetry(run, item));
      record.append(body); container.append(record);
    });
  }
  function renderRun(run, resetMaterials = false) {
    const newAssessmentView = resetMaterials || state.run?.id !== run.id;
    if (newAssessmentView) { resetAssessments(); resetRunSolutionPages(); }
    state.run = run; state.dirty = false;
    state.draft = (run.grading?.items || []).map((item) => ({id: item.id, problem: item.problem || "", subproblem: item.subproblem || "", points: item.points ?? null, max_points: item.max_points, notes: item.notes || ""}));
    $("run-detail").hidden = false;
    $("run-title").textContent = run.model || "Baseline model";
    const usage = run.usage || {};
    const tokens = usage.output_tokens ?? usage.completion_tokens;
    const diagnostics = run.response_diagnostics || {};
    $("run-meta").textContent = [
      datetime(run.created_at), executionLabel(run), `${quantity(run.latency_seconds)} s`,
      run.parent_id ? "Partial retry · original run preserved" : null,
      tokens !== undefined ? `${quantity(tokens, 0)} output tokens` : null,
      reasoningLabel(run), selectionLabel(run), run.course_retrieval ? `Course RAG · ${run.course_retrieval.filename}` : null, run.finish_reason ? `Finish: ${run.finish_reason}` : null,
      typeof diagnostics.reasoning_tokens === "number" ? `${quantity(diagnostics.reasoning_tokens, 0)} reasoning tokens` : diagnostics.reasoning_present ? "Reasoning reported" : null,
      diagnostics.final_answer_present === false ? "No final answer returned" : null,
    ].filter(Boolean).join(" · ");
    renderPythonSummary(run);
    renderPlanVerifySummary(run);
    $("run-status").textContent = runStatus(run);
    $("run-status").classList.toggle("failed", run.status !== "ok");
    errorAt("run-failure", run.status !== "ok" ? (run.error || "The baseline did not complete. Review any saved output before manually grading this run.") : "");
    const snapshotChanged = !!run.exam_sha256 && !!state.exam?.sha256 && run.exam_sha256 !== state.exam.sha256;
    $("snapshot-notice").hidden = !snapshotChanged;
    $("snapshot-panel").hidden = !snapshotChanged;
    $("snapshot-markdown").textContent = run.exam_markdown || "";
    const savedImages = [...Object.values(run.question_images || {}), ...Object.values(run.markdown_question_images || {})].some((images) => previewableImages(images).length);
    const legacyTextOnly = !!run.exam_id && !["page_batches", "markdown_questions", "markdown_subquestions"].includes(run.execution_mode) && !Object.prototype.hasOwnProperty.call(run, "question_images");
    $("run-image-notice").textContent = legacyTextOnly
      ? "This saved exam run used text only. Diagram images were not sent to the solver."
      : savedImages ? (run.execution_mode === "page_batches" ? "The actual PDF pages are saved with this run. Solution pages are kept separately for grading only." : "Question diagrams are saved with this run and remain available for grading if the extraction files change.") : "";
    $("run-image-notice").hidden = !legacyTextOnly && !savedImages;
    $("raw-response").textContent = run.raw_response || "No model response was saved.";
    $("raw-response-panel").hidden = ["per_question", "page_batches", "markdown_questions", "markdown_subquestions"].includes(run.execution_mode) && !run.raw_response;
    $("raw-response-title").textContent = ["per_question", "page_batches", "markdown_questions", "markdown_subquestions"].includes(run.execution_mode) ? "Combined model responses" : "Full model response";
    $("raw-response-note").textContent = run.execution_mode === "page_batches" ? "Saved page-group outputs" : run.execution_mode === "markdown_subquestions" ? "Saved subquestion outputs" : run.execution_mode === "markdown_questions" ? "Saved whole-problem outputs" : run.execution_mode === "per_question" ? "Saved question outputs" : "Original output";
    renderQuestionResults(run, newAssessmentView);
    $("finalize-grading").checked = !!run.grading?.finalized;
    $("save-status").textContent = run.grading?.revision ? `${acceptedGraderSource(run) ? "Accepted grader score" : "Saved grading"} · revision ${run.grading.revision}` : "Manual grades stay local. No model request.";
    $("reload-run").hidden = true; errorAt("grade-error");
    const history = run.grade_history || []; $("grade-history-panel").hidden = !history.length;
    $("grade-history").replaceChildren();
    history.slice().reverse().forEach((entry) => {
      const grading = entry.grading || entry;
      const row = element("div", "grade-history-row");
      const accepted = grading.source?.kind === "model_assessment";
      row.append(element("strong", "", `Revision ${grading.revision ?? "—"}${accepted ? " · accepted grader score" : grading.finalized ? " · finalized" : " · draft"}`), element("span", "", datetime(grading.updated_at || entry.saved_at || entry.created_at || entry.timestamp)));
      if (grading.summary) row.append(element("small", "", markLabel(grading.summary, grading.finalized)));
      if (accepted) row.append(element("small", "", `${grading.source.model || "Configured grader"} · ${graderPolicyLabel(grading.source)}${grading.source.provisional ? " · provisional" : ""}`));
      $("grade-history").append(row);
    });
    renderAnswers(); renderSummary(); renderHistory(); renderModelScore();
    if (newAssessmentView) { useMaterials(); useSolverAnswers(); renderAssessmentHistory(); loadAssessments(true); loadRunSolutionPages(); }
    syncControls();
  }
  async function refreshState() {
    const data = await api("/api/state");
    state.exams = data.exams || []; state.demoOnly = !!data.demo_only;
    state.canDeleteRuns = data.can_delete_runs === true;
    state.canAttachSolutionPages = data.can_attach_solution_pages === true;
    state.canAcceptGraderScore = data.can_accept_grader_score === true;
    state.canPythonSolver = data.python_solver_available === true;
    state.canAnswerSelection = data.answer_selection_available === true;
    state.canPlanVerify = data.plan_verify === PLAN_VERIFY;
    state.canPlanVerifyPython = data.plan_verify_python === true;
    state.canDeepSeekPython = data.python_solver_pipelines?.deepseek_python === PYTHON_MODELS.deepseek_python;
    state.markdownSolverMode = ["whole_problems", "numbered_groups"].includes(data.markdown_solver_mode) ? data.markdown_solver_mode : "subquestions";
    state.fullResponse = data.markdown_answer_formatting === "full-response-v1";
    state.markdownAnswerFormatting = data.markdown_answer_formatting === "verbatim-answer-format-v1";
    if (Number.isInteger(data.max_active_jobs) && data.max_active_jobs > 0) state.maxActiveJobs = data.max_active_jobs;
    if (Number.isInteger(data.rate_limit?.requests_per_minute)) state.rateLimit = data.rate_limit.requests_per_minute;
    const warnings = Array.isArray(data.warnings) ? data.warnings : [];
    $("catalog-warning").textContent = warnings.join(" "); $("catalog-warning").hidden = !warnings.length;
    state.loading = false; renderExams(); syncControls();
    const active = Array.isArray(data.active_jobs) ? data.active_jobs : data.active_job ? [data.active_job] : [];
    active.forEach((item) => {
      const job = typeof item === "string" ? {id: item} : {...item, id: item.id || item.job_id};
      if (job.id) trackJob(job);
    });
    renderJobs(); syncControls();
    if (state.run && !state.solutionPages.loaded && !state.solutionPages.loading) loadRunSolutionPages();
    return data;
  }
  async function selectExam(id) {
    if (state.exam?.id === id) { state.pdfMode = false; renderExam(); closeSidebar(); return; }
    if (!(await canLeave())) return;
    const version = ++state.viewVersion; errorAt("page-error");
    const opening = $("exam-opening");
    opening.dataset.version = String(version); opening.hidden = false;
    closeSidebar(); $("main-scroll").scrollTop = 0;
    try {
      const exam = await api(`/api/exams/${encodeURIComponent(id)}`);
      if (version !== state.viewVersion) return;
      state.exam = exam; state.pdfMode = false; state.run = null; state.draft = []; state.dirty = false; state.selectedRuns.clear(); resetAssessments(); resetRunSolutionPages();
      $("run-delete-status").textContent = ""; errorAt("run-delete-error");
      $("run-detail").hidden = true; $("exam-preview").open = false;
      renderExam();
    } catch (error) { if (version === state.viewVersion) errorAt("page-error", error.message); }
    finally { if (opening.dataset.version === String(version)) opening.hidden = true; }
  }
  async function selectRun(id, protect = true) {
    if (protect && !(await canLeave())) return;
    const version = ++state.viewVersion; errorAt("page-error");
    try {
      const run = await api(`/api/exam-runs/${encodeURIComponent(id)}`);
      if (version !== state.viewVersion) return;
      renderRun(run, true);
    } catch (error) { if (version === state.viewVersion) errorAt("page-error", error.message); }
  }
  function settingsValid() {
    if (!["", "low", "high", "max"].includes($("reasoning-effort").value)) {
      errorAt("settings-error", "Choose Provider default, Low, High, or Max reasoning effort."); return false;
    }
    errorAt("settings-error"); return true;
  }
  async function completedJob(tracked, job) {
    const result = {...tracked, ...job};
    state.finishedJobs = [result, ...state.finishedJobs.filter((item) => item.id !== tracked.id)].slice(0, 4);
    state.jobs.delete(tracked.id); state.jobTimers.delete(tracked.id); renderJobs(); syncControls();
    await refreshState();
    if (job.error) errorAt("page-error", job.error);
    const version = state.viewVersion; const currentExam = state.exam?.id;
    const assessmentJob = result.kind === "assessment" || !!job.assessment_id;
    if (currentExam) {
      const updated = await api(`/api/exams/${encodeURIComponent(currentExam)}`);
      if (!state.deletingRuns && state.viewVersion === version && state.exam?.id === currentExam) { state.exam = updated; renderExam(); }
    }
    if (assessmentJob) {
      if (state.run?.id === result.run_id) await loadAssessments();
      return;
    }
    const clean = !state.saving && !state.deletingRuns && !state.dirty && !state.materialsDirty && !state.customDirty && !state.pdf.dirty && !state.solutionPages.dirty && !state.solutionPages.saving && !state.solutionPages.loading && !state.solutionPages.documentLoading;
    const unchanged = tracked.originVersion === state.viewVersion;
    let samePDF = false;
    try { samePDF = state.pdfMode && tracked.originPDF === state.pdf.document?.id && tracked.pdfSnapshot === JSON.stringify(pdfPayload()); } catch (_) {}
    // A background completion must never replace a different exam or an edited draft.
    if (clean && unchanged && result.run_id && result.exam_id && (samePDF || (!state.pdfMode && result.exam_id === state.exam?.id))) {
      await selectExam(result.exam_id);
      if (state.exam?.id === result.exam_id) await selectRun(result.run_id, false);
    } else if (clean && unchanged && result.kind === "demo" && !state.exam && state.exams.length) await selectExam(state.exams[0].id);
    syncControls();
  }
  async function pollJob(id) {
    const tracked = state.jobs.get(id); if (!tracked) return;
    try {
      const job = await api(`/api/jobs/${encodeURIComponent(id)}`);
      const current = state.jobs.get(id); if (!current) return;
      if (["complete", "completed", "done", "failed"].includes(job.status)) {
        await completedJob(current, job); return;
      }
      const updated = {...current, ...job, id};
      state.jobs.set(id, updated); renderJobs();
      // Progress and request timers only affect the job panel.
      if (["kind", "exam_id", "run_id", "source_run_id"].some((key) => updated[key] !== current[key])) syncControls();
      state.jobTimers.set(id, window.setTimeout(() => pollJob(id), 900));
    } catch (error) {
      // Keep tracking other jobs and retry this local status request; no model request is retried.
      if (!state.jobs.has(id)) return;
      if (error.status >= 400 && error.status < 500) {
        state.jobs.delete(id); state.jobTimers.delete(id); renderJobs(); syncControls();
        errorAt("page-error", `${error.message} Refresh to reconnect; saved runs remain in the exam list.`); return;
      }
      state.jobs.set(id, {...tracked, stage: "Status unavailable · reconnecting…"}); renderJobs();
      state.jobTimers.set(id, window.setTimeout(() => pollJob(id), 2000));
      errorAt("page-error", `${error.message} Saved runs remain available in the exam list.`); syncControls();
    }
  }
  $("run-solution-panel").addEventListener("toggle", () => {
    if ($("run-solution-panel").open && !state.solutionPages.libraryLoaded && !state.solutionPages.libraryLoading) loadRunSolutionLibrary();
  });
  $("run-solution-folder-form").addEventListener("submit", (event) => { event.preventDefault(); loadRunSolutionLibrary($("run-solution-folder").value); });
  $("run-solution-refresh-library").addEventListener("click", async () => { if (!state.solutionPages.loaded) await loadRunSolutionPages(); await loadRunSolutionLibrary(null, true); });
  $("run-solution-document").addEventListener("change", () => selectRunSolutionDocument($("run-solution-document").value));
  $("run-solution-preview-button").addEventListener("click", previewRunSolutions);
  $("run-solution-preview-group").addEventListener("change", renderRunSolutionPreview);
  $("run-solution-preview-prev").addEventListener("click", () => moveRunSolutionPreview(-1));
  $("run-solution-preview-next").addEventListener("click", () => moveRunSolutionPreview(1));
  $("run-solution-reuse").addEventListener("click", openSolutionPageSetups);
  $("apply-solution-page-setup").addEventListener("click", loadSolutionPageSetup);
  $("cancel-solution-page-setup").addEventListener("click", closeSolutionPageSetups);
  $("solution-page-setup-dialog").addEventListener("cancel", (event) => { event.preventDefault(); closeSolutionPageSetups(); });
  $("run-solution-save").addEventListener("click", saveRunSolutionPages);
  $("run-solution-discard").addEventListener("click", () => loadRunSolutionPages(true));
  $("pdf-mode-button").addEventListener("click", openPDF);
  $("pdf-edit-groups").addEventListener("click", openPDF);
  $("pdf-folder-form").addEventListener("submit", async (event) => {
    event.preventDefault(); const pdf = state.pdf;
    if (pdf.loading) return;
    const folder = $("pdf-folder").value.trim(); if (!folder) { errorAt("pdf-error", "Enter a local folder path."); return; }
    if (!(await canLeave(true))) return;
    pdf.loading = true; syncPDFControls(); errorAt("pdf-error");
    try {
      const result = await api("/api/pdf-folder", {folder});
      pdf.documents = result.documents || []; pdf.document = null; pdf.solution = null; pdf.batches = []; pdf.images = []; pdf.previewPages = []; pdf.dirty = false; ++pdf.previewVersion;
      $("pdf-folder").value = result.folder || folder; renderPDFDocuments(); renderPDFBatches();
      await refreshMatchingSolution();
      if (!pdf.documents.length) errorAt("pdf-error", "No PDF files were found in that folder.");
    } catch (error) { errorAt("pdf-error", error.message); }
    finally { pdf.loading = false; syncPDFControls(); }
  });
  $("pdf-document").addEventListener("change", () => selectPDFDocument($("pdf-document").value));
  $("pdf-solution-document").addEventListener("change", async () => {
    const pdf = state.pdf; const id = $("pdf-solution-document").value; pdf.loading = true; syncPDFControls(); errorAt("pdf-error");
    try {
      pdf.solution = id ? await api(`/api/pdf-documents/${encodeURIComponent(id)}`) : null;
      pdfChanged(); renderPDFDocuments();
      if ($("pdf-preview-source").value === "solution") {
        ++pdf.previewVersion; pdf.images = []; pdf.previewPages = [];
        $("pdf-preview-source").value = pdf.solution ? "solution" : "exam";
        const document = pdfDocumentFor($("pdf-preview-source").value); $("pdf-preview-range").value = document ? `1-${Math.min(8, document.page_count)}` : "1";
        if (document) await previewPDF(); else renderPDFPreview();
      }
    } catch (error) { errorAt("pdf-error", error.message); $("pdf-solution-document").value = pdf.solution?.id || ""; }
    finally { pdf.loading = false; syncPDFControls(); }
  });
  $("pdf-add-batch").addEventListener("click", () => { if (state.pdf.batches.length >= 500) { errorAt("pdf-error", "Use at most 500 page groups."); return; } const batch = newPDFBatch(); state.pdf.batches.push(batch); pdfChanged(); renderPDFBatches(); $("pdf-preview-batch").value = batch.id; renderPDFPreview(); });
  $("pdf-preview-button").addEventListener("click", previewPDF);
  $("pdf-preview-batch").addEventListener("change", renderPDFPreview);
  $("pdf-preview-source").addEventListener("change", () => { const document = pdfDocumentFor($("pdf-preview-source").value); state.pdf.images = []; state.pdf.previewPages = []; $("pdf-preview-range").value = document ? `1-${Math.min(8, document.page_count)}` : "1"; previewPDF(); });
  function movePDFPreview(direction) {
    const pdf = state.pdf; const document = pdfDocumentFor($("pdf-preview-source").value); if (!document) return;
    const first = direction > 0 ? Math.max(0, ...pdf.previewPages) + 1 : Math.max(1, Math.min(...pdf.previewPages) - 8);
    $("pdf-preview-range").value = `${first}-${Math.min(document.page_count, first + 7)}`; previewPDF();
  }
  $("pdf-preview-prev").addEventListener("click", () => movePDFPreview(-1));
  $("pdf-preview-next").addEventListener("click", () => movePDFPreview(1));
  $("pdf-save-plan").addEventListener("click", () => savePDFPlan());
  $("pdf-run-button").addEventListener("click", () => savePDFPlan(true));
  $("answer-strategy").addEventListener("change", () => { errorAt("run-error"); syncControls(); });
  $("course-chunks").addEventListener("change", () => {
    if (state.exam) state.courseSelections.set(state.exam.id, $("course-chunks").value);
    errorAt("run-error");
  });
  $("solver-pipeline").addEventListener("change", () => {
    if (pythonSelected()) {
      if (state.standardSolverModel === null) state.standardSolverModel = $("solver-model").value;
    } else {
      if (state.standardSolverModel !== null) $("solver-model").value = state.standardSolverModel;
      state.standardSolverModel = null;
      $("models-note").textContent = "Leave the model blank to use your local configuration.";
    }
    errorAt("run-error"); syncControls();
  });
  $("run-form").addEventListener("submit", async (event) => {
    event.preventDefault(); if (!state.exam || startingBlocked() || state.demoOnly) return;
    if (!settingsValid()) { $("settings-dialog").showModal(); return; }
    let payload;
    try { payload = examRunPayload(); }
    catch (error) { errorAt("run-error", error.message); return; }
    if (!(await canLeave())) return;
    const previousRun = state.run; const version = state.viewVersion;
    const examId = state.exam.id; const title = state.exam.title; const model = payload.model;
    const structured = !!state.exam.structured_questions;
    state.submitting = true; syncControls(); errorAt("run-error"); errorAt("page-error");
    try {
      const result = await api("/api/exam-run", payload);
      if (version === state.viewVersion && previousRun) renderRun(previousRun, true);
      trackJob({id: result.job_id, exam_id: examId, kind: "exam", title, model, solver_pipeline: payload.solver_pipeline, originVersion: version,
        stage: structured ? "Starting separate question requests…" : markdownRunPreparation().stage});
    } catch (error) { errorAt("run-error", error.message); }
    finally { state.submitting = false; syncControls(); }
  });
  async function startAssessment(allAnswers = false, customTest = false) {
    if (!assessmentAllowed() || startingBlocked() || currentAssessmentActive() || state.demoOnly || state.saving || state.assessmentLoading || solutionPagesPending()) return;
    const showError = customTest ? (message = "") => errorAt("custom-test-error", message) : assessmentError;
    showError();
    if (allAnswers) { state.materials.forEach((item) => { item.selected = true; }); renderMaterials(); }
    const customSelection = new Set(state.customAnswers.filter((item) => item.selected).map((item) => item.answer_id));
    const selected = state.materials.filter((item) => customTest ? customSelection.has(item.answer_id) : item.selected);
    if (!selected.length) { showError("Select at least one answer to assess."); return; }
    for (const item of selected) {
      if (item.rubric.some((criterion) => !criterion.description.trim() || !Number.isFinite(criterion.max_points) || criterion.max_points <= 0 || criterion.max_points > 1000)) {
        showError("Each rubric criterion needs a description and maximum points greater than zero and at most 1,000."); return;
      }
    }
    const runId = state.run.id; const examId = state.exam?.id; const version = state.viewVersion; const title = state.exam?.title;
    const materials = selected.map((item) => ({answer_id: item.answer_id, question: item.question.trim(), reference_solution: item.reference_solution.trim(), rubric: item.rubric.map((criterion) => ({...criterion, description: criterion.description.trim()}))}));
    const model = $("grader-model").value.trim();
    const submitted = {run_id: runId, model, budget: null, editorSnapshot: JSON.stringify(state.materials), savedSnapshot: materialSnapshot(materials), knownIds: new Set(state.assessments.map((assessment) => assessment.id))};
    const testAnswers = customTest ? state.customAnswers.filter((item) => customSelection.has(item.answer_id)).map((item) => ({answer_id: item.answer_id, text: item.text, selected_option: item.selected_option.trim() || null})) : null;
    const submittedTest = customTest ? {run_id: runId, model, editorSnapshot: JSON.stringify(state.customAnswers), savedSnapshot: customSnapshot(testAnswers), materialSnapshot: materialSnapshot(materials), knownIds: submitted.knownIds} : null;
    state.submitting = true; syncControls();
    try {
      const payload = {run_id: runId, model, materials}; if (customTest) payload.test_answers = testAnswers;
      if (!customTest && matchingSolutionEnabled()) payload.solution_pdf = true;
      const result = await api("/api/exam-assess", payload);
      // Acceptance does not guarantee persistence. Clear the warning only after
      // history confirms the submitted materials; unselected edits stay protected.
      if (version === state.viewVersion && state.run?.id === runId && selected.length === state.materials.length) {
        if (customTest) state.pendingTest = submittedTest;
        else state.pendingMaterials = submitted;
      }
      trackJob({id: result.job_id, exam_id: examId, run_id: runId, kind: "assessment", title, model,
        stage: customTest ? "Testing custom answers · up to four at once, with concurrent votes…" : "Assessing answers · up to four at once, with concurrent votes…"});
      if (state.run?.id === runId) {
        if (customTest) state.fullAssessmentHistory = true;
        await loadAssessments();
      }
    } catch (error) { showError(error.message); }
    finally { state.submitting = false; syncControls(); }
  }
  $("assessment-form").addEventListener("submit", (event) => { event.preventDefault(); startAssessment(); });
  $("reuse-grading-setup").addEventListener("click", openGradingSetups);
  $("apply-grading-setup").addEventListener("click", applyGradingSetup);
  $("cancel-grading-setup").addEventListener("click", closeGradingSetups);
  $("grading-setup-dialog").addEventListener("cancel", (event) => { event.preventDefault(); closeGradingSetups(); });
  $("custom-test-form").addEventListener("submit", (event) => { event.preventDefault(); startAssessment(false, true); });
  $("custom-select-all").addEventListener("click", () => {
    state.customAnswers.forEach((item) => { item.selected = true; }); renderCustomAnswers();
  });
  $("refresh-tests").addEventListener("click", () => { errorAt("custom-test-error"); loadAssessments(false, true); });
  $("grade-exam").addEventListener("click", () => startAssessment(true));
  $("use-matching-solution").addEventListener("change", () => {
    state.solutionPages.useMatchingPdf = $("use-matching-solution").checked;
    syncAssessmentControls(); syncSolutionMaterialModes();
  });
  $("human-review").addEventListener("click", () => openHumanReview());
  $("accept-grader-score").addEventListener("click", requestAcceptGraderScore);
  $("confirm-accept-grader-score").addEventListener("click", acceptGraderScore);
  $("cancel-accept-grader-score").addEventListener("click", cancelAcceptGraderScore);
  $("accept-grader-score-dialog").addEventListener("cancel", (event) => { event.preventDefault(); cancelAcceptGraderScore(); });
  $("human-review-panel").querySelector("summary").addEventListener("click", (event) => {
    event.preventDefault();
    if ($("human-review-panel").open) $("human-review-panel").open = false;
    else openHumanReview();
  });
  $("assessment-select-all").addEventListener("click", () => {
    state.materials.forEach((item) => { item.selected = true; }); renderMaterials();
  });
  $("refresh-assessments").addEventListener("click", () => { assessmentError(); loadAssessments(false, true); });
  $("grade-form").addEventListener("submit", async (event) => {
    event.preventDefault(); if (!state.run || state.saving) return;
    errorAt("grade-error");
    const finalized = $("finalize-grading").checked;
    for (const item of state.draft) {
      if (!item.problem.trim()) { errorAt("grade-error", "Give each added part a problem label before saving."); return; }
      if (!Number.isFinite(item.max_points) || item.max_points <= 0 || item.max_points > 10000 || (item.points !== null && (!Number.isFinite(item.points) || item.points < 0 || item.points > item.max_points))) {
        errorAt("grade-error", "Maximum points must be positive and at most 10,000. Earned points must be between zero and the maximum, or blank for ungraded."); return;
      }
    }
    if (finalized && (!state.draft.length || state.draft.some((item) => item.points === null))) {
      errorAt("grade-error", "Grade every listed part before finalizing. Use zero for unanswered parts."); return;
    }
    const runId = state.run.id; const version = state.viewVersion;
    state.saving = true; syncControls();
    // Freeze editing while the revision is saved so no changes can be lost in flight.
    $("grade-form").querySelectorAll("input, textarea, button").forEach((node) => { node.disabled = true; });
    try {
      const run = await api("/api/manual-grade", {run_id: runId, revision: state.run.grading?.revision || 0, finalized, items: state.draft.map((item) => ({...item}))});
      if (version === state.viewVersion && state.run?.id === runId) renderRun(run);
      const examId = state.exam?.id;
      if (examId) { const exam = await api(`/api/exams/${encodeURIComponent(examId)}`); if (examId === state.exam?.id) { state.exam = exam; renderExam(); } }
      await refreshState();
    } catch (error) {
      if (version === state.viewVersion && state.run?.id === runId) { errorAt("grade-error", error.message); $("reload-run").hidden = false; }
    } finally {
      state.saving = false;
      $("grade-form").querySelectorAll("input, textarea, button").forEach((node) => { node.disabled = false; });
      syncControls();
    }
  });
  $("finalize-grading").addEventListener("change", () => {
    state.dirty = true; $("save-status").textContent = "Unsaved changes · save to apply"; renderSummary(); syncControls();
  });
  $("add-part").addEventListener("click", () => {
    if (state.draft.length >= 500) { errorAt("grade-error", "An exam can contain at most 500 grading parts."); return; }
    const used = new Set(state.draft.map((item) => item.id)); let id;
    do { id = `manual-${++state.partSequence}`; } while (used.has(id));
    state.draft.push({id, problem: "", subproblem: "", points: null, max_points: 1, notes: ""});
    dirty(); renderAnswers(); $("answer-list").lastElementChild?.querySelector("input")?.focus();
  });
  $("reload-run").addEventListener("click", () => { if (state.run) selectRun(state.run.id); });
  $("delete-selected-runs").addEventListener("click", () => requestRunDeletion([...state.selectedRuns]));
  $("select-history-runs").addEventListener("click", () => {
    const available = (state.exam?.runs || []).filter((run) => !runDeleteBlocked(run));
    const allSelected = available.every((run) => state.selectedRuns.has(run.id));
    available.forEach((run) => { if (allSelected) state.selectedRuns.delete(run.id); else state.selectedRuns.add(run.id); });
    renderHistory();
  });
  $("confirm-delete-runs").addEventListener("click", deleteRuns);
  $("cancel-delete-runs").addEventListener("click", cancelRunDeletion);
  $("delete-runs-dialog").addEventListener("cancel", (event) => { event.preventDefault(); cancelRunDeletion(); });
  $("refresh-exams").addEventListener("click", async () => {
    errorAt("page-error"); state.loading = true; syncControls();
    try {
      await refreshState();
      if (state.exam) { const id = state.exam.id; const exam = await api(`/api/exams/${encodeURIComponent(id)}`); if (state.exam?.id === id) { state.exam = exam; renderExam(); } }
    } catch (error) { state.loading = false; errorAt("page-error", error.message); syncControls(); }
  });
  async function loadModels(pdf = false) {
    const target = pdf ? "pdf-error" : "run-error";
    state.loadingModels = true; syncControls(); $("models-note").textContent = "Loading available models…"; errorAt(target);
    try {
      const result = await api("/api/models", {});
      $("model-options").replaceChildren();
      (result.models || []).forEach((model) => { const option = element("option"); option.value = typeof model === "string" ? model : model.id; if (option.value) $("model-options").append(option); });
      $("models-note").textContent = `${$("model-options").children.length} models loaded. Choose or type a model ID above.`;
      $(pdf ? "pdf-solver-model" : "solver-model").focus();
    } catch (error) { errorAt(target, error.message); $("models-note").textContent = "Enter a model ID, or use the model from your local configuration."; }
    finally { state.loadingModels = false; syncControls(); }
  }
  $("load-models").addEventListener("click", () => loadModels());
  $("pdf-load-models").addEventListener("click", () => loadModels(true));
  $("demo-button").addEventListener("click", async () => {
    if (startingBlocked() || !(await canLeave())) return;
    const previousRun = state.run; const version = state.viewVersion;
    state.submitting = true; syncControls(); errorAt("page-error");
    try {
      const result = await api("/api/exam-demo", {});
      if (version === state.viewVersion && previousRun) renderRun(previousRun, true);
      trackJob({id: result.job_id, kind: "demo", originVersion: version, stage: "Opening synthetic demo…"});
    }
    catch (error) { errorAt("page-error", error.message); }
    finally { state.submitting = false; syncControls(); }
  });
  $("settings-button").addEventListener("click", () => $("settings-dialog").showModal());
  $("close-settings").addEventListener("click", () => { if (settingsValid()) { $("settings-dialog").close(); syncControls(); } });
  $("save-settings").addEventListener("click", () => { if (settingsValid()) { $("settings-dialog").close(); syncControls(); } });
  $("settings-dialog").addEventListener("cancel", (event) => { if (!settingsValid()) event.preventDefault(); else syncControls(); });
  $("menu-button").addEventListener("click", () => { $("sidebar").classList.add("open"); $("sidebar-scrim").hidden = false; $("menu-button").setAttribute("aria-expanded", "true"); });
  $("sidebar-scrim").addEventListener("click", closeSidebar);
  $("keep-editing").addEventListener("click", () => resolveLeave(false));
  $("discard-changes").addEventListener("click", () => resolveLeave(true));
  $("unsaved-dialog").addEventListener("cancel", (event) => { event.preventDefault(); resolveLeave(false); });
  window.addEventListener("beforeunload", (event) => { if (state.dirty || state.materialsDirty || state.customDirty || state.pdf.dirty || state.solutionPages.dirty || state.solutionPages.saving) { event.preventDefault(); event.returnValue = ""; } });
  async function openLinkedRun() {
    const parameters = new URLSearchParams(window.location.hash.slice(1));
    const examId = parameters.get("exam"), runId = parameters.get("run");
    if (!examId || !state.exams.some((exam) => exam.id === examId)) return;
    await selectExam(examId);
    if (runId && state.exam?.id === examId && state.exam.runs?.some((run) => run.id === runId)) await selectRun(runId);
  }
  window.addEventListener("hashchange", openLinkedRun);
  refreshState().then(openLinkedRun).catch((error) => { state.loading = false; $("exam-list").replaceChildren(element("p", "empty-small", "The local workspace is unavailable. Refresh to reconnect.")); errorAt("page-error", error.message); syncControls(); });
})();
