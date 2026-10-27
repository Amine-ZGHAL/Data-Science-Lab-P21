"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const token = document.querySelector('meta[name="ui-token"]').content;
  const state = {
    exams: [], exam: null, run: null, draft: [], dirty: false, saving: false,
    busy: false, demoOnly: true, loading: true, viewVersion: 0,
    job: null, timer: null, partSequence: 0, loadingModels: false, leaveResolve: null,
    assessments: [], materials: [], materialsDirty: false, assessmentLoading: false,
    assessmentVersion: 0, pendingMaterials: null,
  };
  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }
  function errorAt(id, message = "") { $(id).textContent = message; $(id).hidden = !message; }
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
    if (!response.ok) throw new Error(result.error || "The request could not be completed.");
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
  function reasoningLabel(run) { return `Reasoning: ${run?.reasoning_effort || "provider default"}`; }
  function runStatus(run) {
    return {ok: "Baseline", failed: "Failed", truncated: "Truncated", invalid_output: "Review response", running: "Running"}[run?.status] || "Baseline";
  }
  async function canLeave() {
    if (state.saving) return false;
    if (!state.dirty && !state.materialsDirty) return true;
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
  function syncControls() {
    $("run-button").disabled = state.loading || state.busy || state.saving || state.demoOnly || !state.exam || state.exam.available === false;
    $("run-button").textContent = state.busy ? "Request in progress…" : "Run baseline ↗";
    $("load-models").disabled = state.demoOnly || state.busy || state.loadingModels;
    $("demo-button").disabled = state.busy || state.loading || state.saving;
    $("refresh-exams").disabled = state.loading;
    $("save-grades").disabled = !state.run || state.saving || !state.dirty;
    $("add-part").disabled = !state.run || state.saving;
    $("finalize-grading").disabled = !state.run || state.saving || !state.draft.length;
    $("connection-label").textContent = state.loading ? "Connecting locally…" : state.demoOnly ? "Local · Demo mode" : "Local · Swiss AI";
    $("demo-notice").hidden = !state.demoOnly || state.loading;
    syncAssessmentControls();
  }
  function renderExams() {
    const list = $("exam-list"); list.replaceChildren();
    $("exam-count").textContent = String(state.exams.length);
    if (!state.exams.length) { list.append(element("p", "empty-small", "No extracted exams yet. Run the PDF extractor separately, then refresh this list.")); return; }
    state.exams.forEach((exam) => {
      const button = element("button", `exam-item${state.exam?.id === exam.id ? " active" : ""}`);
      button.type = "button"; button.setAttribute("aria-current", state.exam?.id === exam.id ? "page" : "false");
      button.append(element("span", "exam-icon", "▤"));
      const text = element("span", "exam-item-text");
      text.append(element("strong", "exam-item-title", exam.title || exam.filename));
      const count = exam.run_count || 0;
      text.append(element("span", "exam-item-meta", `${count} ${count === 1 ? "run" : "runs"}${exam.available === false ? " · saved results only" : " · Markdown"}`));
      button.append(text); button.addEventListener("click", () => selectExam(exam.id)); list.append(button);
    });
  }
  function renderExam() {
    const exam = state.exam;
    $("welcome").hidden = !!exam; $("exam-workspace").hidden = !exam;
    if (!exam) return;
    $("topbar-label").textContent = exam.title || exam.filename;
    $("exam-title").textContent = exam.title || exam.filename;
    const metadata = [exam.filename];
    if (exam.page_count) metadata.push(`${exam.page_count} ${exam.page_count === 1 ? "page" : "pages"}`);
    metadata.push("Manual evaluation");
    $("exam-meta").textContent = metadata.filter(Boolean).join(" · ");
    $("exam-markdown").textContent = exam.markdown || "The current extraction is unavailable. Previous runs retain their original exam text.";
    const warnings = Array.isArray(exam.warnings) ? exam.warnings.slice() : [];
    if (exam.available === false) warnings.push("This extraction is no longer available. You can still review saved runs.");
    if (exam.figures_omitted) warnings.push("This extraction contains figures. Image content is not included in this text-only baseline.");
    $("exam-warnings").textContent = warnings.join(" "); $("exam-warnings").hidden = !warnings.length;
    renderHistory(); renderExams(); syncControls();
  }
  function renderHistory() {
    const history = $("run-history"); history.replaceChildren();
    const runs = state.exam?.runs || [];
    $("run-count").textContent = String(runs.length);
    if (!runs.length) { history.append(element("div", "empty-history", "No runs yet. Choose a model above to create this exam’s first baseline.")); return; }
    runs.forEach((run) => {
      const row = element("button", `run-history-item${state.run?.id === run.id ? " active" : ""}`);
      row.type = "button"; row.setAttribute("aria-pressed", String(state.run?.id === run.id));
      const model = element("span", "history-model"); model.append(element("strong", "", run.model || "Baseline model"), element("small", "", `${datetime(run.created_at)} · ${reasoningLabel(run)}`));
      const score = element("span", "history-grade");
      const summary = summaryOf(run); const finalized = isFinal(run);
      score.append(element("strong", finalized ? "final-mark" : "", markLabel(summary, finalized)), element("small", "", run.status !== "ok" ? `${runStatus(run)} · review output` : finalized ? "Finalized" : "Manual grading"));
      row.append(model, score, element("span", "history-arrow", "↗"));
      row.addEventListener("click", () => selectRun(run.id)); history.append(row);
    });
  }
  function renderSummary() {
    const container = $("score-summary"); container.replaceChildren();
    if (!state.run) return;
    const graded = state.draft.filter((item) => item.points !== null && item.points !== "" && Number.isFinite(Number(item.points))).length;
    const saved = state.run.grading || {};
    const finalized = saved.finalized && !state.dirty;
    const score = element("div", "score-primary");
    score.append(element("span", "eyebrow", finalized ? "FINAL EXAM SCORE" : "GRADING PROGRESS"));
    score.append(element("strong", "", finalized && typeof saved.summary?.percent === "number" ? `${quantity(saved.summary.percent)}%` : `${graded} / ${state.draft.length}`));
    score.append(element("small", "", finalized ? `${quantity(saved.summary?.points)} of ${quantity(saved.summary?.max_points)} points` : "parts graded · score not finalized"));
    const explanation = element("div", "score-explanation");
    explanation.append(element("strong", "", state.dirty ? "Unsaved changes" : finalized ? "Manually reviewed" : "Your review completes the evaluation"));
    explanation.append(element("p", "", finalized ? "This score reflects the parts and maximum marks you confirmed for this exam." : "Review the answers, include any omitted subparts, then finalize to calculate the exam percentage."));
    container.append(score, explanation);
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
  function assessmentAllowed() {
    return !!state.run && ["ok", "truncated"].includes(state.run.status) && !!state.run.answers?.length;
  }
  function syncAssessmentControls() {
    const disabled = state.demoOnly || state.busy || state.saving || state.assessmentLoading || !assessmentAllowed();
    $("assessment-form").querySelectorAll("input, textarea, button").forEach((node) => { node.disabled = disabled; });
    $("assess-answers").disabled = disabled || !state.materials.some((item) => item.selected);
    $("refresh-assessments").disabled = !state.run || state.assessmentLoading;
    $("assessment-history").querySelectorAll("button[data-action]").forEach((node) => {
      node.disabled = state.saving || state.busy || (node.dataset.action === "retry" && disabled);
    });
    $("assessment-availability").textContent = state.demoOnly ? "Live model assessments are disabled in synthetic demo mode. Manual grading remains available."
      : !assessmentAllowed() ? "Choose a completed or truncated baseline run with structured answers to assess it."
      : state.assessmentLoading ? "Loading saved assessment materials…"
      : state.busy ? "Another model request is in progress."
      : "Only the answers listed below are assessed. Check for omitted questions separately before finalizing your exam score.";
    $("assessment-material-status").textContent = state.materialsDirty ? "Unsaved materials · saved when you start an assessment" : "Materials are saved when you start an assessment.";
  }
  function assessmentMode(item) {
    return item.rubric.length ? "Rubric · proposed marks" : item.reference_solution.trim() ? "Solution · qualitative review" : "No reference · provisional assessment";
  }
  function materialChanged() {
    state.materialsDirty = true; state.pendingMaterials = null; errorAt("assessment-error"); syncAssessmentControls();
  }
  function resetAssessments() {
    state.assessmentVersion++; state.assessments = []; state.materials = []; state.materialsDirty = false; state.assessmentLoading = false; state.pendingMaterials = null;
    errorAt("assessment-error"); $("assessment-panel").open = false;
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
      const summary = element("summary", "", assessmentMode(item)); details.append(summary);
      const body = element("div", "assessment-material-body");
      body.append(materialText("Question and relevant context (optional)", item.question, "Leave blank to use the original exam text and this answer’s problem label.", (value) => { item.question = value; }));
      body.append(element("p", "field-hint", "Include any shared instructions or data this answer needs. Diagrams must be available as text, or the assessment may require review."));
      body.append(materialText("Reference solution (optional)", item.reference_solution, "An existing solution for this problem or subpart", (value) => { item.reference_solution = value; summary.textContent = assessmentMode(item); }));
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
  function canUseMarks(result) {
    return result.mode === "rubric" && result.status !== "failed" && Number.isFinite(result.points) && Number.isFinite(result.max_points)
      && result.max_points > 0 && result.max_points <= 10000 && result.points >= 0 && result.points <= result.max_points
      && state.draft.some((item) => item.id === result.question_id);
  }
  function renderAssessmentHistory() {
    const container = $("assessment-history"); container.replaceChildren();
    const answers = new Map((state.run?.answers || []).map((answer) => [answer.id, answer]));
    if (!state.assessments.length) container.append(element("p", "empty-history", "No model assessments for this run yet. Your manual grades remain independent."));
    state.assessments.forEach((assessment, index) => {
      const entry = element("details", "assessment-record"); entry.open = index === 0;
      const summary = element("summary");
      const title = element("span", "assessment-record-title");
      title.append(element("strong", "", assessment.model || "Configured grader"), element("small", "", `${datetime(assessment.created_at)}${assessment.parent_id ? " · retry of failed answers" : ""}`));
      const status = {running: "Running", complete: "Complete", partial: "Partially complete", failed: "Failed"}[assessment.status] || "Saved";
      summary.append(title, element("span", `tag${assessment.status === "failed" || assessment.status === "partial" ? " failed" : ""}`, status)); entry.append(summary);
      const body = element("div", "assessment-record-body");
      if (assessment.summary) body.append(element("p", "field-hint", `${assessment.summary.completed || 0} of ${assessment.summary.total || 0} answers assessed · ${assessment.summary.failed || 0} failed. These assessments do not finalize the exam score.`));
      (assessment.results || []).forEach((result) => {
        const answer = answers.get(result.question_id);
        const card = element("section", "assessment-result");
        const heading = element("div", "assessment-result-heading");
        heading.append(element("h4", "", answer ? partLabel(answer) : result.question_id), element("span", "assessment-mode", resultMode(result.mode))); card.append(heading);
        const failed = result.status === "failed";
        const verdict = result.verdict ? String(result.verdict).replaceAll("_", " ") : failed ? "Assessment failed" : "Review required";
        card.append(element("strong", failed ? "assessment-verdict failed" : "assessment-verdict", verdict));
        if (result.reason) card.append(element("p", "assessment-reason", result.reason));
        if (result.review_required || result.review_reason) card.append(element("p", "assessment-review-note", result.review_reason || "Review this assessment before accepting any proposed marks."));
        if (result.mode === "rubric" && Number.isFinite(result.points) && Number.isFinite(result.max_points) && !failed) {
          card.append(element("p", "assessment-score", `Proposed marks: ${quantity(result.points)} / ${quantity(result.max_points)}`));
        }
        if (result.scores?.length) {
          const criteria = new Map((assessment.materials || []).find((item) => item.answer_id === result.question_id)?.rubric?.map((criterion) => [criterion.id, criterion]) || []);
          const scores = element("ul", "assessment-score-list");
          result.scores.forEach((score) => {
            const criterion = criteria.get(score.criterion_id);
            const line = element("li");
            line.append(element("strong", "", `${criterion?.description || score.criterion_id}: ${quantity(score.points)}${criterion ? ` / ${quantity(criterion.max_points)}` : ""}`));
            if (score.reason) line.append(element("p", "", score.reason)); scores.append(line);
          }); card.append(scores);
        }
        if (typeof result.reference_solution === "string" && result.reference_solution) {
          const reference = element("details", "assessment-reference");
          const generated = ["reference_free", "reference-free"].includes(result.mode);
          const referenceLabel = generated ? `Generated reference${result.reference_reused ? " · reused from the previous assessment" : ""} · provisional, may contain errors` : "Reference used for this assessment";
          reference.append(element("summary", "", referenceLabel), element("pre", "markdown-source", result.reference_solution)); card.append(reference);
        }
        if (canUseMarks(result)) {
          const use = element("button", "secondary-button", "Use proposed marks"); use.type = "button"; use.dataset.action = "copy";
          use.title = "Replace this part’s marks in your manual draft. Notes are preserved; nothing is saved or finalized.";
          use.addEventListener("click", () => {
            if (state.saving || state.busy) return;
            const item = state.draft.find((draft) => draft.id === result.question_id);
            if (!item) return;
            item.points = result.points; item.max_points = result.max_points; dirty(); renderAnswers();
            $("save-status").textContent = "Proposed marks copied to your manual draft · review and save to apply";
          }); card.append(use);
        }
        body.append(card);
      });
      if (assessment.status === "running" || (assessment.results || []).some((result) => result.status === "failed")) {
        const retry = element("button", "secondary-button assessment-retry", assessment.status === "running" ? "Retry unfinished answers" : "Retry failed answers"); retry.type = "button"; retry.dataset.action = "retry";
        retry.addEventListener("click", () => retryAssessment(assessment.id)); body.append(retry);
        body.append(element("p", "field-hint", "Available when no request is running. Creates a new assessment with the same model and materials; completed results are reused and only failed or unfinished answers are requested again."));
      }
      entry.append(body); container.append(entry);
    });
    syncAssessmentControls();
  }
  async function loadAssessments(prefill = false) {
    if (!state.run) return;
    const runId = state.run.id; const version = ++state.assessmentVersion;
    state.assessmentLoading = true; syncAssessmentControls();
    try {
      const data = await api(`/api/exam-assessments/${encodeURIComponent(runId)}`);
      if (state.run?.id !== runId || version !== state.assessmentVersion) return;
      state.assessments = data.assessments || [];
      const pending = state.pendingMaterials;
      if (pending && pending.run_id === runId && pending.editorSnapshot === JSON.stringify(state.materials)
        && state.assessments.some((assessment) => !pending.knownIds.has(assessment.id) && assessment.run_id === runId
          && assessment.budget === pending.budget && (!pending.model || assessment.model === pending.model)
          && materialSnapshot(assessment.materials || []) === pending.savedSnapshot)) {
        state.materialsDirty = false; state.pendingMaterials = null;
      }
      const warnings = Array.isArray(data.warnings) ? data.warnings : [];
      $("assessment-warnings").textContent = warnings.join(" "); $("assessment-warnings").hidden = !warnings.length;
      if (prefill && !state.materialsDirty) useMaterials(data.materials || []);
      renderAssessmentHistory();
    } catch (error) {
      if (state.run?.id === runId && version === state.assessmentVersion) errorAt("assessment-error", error.message);
    } finally {
      if (state.run?.id === runId && version === state.assessmentVersion) { state.assessmentLoading = false; syncAssessmentControls(); }
    }
  }
  async function retryAssessment(id) {
    if (state.busy || state.demoOnly || state.saving || !assessmentAllowed()) return;
    const runId = state.run.id; const examId = state.exam?.id;
    state.busy = true; syncControls(); errorAt("assessment-error");
    try {
      const result = await api("/api/exam-assess-retry", {assessment_id: id});
      state.job = {id: result.job_id, exam_id: examId, run_id: runId, kind: "assessment"};
      $("job-status").hidden = false; $("job-stage").textContent = "Retrying failed assessments…";
      if (state.run?.id === runId) await loadAssessments();
      pollJob();
    } catch (error) { state.busy = false; errorAt("assessment-error", error.message); syncControls(); }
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
  function renderRun(run, resetMaterials = false) {
    const newAssessmentView = resetMaterials || state.run?.id !== run.id;
    if (newAssessmentView) resetAssessments();
    state.run = run; state.dirty = false;
    state.draft = (run.grading?.items || []).map((item) => ({id: item.id, problem: item.problem || "", subproblem: item.subproblem || "", points: item.points ?? null, max_points: item.max_points, notes: item.notes || ""}));
    $("run-detail").hidden = false;
    $("run-title").textContent = run.model || "Baseline model";
    const usage = run.usage || {};
    const tokens = usage.output_tokens ?? usage.completion_tokens;
    const diagnostics = run.response_diagnostics || {};
    $("run-meta").textContent = [
      datetime(run.created_at), `${quantity(run.latency_seconds)} s`,
      tokens !== undefined ? `${quantity(tokens, 0)} output tokens` : null,
      reasoningLabel(run), run.finish_reason ? `Finish: ${run.finish_reason}` : null,
      typeof diagnostics.reasoning_tokens === "number" ? `${quantity(diagnostics.reasoning_tokens, 0)} reasoning tokens` : diagnostics.reasoning_present ? "Reasoning reported" : null,
      diagnostics.final_answer_present === false ? "No final answer returned" : null,
    ].filter(Boolean).join(" · ");
    $("run-status").textContent = runStatus(run);
    $("run-status").classList.toggle("failed", run.status !== "ok");
    errorAt("run-failure", run.status !== "ok" ? (run.error || "The baseline did not complete. Review any saved output before manually grading this run.") : "");
    const snapshotChanged = !!run.exam_sha256 && !!state.exam?.sha256 && run.exam_sha256 !== state.exam.sha256;
    $("snapshot-notice").hidden = !snapshotChanged;
    $("snapshot-panel").hidden = !snapshotChanged;
    $("snapshot-markdown").textContent = run.exam_markdown || "";
    $("raw-response").textContent = run.raw_response || "No model response was saved.";
    $("finalize-grading").checked = !!run.grading?.finalized;
    $("save-status").textContent = run.grading?.revision ? `Saved grading · revision ${run.grading.revision}` : "Manual grades stay local. No model request.";
    $("reload-run").hidden = true; errorAt("grade-error");
    const history = run.grade_history || []; $("grade-history-panel").hidden = !history.length;
    $("grade-history").replaceChildren();
    history.slice().reverse().forEach((entry) => {
      const grading = entry.grading || entry;
      const row = element("div", "grade-history-row");
      row.append(element("strong", "", `Revision ${grading.revision ?? "—"}${grading.finalized ? " · finalized" : " · draft"}`), element("span", "", datetime(grading.updated_at || entry.saved_at || entry.created_at || entry.timestamp)));
      if (grading.summary) row.append(element("small", "", markLabel(grading.summary, grading.finalized)));
      $("grade-history").append(row);
    });
    renderAnswers(); renderSummary(); renderHistory();
    if (newAssessmentView) { useMaterials(); renderAssessmentHistory(); loadAssessments(true); }
    syncControls();
  }
  async function refreshState() {
    const data = await api("/api/state");
    state.exams = data.exams || []; state.busy = !!data.busy; state.demoOnly = !!data.demo_only;
    const warnings = Array.isArray(data.warnings) ? data.warnings : [];
    $("catalog-warning").textContent = warnings.join(" "); $("catalog-warning").hidden = !warnings.length;
    state.loading = false; renderExams(); syncControls();
    if (data.active_job && !state.job) {
      const job = typeof data.active_job === "string" ? {id: data.active_job} : data.active_job;
      state.job = {...job, id: job.id || job.job_id};
      if (state.job.id) pollJob();
    }
    return data;
  }
  async function selectExam(id) {
    if (state.exam?.id === id) { closeSidebar(); return; }
    if (!(await canLeave())) return;
    const version = ++state.viewVersion; errorAt("page-error");
    try {
      const exam = await api(`/api/exams/${encodeURIComponent(id)}`);
      if (version !== state.viewVersion) return;
      state.exam = exam; state.run = null; state.draft = []; state.dirty = false; resetAssessments();
      $("run-detail").hidden = true; $("exam-preview").open = false;
      renderExam(); closeSidebar(); $("main-scroll").scrollTop = 0;
      if (exam.runs?.length) await selectRun(exam.runs[0].id, false);
    } catch (error) { if (version === state.viewVersion) errorAt("page-error", error.message); }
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
  async function pollJob() {
    if (!state.job?.id) return;
    try {
      const job = await api(`/api/jobs/${encodeURIComponent(state.job.id)}`);
      $("job-status").hidden = false; $("job-stage").textContent = job.stage || "Running whole-exam baseline…";
      if (["complete", "completed", "done", "failed"].includes(job.status)) {
        const requestedExam = state.job.exam_id;
        const assessmentJob = state.job.kind === "assessment" || job.kind === "assessment" || !!job.assessment_id;
        state.job = null; state.busy = false; $("job-status").hidden = true;
        await refreshState();
        if (job.error) errorAt("page-error", job.error);
        if (state.exam) {
          const examId = state.exam.id;
          const updated = await api(`/api/exams/${encodeURIComponent(examId)}`);
          if (state.exam?.id === examId) { state.exam = updated; renderExam(); }
          if (job.run_id && !assessmentJob && !state.dirty && !state.materialsDirty && (!requestedExam || requestedExam === state.exam?.id) && state.exam?.runs?.some((run) => run.id === job.run_id)) await selectRun(job.run_id, false);
          else if (state.run?.id === job.run_id) await loadAssessments();
        } else if (state.demoOnly && state.exams.length) await selectExam(state.exams[0].id);
        syncControls(); return;
      }
      state.timer = window.setTimeout(pollJob, 900);
    } catch (error) {
      state.job = null; state.busy = false; $("job-status").hidden = true;
      errorAt("page-error", `${error.message} Refresh the exam list to recover saved runs.`); syncControls();
    }
  }
  $("run-form").addEventListener("submit", async (event) => {
    event.preventDefault(); if (!state.exam || state.busy || state.demoOnly) return;
    if (!settingsValid()) { $("settings-dialog").showModal(); return; }
    if (!(await canLeave())) return;
    const previousRun = state.run; const version = state.viewVersion;
    state.busy = true; syncControls(); errorAt("run-error"); errorAt("page-error");
    try {
      const examId = state.exam.id;
      const result = await api("/api/exam-run", {exam_id: examId, model: $("solver-model").value.trim(), reasoning_effort: $("reasoning-effort").value || null});
      if (version === state.viewVersion && previousRun) renderRun(previousRun, true);
      state.job = {id: result.job_id, exam_id: examId};
      $("job-status").hidden = false; $("job-stage").textContent = "Sending the whole exam to the baseline…"; pollJob();
    } catch (error) { state.busy = false; errorAt("run-error", error.message); syncControls(); }
  });
  $("assessment-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!assessmentAllowed() || state.busy || state.demoOnly || state.saving || state.assessmentLoading) return;
    errorAt("assessment-error");
    const selected = state.materials.filter((item) => item.selected);
    if (!selected.length) { errorAt("assessment-error", "Select at least one answer to assess."); return; }
    for (const item of selected) {
      if (item.rubric.some((criterion) => !criterion.description.trim() || !Number.isFinite(criterion.max_points) || criterion.max_points <= 0 || criterion.max_points > 1000)) {
        errorAt("assessment-error", "Each rubric criterion needs a description and maximum points greater than zero and at most 1,000."); return;
      }
    }
    const runId = state.run.id; const examId = state.exam?.id; const version = state.viewVersion;
    const materials = selected.map((item) => ({answer_id: item.answer_id, question: item.question.trim(), reference_solution: item.reference_solution.trim(), rubric: item.rubric.map((criterion) => ({...criterion, description: criterion.description.trim()}))}));
    const model = $("grader-model").value.trim();
    const submitted = {run_id: runId, model, budget: null, editorSnapshot: JSON.stringify(state.materials), savedSnapshot: materialSnapshot(materials), knownIds: new Set(state.assessments.map((assessment) => assessment.id))};
    state.busy = true; syncControls();
    try {
      const result = await api("/api/exam-assess", {run_id: runId, model, materials});
      // Acceptance does not guarantee persistence. Clear the warning only after
      // history confirms the submitted materials; unselected edits stay protected.
      if (version === state.viewVersion && state.run?.id === runId && selected.length === state.materials.length) state.pendingMaterials = submitted;
      state.job = {id: result.job_id, exam_id: examId, run_id: runId, kind: "assessment"};
      $("job-status").hidden = false; $("job-stage").textContent = "Assessing selected answers…";
      if (state.run?.id === runId) await loadAssessments();
      pollJob(); syncControls();
    } catch (error) { state.busy = false; errorAt("assessment-error", error.message); syncControls(); }
  });
  $("assessment-select-all").addEventListener("click", () => {
    state.materials.forEach((item) => { item.selected = true; }); renderMaterials();
  });
  $("refresh-assessments").addEventListener("click", () => { errorAt("assessment-error"); loadAssessments(); });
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
  $("refresh-exams").addEventListener("click", async () => {
    errorAt("page-error"); state.loading = true; syncControls();
    try {
      await refreshState();
      if (state.exam) { const id = state.exam.id; const exam = await api(`/api/exams/${encodeURIComponent(id)}`); if (state.exam?.id === id) { state.exam = exam; renderExam(); } }
    } catch (error) { state.loading = false; errorAt("page-error", error.message); syncControls(); }
  });
  $("load-models").addEventListener("click", async () => {
    state.loadingModels = true; syncControls(); $("models-note").textContent = "Loading available models…"; errorAt("run-error");
    try {
      const result = await api("/api/models", {});
      $("model-options").replaceChildren();
      (result.models || []).forEach((model) => { const option = element("option"); option.value = typeof model === "string" ? model : model.id; if (option.value) $("model-options").append(option); });
      $("models-note").textContent = `${$("model-options").children.length} models loaded. Choose or type a model ID above.`;
      $("solver-model").focus();
    } catch (error) { errorAt("run-error", error.message); $("models-note").textContent = "Enter a model ID, or use the model from your local configuration."; }
    finally { state.loadingModels = false; syncControls(); }
  });
  $("demo-button").addEventListener("click", async () => {
    if (state.busy || !(await canLeave())) return;
    const previousRun = state.run; const version = state.viewVersion;
    state.busy = true; syncControls(); errorAt("page-error");
    try {
      const result = await api("/api/exam-demo", {});
      if (version === state.viewVersion && previousRun) renderRun(previousRun, true);
      state.job = {id: result.job_id}; pollJob();
    }
    catch (error) { state.busy = false; errorAt("page-error", error.message); syncControls(); }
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
  window.addEventListener("beforeunload", (event) => { if (state.dirty || state.materialsDirty) { event.preventDefault(); event.returnValue = ""; } });
  refreshState().catch((error) => { state.loading = false; $("exam-list").replaceChildren(element("p", "empty-small", "The local workspace is unavailable. Refresh to reconnect.")); errorAt("page-error", error.message); syncControls(); });
})();
