"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const token = document.querySelector('meta[name="ui-token"]').content;
  const state = {
    mode: "baseline", method: "numeric", images: [], runs: [], selected: null,
    run: null, busy: false, demoOnly: true, loading: true, job: null, timer: null,
    viewVersion: 0, attachmentVersion: 0, criterionSequence: 0,
  };
  const isMac = /Mac|iPhone|iPad/.test(navigator.platform || "");
  $("send-hint").textContent = isMac ? "⌘ ↵" : "Ctrl ↵";
  document.querySelector(".new-question kbd").textContent = isMac ? "⌘ K" : "Ctrl K";

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }
  function errorAt(id, message = "") {
    $(id).textContent = message;
    $(id).hidden = !message;
  }
  async function api(path, body) {
    const options = {headers: {"X-UI-Token": token}, cache: "no-store", credentials: "same-origin"};
    if (body !== undefined) {
      options.method = "POST";
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    let response;
    try { response = await fetch(path, options); }
    catch (_) { throw new Error("Cannot reach the local server. Check that it is running, then try again."); }
    let result;
    try { result = await response.json(); }
    catch (_) { throw new Error("The local server returned an unreadable response. Refresh and try again."); }
    if (!response.ok) throw new Error(result.error || "The request could not be completed.");
    return result;
  }
  function quantity(value, digits = 1) {
    if (typeof value !== "number" || !Number.isFinite(value)) return "—";
    return value.toLocaleString(undefined, {maximumFractionDigits: digits});
  }
  function datetime(value, precise = false) {
    const date = new Date(value);
    return Number.isNaN(date.valueOf()) ? "Saved locally" : date.toLocaleString(undefined, {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", ...(precise ? {second: "2-digit"} : {})});
  }
  function safeImage(value) {
    return typeof value === "string" && /^data:image\/(png|jpeg);base64,[A-Za-z0-9+/=\s]+$/.test(value);
  }
  function isDemo(run) {
    return String(run?.manifest?.kind || "").toLowerCase().includes("demo") || String(run?.manifest?.kind || "").toLowerCase().includes("synthetic");
  }
  function syncControls() {
    // Harness and comparison are placeholders; never re-enable them after a job.
    document.querySelectorAll("[data-mode]").forEach((button) => {
      button.disabled = button.dataset.mode !== "baseline" || state.loading || state.busy;
    });
    $("send-button").disabled = state.loading || state.busy || state.demoOnly || !$("question-input").value.trim();
    $("send-button").title = state.demoOnly ? "Enable live requests in your local server to run your own questions" : state.busy ? "An experiment is running" : "Run baseline";
    $("demo-button").disabled = state.busy || state.loading;
    $("grade-button").disabled = state.busy || (state.demoOnly && state.method === "rubric");
    $("load-models").disabled = state.busy || state.demoOnly;
    $("connection-label").textContent = state.loading ? "Connecting locally…" : state.demoOnly ? "Local · Demo mode" : "Local · Swiss AI";
    document.body.classList.toggle("demo-mode", state.demoOnly && !state.loading);
    $("setup-notice").hidden = !state.demoOnly || state.loading;
    $("grade-button").textContent = state.busy && state.job?.kind === "grade" ? "Evaluating…" : "Evaluate answers ↗";
  }
  function setMode(mode) {
    // Retain mode controls as placeholders, with baseline as the only active path.
    if (mode !== "baseline") mode = "baseline";
    state.mode = mode;
    document.querySelectorAll("[data-mode]").forEach((button) => {
      const selected = button.dataset.mode === mode;
      button.classList.toggle("selected", selected);
      button.setAttribute("aria-pressed", String(selected));
    });
    $("send-button").setAttribute("aria-label", "Run baseline");
    syncControls();
  }
  function setMethod(method) {
    state.method = method;
    document.querySelectorAll("[data-method]").forEach((button) => {
      const selected = button.dataset.method === method;
      button.classList.toggle("selected", selected);
      button.setAttribute("aria-pressed", String(selected));
    });
    $("numeric-fields").hidden = method !== "numeric";
    $("rubric-fields").hidden = method !== "rubric";
    $("numeric-fields").querySelectorAll("input").forEach((input) => { input.disabled = method !== "numeric"; });
    $("rubric-fields").querySelectorAll("input, textarea, button").forEach((input) => { input.disabled = method !== "rubric"; });
    $("grade-method-note").textContent = method === "numeric" ? "Runs locally · no API call" : state.demoOnly ? "Live grading is disabled in demo mode" : "Separate grader · Swiss AI";
    errorAt("grade-error");
    syncControls();
  }
  function closeSidebar() {
    $("sidebar").classList.remove("open");
    $("sidebar-scrim").hidden = true;
    $("menu-button").setAttribute("aria-expanded", "false");
  }
  function showSettings() { $("settings-dialog").showModal(); }
  function settingsValid() {
    const budget = Number($("token-budget").value);
    if (!Number.isInteger(budget) || budget < 512 || budget > 32768) {
      errorAt("settings-error", "Choose a whole-number token budget between 512 and 32,768.");
      return false;
    }
    errorAt("settings-error");
    return true;
  }
  function renderHistory() {
    const history = $("history");
    history.replaceChildren();
    $("history-count").textContent = String(state.runs.length);
    if (!state.runs.length) {
      history.append(element("p", "history-empty", "Your experiments will appear here."));
      return;
    }
    state.runs.forEach((run) => {
      const button = element("button", "history-item");
      button.type = "button";
      button.classList.toggle("active", run.id === state.selected);
      if (run.id === state.selected) button.setAttribute("aria-current", "true");
      button.append(element("span", "history-icon", "◷"));
      const text = element("span", "history-text");
      const title = run.title || "Engineering experiment";
      text.append(element("span", "history-title", title));
      const demo = String(run.kind || "").toLowerCase().includes("demo") || String(run.kind || "").toLowerCase().includes("synthetic");
      const prototype = run.modes?.includes("harness") ? "Placeholder prototype · " : "";
      text.append(element("span", "history-meta", `${demo ? "Demo · " : ""}${prototype}${datetime(run.created_at)}`));
      button.title = title;
      button.append(text);
      button.addEventListener("click", () => { closeSidebar(); selectRun(run.id); });
      history.append(button);
    });
  }
  async function refreshState() {
    const result = await api("/api/state");
    state.runs = Array.isArray(result.runs) ? result.runs : [];
    state.demoOnly = result.demo_only !== false;
    state.loading = false;
    state.busy = Boolean(result.busy) || Boolean(state.job);
    renderHistory();
    syncControls();
    return result;
  }
  function clearReferences() {
    $("expected-value").value = "";
    $("expected-unit").value = "";
    $("absolute-tolerance").value = "0.01";
    $("relative-tolerance").value = "0";
    $("reference-answer").value = "";
    $("criteria").replaceChildren();
    addCriterion();
    setMethod("numeric");
    $("grading-panel").open = false;
  }
  function newQuestion() {
    state.viewVersion += 1;
    state.selected = null;
    state.run = null;
    $("welcome").hidden = false;
    $("experiment").hidden = true;
    $("topbar-label").textContent = "New experiment";
    errorAt("page-error");
    errorAt("composer-error");
    clearReferences();
    closeSidebar();
    renderHistory();
    $("main-scroll").scrollTop = 0;
    $("question-input").focus();
  }
  function showQuestion(question, images = []) {
    $("question-text").textContent = question || "This saved experiment contains multiple questions. Each response is labeled below.";
    $("question-images").replaceChildren();
    images.forEach((value, index) => {
      const data = typeof value === "string" ? value : value?.data;
      if (!safeImage(data)) return;
      const image = element("img");
      image.src = data;
      image.alt = `Question figure ${index + 1}`;
      $("question-images").append(image);
    });
  }
  function metric(label, value) {
    const span = element("span");
    span.append(element("strong", "", value), document.createTextNode(` ${label}`));
    return span;
  }
  // Preserve historical harness outputs, explicitly labeled as placeholder prototypes.
  function responseCard(record, multiQuestion = false) {
    const mode = record.mode === "harness" ? "harness" : "baseline";
    const card = element("article", `response-card ${mode}`);
    const header = element("div", "response-header");
    header.append(element("span", "method-symbol", mode === "harness" ? "✳" : "○"));
    const heading = element("div", "response-heading");
    heading.append(element("h2", "", mode === "harness" ? "Harness · placeholder" : "Baseline"));
    heading.append(element("p", "", mode === "harness" ? `${multiQuestion ? `${record.id} · ` : ""}Previous prototype · retained for reference` : multiQuestion ? record.id : "Direct answer · no tools"));
    header.append(heading);
    const pending = record.status === "pending";
    const ok = record.status === "ok";
    const badge = element("span", `response-badge${!pending && !ok ? " failed" : ""}`);
    if (pending) badge.append(element("span", "spinner"));
    else if (ok) badge.append(element("span", "mini-dot"));
    badge.append(document.createTextNode(pending ? "Waiting" : ok ? "Complete" : "Failed"));
    header.append(badge);
    card.append(header);
    const body = element("div", "response-body");
    const prediction = record.prediction;
    body.append(element("p", `answer${pending ? " empty" : ""}`, pending ? (mode === "harness" ? "Harness is a placeholder. New harness runs are disabled." : "The model will solve this question directly.") : prediction?.answer || record.error || "No answer was returned."));
    if (prediction && typeof prediction.value === "number") {
      const value = element("div", "answer-value");
      value.append(element("span", "", String(prediction.value)), element("span", "unit", prediction.unit), element("span", "value-label", "Final value"));
      body.append(value);
    }
    card.append(body);
    if (!pending) {
      const metrics = element("div", "response-metrics");
      metrics.append(metric("seconds", quantity(record.latency_seconds)), metric("input tokens", quantity(record.usage?.input_tokens, 0)), metric("output tokens", quantity(record.usage?.output_tokens, 0)), metric(isDemo(state.run) ? "scripted calls" : "API calls", quantity(record.api_calls, 0)));
      card.append(metrics);
    }
    if (record.calculations?.length || record.trace?.length) {
      const details = element("details", "trace-details");
      details.append(element("summary", "", mode === "harness" ? "Placeholder prototype trace" : "Execution trace"));
      const content = element("div", "trace-content");
      if (record.calculations?.length) {
        content.append(element("h3", "", "PROTOTYPE CALCULATOR · PLACEHOLDER"));
        record.calculations.forEach((calculation) => {
          const row = element("div", "calculator-row");
          row.append(element("code", "", `${calculation.name || "Calculation"} = ${calculation.expression || "—"}`));
          row.append(element("span", "", calculation.error || `Result: ${calculation.value}`));
          content.append(row);
        });
      }
      (record.trace || []).forEach((entry, index) => {
        content.append(element("h3", "", `MODEL CALL ${index + 1} · ${entry.max_tokens || "—"} TOKEN CEILING`));
        let text = entry.response;
        try { text = JSON.stringify(JSON.parse(text), null, 2); } catch (_) { /* Keep the exact model text. */ }
        content.append(element("pre", "", text || "No response recorded."));
      });
      details.append(content);
      card.append(details);
    }
    return card;
  }
  function renderRecords(records) {
    const modes = new Set(records.map((record) => record.mode));
    $("results").classList.toggle("single", modes.size === 1);
    $("results").replaceChildren();
    const multiQuestion = new Set(records.map((record) => record.id)).size > 1;
    const sorted = [...records].sort((a, b) => String(a.id).localeCompare(String(b.id)) || (a.mode === "baseline" ? -1 : 1));
    sorted.forEach((record) => $("results").append(responseCard(record, multiQuestion)));
  }
  function renderEvaluations(evaluations) {
    const container = $("evaluation-results");
    container.replaceChildren();
    container.hidden = !evaluations.length;
    [...evaluations].reverse().forEach((evaluation) => {
      const report = evaluation.report?.summary || evaluation.report || {};
      const methods = report.modes || {};
      const grades = evaluation.grades || [];
      const numeric = grades.length && grades.every((grade) => grade.method === "numeric");
      const block = element("div", "evaluation-block");
      const heading = element("div", "evaluation-topline");
      heading.append(element("h2", "", numeric ? "Numeric evaluation" : "Evaluation results"), element("span", "", `${numeric ? "Checked locally" : "Provisional grades"} · ${datetime(evaluation.report?.created_at, true)}`));
      block.append(heading);
      const grid = element("div", "score-grid");
      ["baseline", "harness"].forEach((mode) => {
        if (!methods[mode]) return;
        const values = methods[mode];
        const item = element("div", "score-item");
        item.append(element("span", "", mode === "baseline" ? "Baseline score" : "Harness score · placeholder"), element("strong", "", `${quantity(values.mean_question_percent)}%`), element("small", "", `${quantity(values.points)} / ${quantity(values.max_points)} points`));
        grid.append(item);
      });
      if (report.paired) {
        const lift = report.paired.mean_percentage_point_lift;
        const item = element("div", "score-item");
        item.append(element("span", "", "Prototype comparison · placeholder"), element("strong", "", `${lift > 0 ? "+" : ""}${quantity(lift)} pp`), element("small", "", `${report.paired.wins} win · ${report.paired.ties} tie · ${report.paired.losses} loss`));
        grid.append(item);
      }
      block.append(grid);
      const count = report.paired?.count || Object.values(methods)[0]?.count || 0;
      const note = isDemo(state.run) ? "Synthetic demonstration. These scores illustrate the workflow and do not measure real model performance." : `${count} question${count === 1 ? "" : "s"} evaluated. ${count < 10 ? "Use more held-out questions to assess accuracy reliably." : "Scores give every question equal weight."}`;
      block.append(element("p", "score-footnote", note));
      if (grades.some((grade) => grade.scores?.length || grade.review_required)) {
        const details = element("details", "grade-details");
        details.append(element("summary", "", "Grading details"));
        grades.forEach((grade) => {
          const row = element("div", "grade-detail-row");
          row.append(element("strong", "", `${grade.mode === "harness" ? "Harness · placeholder" : "Baseline"} · ${grade.id} · ${quantity(grade.points)} / ${quantity(grade.max_points)}`));
          (grade.scores || []).forEach((score) => row.append(element("p", "", `${score.criterion_id}: ${quantity(score.points)} points — ${score.reason}`)));
          if (grade.review_required) row.append(element("p", "review-note", `Human review needed: ${grade.review_reason || "Check this assessment."}`));
          details.append(row);
        });
        block.append(details);
      }
      container.append(block);
    });
  }
  function renderRun(run, resetReference = true) {
    state.run = run;
    state.selected = run.id;
    $("welcome").hidden = true;
    $("experiment").hidden = false;
    $("job-status").hidden = true;
    const hasPrototype = (run.records || []).some((record) => record.mode === "harness");
    $("experiment-title").textContent = hasPrototype ? "Saved experiment · harness placeholder" : isDemo(run) ? "A small baseline test." : "Your baseline experiment";
    $("experiment-eyebrow").textContent = `${datetime(run.manifest?.created_at)} · ${run.manifest?.solver_model || "Local experiment"}`;
    $("experiment-kind").hidden = !isDemo(run);
    $("topbar-label").textContent = isDemo(run) ? "Synthetic demo" : "Saved experiment";
    showQuestion(run.question, run.images || []);
    renderRecords(run.records || []);
    renderEvaluations(run.evaluations || []);
    $("grading-panel").hidden = !run.can_grade;
    if (resetReference) clearReferences();
    renderHistory();
    syncControls();
  }
  async function selectRun(id) {
    const version = ++state.viewVersion;
    state.selected = id;
    errorAt("page-error");
    renderHistory();
    $("topbar-label").textContent = "Loading experiment…";
    try {
      const run = await api(`/api/runs/${encodeURIComponent(id)}`);
      if (version !== state.viewVersion) return;
      renderRun(run);
      $("main-scroll").scrollTop = 0;
    } catch (error) {
      if (version !== state.viewVersion) return;
      errorAt("page-error", error.message);
      $("topbar-label").textContent = "Could not load experiment";
    }
  }
  function showPending(question, images, modes, demo = false) {
    state.viewVersion += 1;
    state.selected = null;
    state.run = null;
    $("welcome").hidden = true;
    $("experiment").hidden = false;
    $("experiment-title").textContent = demo ? "Exploring the demo" : "Putting the model to the test";
    $("experiment-eyebrow").textContent = "NEW EXPERIMENT";
    $("experiment-kind").hidden = !demo;
    $("topbar-label").textContent = demo ? "Synthetic demo" : "Running experiment";
    showQuestion(question, images);
    renderRecords(modes.map((mode) => ({id: "pending", mode, status: "pending"})));
    $("evaluation-results").hidden = true;
    $("grading-panel").hidden = true;
    $("job-status").hidden = false;
    $("job-stage").textContent = demo ? "Preparing the synthetic demo…" : "Starting experiment…";
    renderHistory();
    $("main-scroll").scrollTop = 0;
  }
  function beginJob(id, kind, version = state.viewVersion) {
    clearTimeout(state.timer);
    state.job = {id, kind, version};
    state.busy = true;
    syncControls();
    state.timer = setTimeout(pollJob, 500);
  }
  async function pollJob() {
    const job = state.job;
    if (!job) return;
    let result;
    try { result = await api(`/api/jobs/${encodeURIComponent(job.id)}`); }
    catch (error) {
      if (state.job !== job) return;
      errorAt("page-error", `${error.message} Waiting to reconnect…`);
      state.timer = setTimeout(pollJob, 2000);
      return;
    }
    if (state.job !== job) return;
    const isCurrent = job.version === state.viewVersion;
    if (isCurrent) {
      errorAt("page-error");
      $("job-status").hidden = false;
      $("job-stage").textContent = result.stage || (job.kind === "grade" ? "Evaluating answers…" : "Solving the question…");
    }
    if (result.status === "running") {
      state.timer = setTimeout(pollJob, 1000);
      return;
    }
    state.job = null;
    state.busy = false;
    if (isCurrent) $("job-status").hidden = true;
    if (result.status === "failed") {
      const message = result.error || "The experiment could not be completed. Check your local configuration and try again.";
      errorAt(job.kind === "grade" && isCurrent ? "grade-error" : "page-error", message);
      if (isCurrent && job.kind !== "grade") {
        $("experiment-title").textContent = "Experiment interrupted";
        $("topbar-label").textContent = "Experiment failed";
        $("results").replaceChildren();
      }
    }
    try {
      await refreshState();
      if (result.run_id && result.status === "done" && isCurrent) {
        const run = await api(`/api/runs/${encodeURIComponent(result.run_id)}`);
        if (job.version === state.viewVersion) {
          renderRun(run, job.kind !== "grade");
          if (job.kind === "grade") {
            $("grading-panel").open = false;
            $("evaluation-results").scrollIntoView({behavior: "smooth", block: "nearest"});
          }
        }
      }
    } catch (error) { errorAt("page-error", error.message); }
    syncControls();
  }
  async function startRun(event) {
    event.preventDefault();
    if (state.busy || state.demoOnly || state.loading) return;
    const question = $("question-input").value.trim();
    if (!question) return;
    if (!settingsValid()) { showSettings(); return; }
    if (state.images.length && !$("solver-vision").checked) {
      errorAt("composer-error", "Enable image support in Run settings after selecting a model that accepts figures.");
      return;
    }
    errorAt("composer-error");
    errorAt("page-error");
    state.busy = true;
    syncControls();
    const originalText = $("question-input").value;
    const images = state.images.map((item) => ({data: item.data}));
    const imageVersion = state.attachmentVersion;
    const mode = "baseline";
    try {
      const result = await api("/api/run", {
        question, mode, model: $("solver-model").value.trim(), budget: Number($("token-budget").value),
        vision: $("solver-vision").checked, images,
      });
      showPending(question, images, [mode]);
      if ($("question-input").value === originalText) { $("question-input").value = ""; resizeComposer(); }
      if (state.attachmentVersion === imageVersion) { state.images = []; renderAttachments(); }
      beginJob(result.job_id, "run");
    } catch (error) { state.busy = false; errorAt("composer-error", error.message); syncControls(); }
  }
  async function startDemo() {
    if (state.busy || state.loading) return;
    errorAt("page-error");
    state.busy = true;
    syncControls();
    try {
      const result = await api("/api/demo", {});
      showPending("A synthetic engineering example with prepared model responses. No question data or API key is needed.", [], ["baseline"], true);
      beginJob(result.job_id, "demo");
    } catch (error) { state.busy = false; errorAt("page-error", error.message); syncControls(); }
  }
  function renderAttachments() {
    $("attachments").replaceChildren();
    $("attachments").hidden = !state.images.length;
    state.images.forEach((item, index) => {
      const container = element("div", "attachment");
      const image = element("img");
      image.src = item.data;
      image.alt = item.name;
      const button = element("button", "", "×");
      button.type = "button";
      button.setAttribute("aria-label", `Remove ${item.name}`);
      button.addEventListener("click", () => { state.images.splice(index, 1); state.attachmentVersion += 1; renderAttachments(); });
      container.append(image, button);
      $("attachments").append(container);
    });
  }
  function readFile(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error("Could not read that figure. Please try another file."));
      reader.readAsDataURL(file);
    });
  }
  async function addImages() {
    const files = Array.from($("image-input").files || []);
    $("image-input").value = "";
    errorAt("composer-error");
    if (state.images.length + files.length > 4) { errorAt("composer-error", "Attach up to four figures per question."); return; }
    if (files.some((file) => !["image/png", "image/jpeg"].includes(file.type) || file.size > 4 * 1024 * 1024)) {
      errorAt("composer-error", "Use PNG or JPEG figures no larger than 4 MB each (up to four figures).");
      return;
    }
    try {
      const items = await Promise.all(files.map(async (file) => ({name: file.name, data: await readFile(file)})));
      if (state.images.length + items.length > 4) throw new Error("Attach up to four figures per question.");
      state.images.push(...items);
      state.attachmentVersion += 1;
      renderAttachments();
    } catch (error) { errorAt("composer-error", error.message); }
  }
  function addCriterion() {
    const id = ++state.criterionSequence;
    const row = element("div", "criterion-row");
    row.dataset.criterionId = `criterion_${id}`;
    const descriptionLabel = element("label", "", "Criterion");
    const description = element("input", "criterion-description");
    description.type = "text";
    description.required = true;
    description.placeholder = "e.g. Correct governing equation";
    description.maxLength = 10000;
    description.disabled = state.method !== "rubric";
    descriptionLabel.append(description);
    const pointsLabel = element("label", "", "Max points");
    const points = element("input", "criterion-points");
    points.type = "number";
    points.step = "any";
    points.min = "0.001";
    points.max = "1000";
    points.value = "1";
    points.required = true;
    points.disabled = state.method !== "rubric";
    pointsLabel.append(points);
    const remove = element("button", "icon-button", "×");
    remove.type = "button";
    remove.setAttribute("aria-label", "Remove criterion");
    remove.disabled = state.method !== "rubric";
    remove.addEventListener("click", () => {
      if ($("criteria").children.length === 1) { description.value = ""; points.value = "1"; return; }
      row.remove();
    });
    row.append(descriptionLabel, pointsLabel, remove);
    $("criteria").append(row);
  }
  async function gradeRun(event) {
    event.preventDefault();
    if (state.busy || !state.run?.can_grade || (state.demoOnly && state.method === "rubric")) return;
    const payload = {run_id: state.run.id, method: state.method};
    if (state.method === "numeric") {
      payload.numeric = {value: Number($("expected-value").value), unit: $("expected-unit").value.trim(), atol: Number($("absolute-tolerance").value), rtol: Number($("relative-tolerance").value)};
    } else {
      payload.reference_answer = $("reference-answer").value;
      payload.rubric = Array.from($("criteria").children).map((row) => ({id: row.dataset.criterionId, description: row.querySelector(".criterion-description").value.trim(), max_points: Number(row.querySelector(".criterion-points").value)}));
      payload.grader_model = $("grader-model").value.trim();
      payload.vision = $("grader-vision").checked;
    }
    errorAt("grade-error");
    state.busy = true;
    syncControls();
    const version = state.viewVersion;
    try {
      const result = await api("/api/grade", payload);
      if (version === state.viewVersion) { $("job-status").hidden = false; $("job-stage").textContent = "Evaluating answers separately…"; }
      beginJob(result.job_id, "grade", version);
    } catch (error) { state.busy = false; errorAt("grade-error", error.message); syncControls(); }
  }
  async function loadModels() {
    errorAt("settings-error");
    $("load-models").disabled = true;
    $("load-models").textContent = "Loading…";
    try {
      const result = await api("/api/models", {});
      $("model-options").replaceChildren();
      (result.models || []).forEach((name) => { const option = element("option"); option.value = name; $("model-options").append(option); });
      $("models-note").textContent = result.models?.length ? `${result.models.length} models available. Type in the model field to choose one.` : "The service returned no models. Enter a model ID from your project configuration.";
    } catch (error) { errorAt("settings-error", error.message); }
    $("load-models").textContent = "Load models";
    syncControls();
  }
  function resizeComposer() {
    const input = $("question-input");
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 180)}px`;
    syncControls();
  }

  $("question-form").addEventListener("submit", startRun);
  $("question-input").addEventListener("input", resizeComposer);
  $("question-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); $("question-form").requestSubmit(); }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key.toLowerCase() === "k" && (event.metaKey || event.ctrlKey) && !$("settings-dialog").open) { event.preventDefault(); newQuestion(); }
    if (event.key === "Escape") closeSidebar();
  });
  document.querySelectorAll("[data-mode]").forEach((button) => button.addEventListener("click", () => setMode(button.dataset.mode)));
  document.querySelectorAll("[data-method]").forEach((button) => button.addEventListener("click", () => setMethod(button.dataset.method)));
  document.querySelectorAll("[data-sample]").forEach((button) => button.addEventListener("click", () => { $("question-input").value = button.dataset.sample; resizeComposer(); $("question-input").focus(); }));
  $("demo-button").addEventListener("click", startDemo);
  $("new-question").addEventListener("click", newQuestion);
  $("settings-button").addEventListener("click", showSettings);
  $("setup-details").addEventListener("click", showSettings);
  $("close-settings").addEventListener("click", () => $("settings-dialog").close());
  $("save-settings").addEventListener("click", () => { if (settingsValid()) $("settings-dialog").close(); });
  $("settings-dialog").addEventListener("click", (event) => { if (event.target === $("settings-dialog")) { const bounds = $("settings-dialog").getBoundingClientRect(); if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) $("settings-dialog").close(); } });
  $("load-models").addEventListener("click", loadModels);
  $("attach-button").addEventListener("click", () => $("image-input").click());
  $("image-input").addEventListener("change", addImages);
  $("grade-form").addEventListener("submit", gradeRun);
  $("add-criterion").addEventListener("click", addCriterion);
  $("menu-button").setAttribute("aria-controls", "sidebar");
  $("menu-button").setAttribute("aria-expanded", "false");
  $("menu-button").addEventListener("click", () => { $("sidebar").classList.add("open"); $("sidebar-scrim").hidden = false; $("menu-button").setAttribute("aria-expanded", "true"); });
  $("sidebar-scrim").addEventListener("click", closeSidebar);
  clearReferences();
  syncControls();
  refreshState().then((result) => {
    if (result.active_job) {
      $("job-stage").textContent = "An experiment is already running in this workspace.";
      beginJob(result.active_job, "recovered");
    }
  }).catch((error) => { state.loading = false; errorAt("page-error", error.message); syncControls(); });
})();
