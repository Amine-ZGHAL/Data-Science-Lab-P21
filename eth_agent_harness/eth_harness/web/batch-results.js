"use strict";

(() => {
  const TERMINAL = new Set(["complete", "partial", "failed", "interrupted"]);
  const labels = {queued: "Queued", starting_solver: "Starting solver", solving: "Solving", queued_grading: "Waiting for grading", starting_grader: "Starting grader", grading: "Grading", running: "Running", complete: "Complete", partial: "Incomplete", failed: "Failed", interrupted: "Interrupted"};
  const finite = (value) => typeof value === "number" && Number.isFinite(value);
  const number = (value, digits = 1) => finite(value) ? value.toLocaleString(undefined, {maximumFractionDigits: digits}) : "—";
  const label = (value) => labels[value] || "Waiting";
  const shortModel = (model) => String(model || "Unknown model").split("/").at(-1);
  const groupedScore = (score) => Number.isInteger(score?.grouped_parent_count) && score.grouped_parent_count > 0;
  const estimatedScore = (score) => score?.scoring_basis === "grader_estimated";
  const missingAnswersZero = (score) => score?.scoring_basis === "missing_answers_zero";
  const gradingUnits = (score, fallback = "parts") => groupedScore(score) ? "grading units" : fallback;
  function scoringNotes(score) {
    const notes = [];
    if (groupedScore(score)) notes.push(`${score.grouped_parent_count} parent ${score.grouped_parent_count === 1 ? "question is" : "questions are"} graded as whole groups${Number.isInteger(score.original_question_count) ? ` across ${score.original_question_count} original answer parts` : ""}. Grading-unit counts do not mean every answer part was individually scored.`);
    if (estimatedScore(score)) notes.push(`Provisional score · estimated point allocation. ${Number.isInteger(score.estimated_group_count) ? `${score.estimated_group_count} grading ${score.estimated_group_count === 1 ? "group uses" : "groups use"}` : "This score uses"} grader-estimated point allocations. Known printed totals and weights are preserved; estimates are not official marks.`);
    if (Number.isInteger(score?.estimated_total_count) && score.estimated_total_count > 0) notes.push(`${score.estimated_total_count} parent ${score.estimated_total_count === 1 ? "maximum is" : "maxima are"} also estimated; this percentage does not use entirely official weights.`);
    return notes;
  }
  function runURL(item) {
    return item.run_id && item.exam_id ? `/#${new URLSearchParams({exam: item.exam_id, run: item.run_id})}` : null;
  }
  function completeScore(item) {
    const score = item.score;
    return score?.status === "complete" && finite(score.percent) && finite(score.points) && finite(score.max_points) && score.max_points > 0;
  }
  function retrySummary(item) {
    const counts = (phase) => Object.entries(item?.[`${phase}_attempt_counts`] || {})
      .filter(([, attempts]) => Number.isInteger(attempts) && attempts > 1)
      .map(([question_id, attempts]) => ({question_id, attempts, retries: attempts - 1}));
    const solver = counts("solver"), grading = counts("grading");
    return {solver, grading, solverTotal: solver.reduce((sum, item) => sum + item.retries, 0), gradingTotal: grading.reduce((sum, item) => sum + item.retries, 0)};
  }
  function retryPolicyText(batch, compact = false) {
    let solver = batch.solver_retry_policy === "until_solved_except_504"
      ? "Failed solver answers retry without an attempt cap, except confirmed HTTP 504 failures."
      : "Failed solver questions get up to two retries, plus any explicitly authorized extra attempts.";
    if (Number.isInteger(batch.solver_retry_limit)) {
      const count = batch.solver_retry_limit;
      const cap = `Each solver question has a limit of ${count} ${count === 1 ? "retry" : "retries"} after its initial attempt.`;
      solver = batch.solver_retry_policy === "until_solved_except_504"
        ? `${cap} A confirmed HTTP 504 stops retries for that question.`
        : `${solver} ${cap}`;
    }
    const grading = batch.grading_retry_policy === "until_graded"
      ? "Failed, unfinished or unassessable grades retry without an attempt cap until a grade is obtained."
      : "Failed grading answers get up to two retries after the initial attempt.";
    return `${solver} ${grading}${compact ? "" : " Valid incorrect answers are kept. Successful answers, candidates and substantive grades are preserved. Retries share the request limit and preserve prior attempts. Missing answers or unknown point allocations can still leave the exam score incomplete."}`;
  }
  function unknownWeights(item) {
    const grade = item?.grading, score = item?.score;
    return score?.status === "incomplete" && !estimatedScore(score) && score.total > 0
      && grade?.completed_count === score.total && !grade.failed_count
      && !score.failed_count && !score.missing_count && !score.unassessable_count && !score.conflict_count;
  }
  function itemLabel(item) {
    if (item?.point_resolution_pending && !TERMINAL.has(item.status)) {
      return item.status === "queued_grading" ? "Point estimate queued" : "Estimating missing points";
    }
    if (item?.status === "partial" && unknownWeights(item)) return "Point weights missing";
    if (item?.retry_phase && !TERMINAL.has(item.status)) {
      const phase = item.retry_phase === "preparation" ? "preparation" : item.retry_phase === "solver" ? "solver" : "grading";
      return ["queued", "queued_grading"].includes(item.status) ? `Waiting to retry ${phase}` : `Retrying ${phase}`;
    }
    return label(item?.status);
  }
  function endpointOverrides(item) {
    const overrides = item?.solver?.question_model_overrides;
    if (!overrides || typeof overrides !== "object" || Array.isArray(overrides)) return [];
    return Object.values(overrides).filter((entry) => entry &&
      typeof entry.solver_model === "string" && (typeof entry.formatter_model === "string" || entry.formatter_model === null));
  }
  function mixedEndpointText(item) {
    const entries = endpointOverrides(item).filter((entry) =>
      entry.solver_model !== item.model || (entry.formatter_model && entry.formatter_model !== item.model));
    if (!entries.length) return "";
    const models = [...new Set(entries.map((entry) => shortModel(entry.solver_model)))].join(", ");
    const sameFormatter = entries.every((entry) => entry.solver_model === entry.formatter_model);
    return `Mixed endpoints: ${entries.length} ${entries.length === 1 ? "question uses" : "questions use"} ${models}${sameFormatter ? " for solving and answer formatting" : " for solving"}.`;
  }
  function endpointRetryText(item) {
    const mixed = mixedEndpointText(item);
    const returned = endpointOverrides(item).filter((entry) =>
      entry.solver_model === item.model && (!entry.formatter_model || entry.formatter_model === item.model)).length;
    const text = returned ? `Returned to ${shortModel(item.model)} for ${returned} ${returned === 1 ? "question" : "questions"}${item.solver?.answer_formatting_policy === "full-response-v1" ? "" : ", including answer formatting"}. Earlier endpoint attempts remain in retry history.` : "";
    return [mixed, text].filter(Boolean).join(" ");
  }
  function gradingReferences(item) {
    const policy = item?.grading_reference_policy || "available_materials";
    if (policy !== "solution_pdf") return {policy, status: "available", short: "Available grading materials", text: "Reference policy: available grading materials."};
    const grading = item?.grading;
    if (!grading) {
      const pending = !TERMINAL.has(item?.status);
      return {policy, status: pending ? "pending" : "unavailable", short: pending ? "Solution references pending" : "Solution references unavailable",
        text: pending ? "Solution PDF references are pending preparation; no solution-referenced grade is available yet." : "Solution PDF references were not prepared; no solution-referenced grade is available."};
    }
    const count = grading.reference_count, total = grading.total;
    if (!finite(count)) return {policy, status: "unknown", short: "Reference coverage unknown", text: "Solution PDF reference coverage is not recorded."};
    if (count <= 0) return {policy, status: "missing", short: "Solution references missing", text: "No official solution PDF references were supplied; this is not a solution-referenced score."};
    const units = gradingUnits(item.score, "grading answers");
    if (finite(total) && total > 0 && count === total) return {policy, status: "ready", short: "Official solution PDF references", text: `Official solution PDF references supplied for all ${number(total, 0)} ${units}.`};
    return {policy, status: "partial", short: "Partial solution references", text: `Official solution PDF references supplied for ${number(count, 0)}${finite(total) ? ` of ${number(total, 0)}` : ""} ${units}; full coverage is not confirmed.`};
  }
  function sumKnown(values) {
    const known = values.filter(finite);
    return {value: known.length ? known.reduce((total, value) => total + value, 0) : null, partial: known.length !== values.length};
  }
  function modelSummary(batch, model) {
    const items = (batch.items || []).filter((item) => item.model === model);
    const complete = items.filter(completeScore);
    const metrics = items.flatMap((item) => [item.solver, item.grading]).filter(Boolean);
    const samePolicy = new Set(complete.map((item) => item.score.policy)).size === 1;
    const points = complete.reduce((total, item) => total + item.score.points, 0);
    const maximum = complete.reduce((total, item) => total + item.score.max_points, 0);
    return {
      total: (batch.exams || []).length, completed: complete.length,
      missingAnswerScores: complete.filter((item) => missingAnswersZero(item.score)).length,
      estimatedRuns: complete.filter((item) => estimatedScore(item.score) || item.score.scoring_basis === "saved_verdicts_estimated").length,
      groupedRuns: items.filter((item) => groupedScore(item.score)).length,
      mixedRuns: items.filter((item) => mixedEndpointText(item)).length,
      mean: complete.length ? complete.reduce((total, item) => total + item.score.percent, 0) / complete.length : null,
      weighted: complete.length && samePolicy && complete[0].score.policy === "provided_points" ? points / maximum * 100 : null,
      points, maximum,
      solverFailed: items.reduce((total, item) => total + (item.solver?.failed_count || 0), 0),
      blocked: items.reduce((total, item) => total + (item.solver?.blocked_count || 0), 0),
      graderFailed: items.reduce((total, item) => total + (item.grading?.failed_count || 0), 0),
      failedRuns: items.filter((item) => ["failed", "interrupted"].includes(item.status)).length,
      solverRetries: items.reduce((total, item) => total + retrySummary(item).solverTotal, 0),
      gradingRetries: items.reduce((total, item) => total + retrySummary(item).gradingTotal, 0),
      input: sumKnown(metrics.map((metric) => metric.usage?.input_tokens)),
      output: sumKnown(metrics.map((metric) => metric.usage?.output_tokens)),
      solverSeconds: sumKnown(items.filter((item) => item.solver).map((item) => item.solver.latency_seconds)),
      gradingSeconds: sumKnown(items.filter((item) => item.grading).map((item) => item.grading.latency_seconds)),
      calls: sumKnown(metrics.map((metric) => metric.api_calls)),
    };
  }
  function originalGradeText(item) {
    const score = item?.score;
    if (!estimatedScore(score) || !groupedScore(score) || score.estimated_total_count > 0) return "";
    let original = item.original_grade_score;
    if (original === undefined && item.run_id && item.assessment_id) {
      // Older running servers omit the aggregate. Use only a summary from
      // this exact saved run and assessment, never a previous regrade.
      try {
        original = JSON.parse(window.sessionStorage.getItem(`original-score:${item.run_id}:${item.assessment_id}`));
      } catch { return ""; }
    }
    if (!finite(original?.points) || !finite(original.total) || original.total <= 0 ||
        original.points < 0 || original.points > original.total + 1e-8 ||
        !finite(score.max_points) || Math.abs(original.total - score.max_points) > 1e-8 ||
        !Number.isInteger(original.count) || original.count <= 0 || original.count !== score.original_question_count) return "";
    return `Original grades · ${number(original.points, 3)} / ${number(original.total, 3)} (${number(100 * original.points / original.total)}%) · provisional, estimated weights`;
  }
  function scoreText(item) {
    const score = item?.score;
    if (completeScore(item || {}) && missingAnswersZero(score)) {
      const missing = score.total - score.graded_count;
      const coverage = `${number(score.graded_count, 0)} / ${number(score.total, 0)} ${gradingUnits(score)} graded`;
      const zeros = `${number(missing, 0)} unanswered ${missing === 1 ? "part" : "parts"} counted as zero`;
      return {main: `${number(score.percent, 2)}%`, detail: `${number(score.points, 2)} / ${number(score.max_points, 2)} · provisional · ${coverage} · ${zeros}`, complete: true};
    }
    if (completeScore(item || {}) && ["saved_verdicts", "saved_verdicts_estimated"].includes(score.scoring_basis)) {
      const basis = score.scoring_basis === "saved_verdicts_estimated" ? "estimated from saved verdicts" : "from saved verdicts";
      return {main: `${number(score.percent, 2)}%`, detail: `${number(score.points, 2)} / ${number(score.max_points, 2)} · provisional · ${basis}`, complete: true};
    }
    const estimate = estimatedScore(score) ? " · estimated point allocation" : "";
    if (completeScore(item || {})) return {main: `${number(score.percent)}%`, detail: `${number(score.points)} / ${number(score.max_points)} · provisional${estimate}`, complete: true};
    const missingWeights = unknownWeights(item);
    if ((item?.point_resolution_pending && !TERMINAL.has(item.status)) || missingWeights) {
      const subtotal = score?.points_are_subtotal && finite(score.points) ? ` · ${number(score.points)} points subtotal` : "";
      return {main: itemLabel(item), detail: (missingWeights
        ? "All answers graded · point weights needed for a percentage"
        : "Provisional percentage pending") + subtotal, complete: false};
    }
    if (score?.points_are_subtotal && finite(score.points)) return {main: "Incomplete", detail: `${number(score.points)} / ${number(score.max_points)} subtotal${estimate}`, complete: false};
    if (score?.status === "unavailable") return {main: "Score unavailable", detail: "Point allocations conflict", complete: false};
    return {main: itemLabel(item), detail: score ? `${score.graded_count || 0} / ${score.total || 0} ${gradingUnits(score)} scored${estimate}` : "No exam score yet", complete: false};
  }
  function duration(seconds) {
    if (!finite(seconds)) return "—";
    if (seconds >= 3600) return `${number(seconds / 3600)} h`;
    if (seconds >= 60) return `${number(seconds / 60)} min`;
    return `${number(seconds)} s`;
  }
  function knownText(metric, format = number) {
    return `${format(metric.value)}${metric.partial && metric.value !== null ? " (partial)" : ""}`;
  }
  function comparisonWarnings(batch) {
    const warnings = [];
    (batch.exams || []).forEach((exam) => {
      const runs = (batch.items || []).filter((item) => item.exam_id === exam.exam_id);
      runs.forEach((item) => {
        const mixed = mixedEndpointText(item);
        if (mixed) warnings.push(`${exam.label || exam.exam_id}: ${mixed} Its score includes more than one endpoint.`);
      });
      const versions = new Set(runs.map((item) => item.exam_sha256).filter(Boolean));
      if (versions.size > 1) warnings.push(`${exam.label || exam.exam_id}: the source changed between model runs, so these results use different exam versions.`);
      const scores = runs.filter((item) => item.score).map((item) => item.score);
      const referencePolicies = new Set(runs.filter((item) => item.score).map((item) => item.grading_reference_policy || "available_materials"));
      if (referencePolicies.size > 1) warnings.push(`${exam.label || exam.exam_id}: current grades use different reference policies, so their scores are not directly comparable.`);
      const first = scores[0];
      const differs = scores.some((score) => score.policy !== first.policy || score.scoring_basis !== first.scoring_basis || score.total !== first.total ||
        (finite(score.max_points) && finite(first.max_points) && Math.abs(score.max_points - first.max_points) > Math.max(1, score.max_points, first.max_points) * 1e-9));
      if (differs) warnings.push(`${exam.label || exam.exam_id}: models have different point allocations or question inventories, so their scores are not directly comparable.`);
    });
    return warnings;
  }
  const helpers = {runURL, completeScore, modelSummary, scoreText, duration, sumKnown, comparisonWarnings, retrySummary, retryPolicyText, itemLabel, gradingReferences, mixedEndpointText, endpointRetryText, scoringNotes};
  if (typeof module !== "undefined" && module.exports) { module.exports = helpers; return; }

  const $ = (id) => document.getElementById(id);
  const token = document.querySelector('meta[name="ui-token"]').content;
  let selected = new URLSearchParams(window.location.hash.slice(1)).get("batch") || "";
  let timer, loading = false, version = 0, currentBatch = null;
  function node(tag, text, className) {
    const result = document.createElement(tag);
    if (text !== undefined) result.textContent = String(text);
    if (className) result.className = className;
    return result;
  }
  function appendText(parent, tag, text, className) { const child = node(tag, text, className); parent.append(child); return child; }
  function runLink(item, text = "Open run ↗") {
    const href = runURL(item);
    if (!href) return null;
    const link = node("a", text); link.href = href; return link;
  }
  async function api(path, body) {
    let response;
    const options = {headers: {"X-UI-Token": token}, credentials: "same-origin", cache: "no-store"};
    if (body !== undefined) { options.method = "POST"; options.headers["Content-Type"] = "application/json"; options.body = JSON.stringify(body); }
    try { response = await fetch(path, options); }
    catch (_) { throw new Error("Cannot reach the local server. Refresh when it is running again."); }
    let data;
    try { data = await response.json(); } catch (_) { throw new Error("The local server returned an unreadable response."); }
    if (!response.ok) throw new Error(data.error || "The batch results could not be loaded.");
    return data;
  }
  function renderQuestionControls(batch, status) {
    const panel = $("batch-question-controls"); panel.replaceChildren(); panel.hidden = true;
    if (!status?.can_control_questions || !window.QuestionControls) return;
    const jobs = window.QuestionControls.batchJobs(batch, status).filter((job) => job.question_controls?.length);
    if (!jobs.length) return;
    panel.hidden = false;
    appendText(panel, "h3", "Active questions");
    jobs.forEach((job) => {
      const card = node("div", undefined, "batch-run");
      const item = batch.items.find((entry) => entry.job_id === job.id);
      const exam = batch.exams.find((entry) => entry.exam_id === item?.exam_id);
      appendText(card, "h4", `${exam?.label || "Exam"} · ${shortModel(item?.model || job.model)}`);
      const controls = window.QuestionControls.render(job, api, async () => {
        try {
          const fresh = await api("/api/status");
          if (currentBatch?.id === batch.id) renderQuestionControls(currentBatch, fresh);
        } catch (_) { /* Normal refresh reports connection errors; no mutation is repeated. */ }
      });
      if (controls) card.append(controls);
      panel.append(card);
    });
  }
  function renderMatrix(batch) {
    const table = $("batch-matrix"); table.replaceChildren();
    appendText(table, "caption", "Provisional exam scores by model");
    const head = node("thead"), header = node("tr");
    appendText(header, "th", "Exam").scope = "col";
    (batch.models || []).forEach((model) => { const th = appendText(header, "th", shortModel(model)); th.scope = "col"; th.title = model; });
    head.append(header); table.append(head);
    const body = node("tbody");
    (batch.exams || []).forEach((exam) => {
      const row = node("tr"); appendText(row, "th", exam.label || exam.exam_id).scope = "row";
      (batch.models || []).forEach((model) => {
        const item = (batch.items || []).find((entry) => entry.exam_id === exam.exam_id && entry.model === model);
        const cell = node("td"), display = scoreText(item);
        const original = originalGradeText(item);
        if (original) appendText(cell, "strong", original);
        appendText(cell, "strong", original ? `Numeric regrade · ${display.main}` : display.main, display.complete ? "" : "batch-pending");
        appendText(cell, "small", display.detail);
        if (item?.score?.policy === "equal_weight") appendText(cell, "small", "Equal weight per question");
        if (item?.score && item.score.status !== "complete") appendText(cell, "small", `${item.score.graded_count || 0} / ${item.score.total || 0} ${gradingUnits(item.score)} scored`);
        if (groupedScore(item?.score)) appendText(cell, "small", `${item.score.grouped_parent_count} whole-parent grading ${item.score.grouped_parent_count === 1 ? "group" : "groups"}`);
        if (item?.grading_reference_policy === "solution_pdf") appendText(cell, "small", gradingReferences(item).short);
        if (item) {
          const endpoints = endpointRetryText(item); if (endpoints) appendText(cell, "small", endpoints);
          const retries = retrySummary(item);
          if (retries.solverTotal || retries.gradingTotal) appendText(cell, "small", `Retries: ${retries.solverTotal} solver · ${retries.gradingTotal} grading`);
          if (item.retry_phase && !TERMINAL.has(item.status) && display.main !== itemLabel(item)) appendText(cell, "small", itemLabel(item));
        }
        if (item) {
          const link = runLink(item); if (link) cell.append(link);
          if (!original && item.original_grade_score === undefined && estimatedScore(item.score) &&
              groupedScore(item.score) && !item.score.estimated_total_count && runURL(item)) {
            const fallback = appendText(cell, "a", "Check original grades");
            fallback.href = `${runURL(item)}&returnBatch=${encodeURIComponent(batch.id)}`;
          }
        }
        row.append(cell);
      });
      body.append(row);
    });
    table.append(body);
    const foot = node("tfoot"), row = node("tr"); appendText(row, "th", "Mean of available exam scores").scope = "row";
    (batch.models || []).forEach((model) => {
      const summary = modelSummary(batch, model), cell = node("td");
      appendText(cell, "strong", finite(summary.mean) ? `${number(summary.mean)}%` : "—");
      appendText(cell, "small", `${summary.completed} / ${summary.total} exams with scores`);
      if (summary.missingAnswerScores) appendText(cell, "small", zeroPolicySummary(summary));
      if (summary.estimatedRuns) appendText(cell, "small", `Includes ${summary.estimatedRuns} ${summary.estimatedRuns === 1 ? "score" : "scores"} with estimated point allocations`);
      row.append(cell);
    });
    foot.append(row); table.append(foot);
  }
  function zeroPolicySummary(summary) {
    return `Unanswered parts count as zero in ${summary.missingAnswerScores} ${summary.missingAnswerScores === 1 ? "exam" : "exams"}`;
  }
  function renderModels(batch) {
    const table = $("batch-models"); table.replaceChildren(); appendText(table, "caption", "Model coverage, failures and usage");
    const head = node("thead"), header = node("tr");
    ["Model", "Score coverage", "Failed parts", "Question retries", "Input / output tokens", "Solver elapsed / grading request time", "API calls"].forEach((text) => { appendText(header, "th", text).scope = "col"; });
    head.append(header); table.append(head);
    const body = node("tbody");
    (batch.models || []).forEach((model) => {
      const summary = modelSummary(batch, model), row = node("tr"), name = appendText(row, "th", shortModel(model)); name.scope = "row"; name.title = model;
      if (summary.mixedRuns) appendText(name, "small", `Includes ${summary.mixedRuns} ${summary.mixedRuns === 1 ? "exam" : "exams"} with mixed endpoints`);
      const coverage = appendText(row, "td", `${summary.completed} / ${summary.total} exams with scores`);
      if (summary.missingAnswerScores) appendText(coverage, "small", zeroPolicySummary(summary));
      if (finite(summary.weighted)) appendText(coverage, "small", `${number(summary.weighted)}% pooled points (${number(summary.points)} / ${number(summary.maximum)})`);
      if (summary.failedRuns) appendText(coverage, "small", `${summary.failedRuns} failed or interrupted runs`);
      if (summary.estimatedRuns) appendText(coverage, "small", `${summary.estimatedRuns} complete scores use estimated point allocations`);
      const failed = appendText(row, "td", `${summary.solverFailed} solver · ${summary.graderFailed} grading`);
      if (summary.groupedRuns) appendText(failed, "small", "Grouped assessments count grading units, including whole parent questions");
      if (summary.blocked) appendText(failed, "small", `${summary.blocked} blocked by earlier failures`);
      appendText(row, "td", `${summary.solverRetries} solver · ${summary.gradingRetries} grading`);
      appendText(row, "td", `${knownText(summary.input, (value) => number(value, 0))} / ${knownText(summary.output, (value) => number(value, 0))}`);
      appendText(row, "td", `${knownText(summary.solverSeconds, duration)} / ${knownText(summary.gradingSeconds, duration)}`);
      appendText(row, "td", knownText(summary.calls, (value) => number(value, 0))); body.append(row);
    });
    table.append(body);
  }
  function renderRuns(batch) {
    $("batch-runs").replaceChildren();
    (batch.items || []).forEach((item) => {
      const exam = (batch.exams || []).find((entry) => entry.exam_id === item.exam_id);
      const card = node("article", undefined, "batch-run"), heading = node("div", undefined, "batch-run-heading");
      appendText(heading, "h4", `${exam?.label || item.exam_id} · ${shortModel(item.model)}`);
      const link = runLink(item); if (link) heading.append(link); card.append(heading);
      const status = node("p", undefined, "field-hint"); appendText(status, "span", itemLabel(item), "tag");
      const solver = item.solver, grading = item.grading;
      appendText(status, "span", solver ? `Solver: ${solver.completed_count || 0} / ${solver.question_count || 0} parts completed · ${solver.failed_count || 0} failed${solver.blocked_count ? ` · ${solver.blocked_count} blocked` : ""}` : "Solver waiting");
      card.append(status);
      if (solver?.plan_verify === "ple-plan-verify-v1") {
        appendText(card, "p", window.QuestionControls.planVerifyCounts(solver.plan_verify_counts), "field-hint");
      }
      if (solver?.answer_selection?.policy === "three-solver-judge-v1") {
        const counts = solver.answer_selection_counts;
        appendText(card, "p", counts
          ? `Answer selection: ${counts.selected_groups || 0} / ${counts.groups || 0} groups selected · ${counts.successful_candidates || 0} successful candidates · ${counts.solver_api_calls || 0} candidate model calls · ${counts.judge_api_calls || 0} selection judge calls. The selected answer is kept unchanged.`
          : "Three solver candidates + same-model selection judge. Selection counts are unavailable.", "field-hint");
      }
      const endpoints = endpointRetryText(item); if (endpoints) appendText(card, "p", endpoints, "field-hint");
      appendText(card, "p", gradingReferences(item).text, "field-hint");
      if (completeScore(item) && missingAnswersZero(item.score)) {
        const display = scoreText(item);
        appendText(card, "p", `${display.main} · ${display.detail}`, "field-hint");
      }
      const original = originalGradeText(item);
      if (original) {
        appendText(card, "strong", original);
        appendText(card, "p", `All ${item.score.original_question_count} original verdicts count as full credit or zero. Only a complete numeric regrade counts toward the batch average.`, "field-hint");
      }
      scoringNotes(item.score).forEach((text) => appendText(card, "p", text, "field-hint"));
      if (item.retry_phase && item.retry_question_id && !TERMINAL.has(item.status)) appendText(card, "p", `Retry target: ${item.retry_question_id}`, "field-hint");
      const retries = retrySummary(item);
      if (retries.solverTotal || retries.gradingTotal) {
        appendText(card, "p", `Question retries: ${retries.solverTotal} solver · ${retries.gradingTotal} grading. ${retryPolicyText(batch, true)}`, "field-hint");
        const history = node("details", undefined, "batch-attempts"); appendText(history, "summary", "Attempt history");
        ["solver", "grading"].forEach((phase) => {
          retries[phase].forEach((retry) => appendText(history, "p", `${phase === "solver" ? "Solver" : "Grading"} ${retry.question_id}: ${retry.retries} ${retry.retries === 1 ? "retry" : "retries"} (${retry.attempts} attempts)`, "field-hint"));
        });
        const seen = new Set();
        (item.attempts?.solver || []).forEach((attempt) => {
          if (!attempt.run_id || seen.has(attempt.run_id)) return;
          seen.add(attempt.run_id);
          const text = attempt.question_id ? `Solver retry · ${attempt.question_id} ↗` : "Initial solver run ↗";
          const link = runLink({...item, run_id: attempt.run_id}, text); if (link) history.append(link);
        });
        (item.attempts?.grading || []).forEach((attempt) => {
          if (attempt.assessment_id) appendText(history, "p", `${attempt.question_id ? `Grading retry · ${attempt.question_id}` : "Initial grading"} · ${attempt.status || "saved"} · ${attempt.assessment_id}`, "field-hint");
        });
        card.append(history);
      }
      if (grading) appendText(card, "p", `Grading: ${grading.completed_count || 0} / ${grading.total || 0} ${gradingUnits(item.score)} completed · ${grading.failed_count || 0} failed · ${grading.model || batch.grader_model}`, "field-hint");
      if (grading && finite(grading.reference_count)) {
        appendText(card, "p", `${grading.reference_count} ${gradingUnits(item.score, "answers")} with supplied reference solutions · ${grading.rubric_count || 0} with grading criteria (may be generated from printed points).`, "field-hint");
        if (grading.reference_count === 0) appendText(card, "p", "No official reference solutions were used; automatic judgement is provisional.", "field-hint");
      }
      const modes = grading?.modes;
      if (modes && (Array.isArray(modes) ? modes.includes("reference_free") : modes.reference_free > 0)) appendText(card, "p", "Some answers were graded using a generated reference because no matching official solution or rubric was available.", "field-hint");
      if (item.human_score?.finalized) appendText(card, "p", `Finalized score: ${number(item.human_score.percent)}% · ${number(item.human_score.points)} / ${number(item.human_score.max_points)}. The comparison above retains the automatic grade.`, "field-hint");
      if (item.grading_history?.length) {
        const history = node("details", undefined, "batch-attempts");
        appendText(history, "summary", `Earlier grading · ${item.grading_history.length} archived ${item.grading_history.length === 1 ? "assessment" : "assessments"}`);
        appendText(history, "p", "These earlier grades and their usage are kept separately. They are excluded from the current comparison and means.", "field-hint");
        item.grading_history.forEach((previous, index) => {
          const prior = {grading_reference_policy: previous.reference_policy, grading: previous.grading, score: previous.score, status: previous.grading?.status || "failed"};
          const display = scoreText(prior);
          appendText(history, "p", `${index + 1}. ${previous.reference_policy === "solution_pdf" ? "Solution PDF policy" : "Available materials policy"} · ${display.main} · ${display.detail}`, "field-hint");
          appendText(history, "p", gradingReferences(prior).text, "field-hint");
          scoringNotes(previous.score).forEach((text) => appendText(history, "p", text, "field-hint"));
          if (previous.grading && finite(previous.grading.reference_count)) appendText(history, "p", `${previous.grading.reference_count} ${gradingUnits(previous.score, "answers")} had supplied reference solutions.`, "field-hint");
          if (previous.assessment_id) appendText(history, "p", `Saved assessment: ${previous.assessment_id}`, "field-hint");
          const grade = previous.grading;
          if (grade) appendText(history, "p", `Earlier grading usage: ${number(grade.usage?.input_tokens, 0)} input / ${number(grade.usage?.output_tokens, 0)} output tokens · ${number(grade.api_calls, 0)} calls · ${duration(grade.latency_seconds)} summed request time.`, "field-hint");
          const oldRetries = retrySummary({grading_attempt_counts: previous.attempt_counts});
          if (oldRetries.gradingTotal) appendText(history, "p", `${oldRetries.gradingTotal} earlier grading retries.`, "field-hint");
        });
        card.append(history);
      }
      // Older campaigns used the same error for missing answers and missing weights.
      const genericError = item.error === "Some answers or grades are missing. Displayed points are provisional.";
      if (item.error && !(genericError && unknownWeights(item))) appendText(card, "p", item.error, "field-hint batch-run-error");
      (item.score?.warnings || []).forEach((warning) => appendText(card, "p", warning, "field-hint"));
      $("batch-runs").append(card);
    });
  }
  function render(batch) {
    $("batch-detail").hidden = false; $("batch-name").textContent = batch.name || "Exam comparison";
    $("batch-status").textContent = label(batch.status);
    const reasoning = batch.reasoning_effort ? ` · Solver reasoning: ${batch.reasoning_effort}` : "";
    const pipeline = batch.solver_pipeline === "deepseek_python" ? "DeepSeek + Python"
      : batch.solver_pipeline === "qwen_python" ? "Qwen + Python" : "Standard baseline";
    const selection = batch.plan_verify === "ple-plan-verify-v1" ? ` · Plan + verify (PLE). ${window.QuestionControls.planVerifyDescription(batch.solver_pipeline)}`
      : batch.answer_selection?.policy === "three-solver-judge-v1"
      ? " · Three solver candidates per numbered subquestion. The same solver model judges and selects one unchanged for grading"
      : "";
    $("batch-method").textContent = `${pipeline}${selection} · ${batch.models?.length || 0} models · ${batch.exams?.length || 0} exams${reasoning} · Grader: ${batch.grader_model || "Configured grader"} · Three independent grading votes per question for full responses. Each part has its own grade. All requests share the local rate limit.`;
    const referencePolicy = $("batch-reference-policy");
    if (batch.reference_policy === "solution_pdf") {
      const ready = (batch.items || []).filter((item) => gradingReferences(item).status === "ready").length;
      referencePolicy.textContent = `Requested references: matching solution PDF pages for each problem, sent only to the grader. Full reference coverage recorded for ${ready} / ${batch.items?.length || 0} runs; other references are pending, incomplete or unavailable. Each assessment grades its run's saved solver answers. Any earlier grades are archived separately and excluded from the current scores.`;
    } else referencePolicy.textContent = "Reference policy: available grading materials. Official solution coverage is shown per run; answers without official references receive provisional automatic judgement.";
    $("batch-retry-policy").textContent = (batch.items || []).some((item) => item.solver_attempt_counts || item.grading_attempt_counts)
      ? retryPolicyText(batch)
      : "No automatic retry metadata was saved for this experiment.";
    const summary = batch.summary || {}, progress = $("batch-progress"); progress.replaceChildren();
    [[summary.completed || 0, "complete"], [summary.active || 0, "active"], [summary.pending || 0, "queued"], [summary.partial || 0, "incomplete"], [(summary.failed || 0) + (summary.interrupted || 0), "failed / interrupted"]].forEach(([count, text]) => appendText(progress, "span", `${count} ${text}`));
    const warning = $("batch-warning"), warnings = comparisonWarnings(batch);
    if (batch.status === "interrupted") warnings.unshift("This experiment was interrupted. Saved results remain available; unfinished requests are not counted as successful scores.");
    warning.hidden = !warnings.length; warning.textContent = warnings.join(" ");
    renderMatrix(batch); renderModels(batch); renderRuns(batch);
    const updated = new Date(batch.updated_at);
    $("batch-updated").textContent = `Updated ${Number.isNaN(updated.valueOf()) ? "locally" : updated.toLocaleString()}${TERMINAL.has(batch.status) ? "" : " · refreshes automatically"}`;
  }
  async function refresh() {
    if (loading) return;
    loading = true; clearTimeout(timer); $("batch-refresh").disabled = true;
    const current = ++version;
    let repeat = false;
    try {
      const data = await api("/api/exam-batches"), batches = data.batches || [];
      if (current !== version) return;
      $("batch-empty").hidden = batches.length > 0; $("batch-picker").hidden = !batches.length;
      $("batch-detail").hidden = !batches.length;
      if (batches.length) {
        if (!batches.some((batch) => batch.id === selected)) selected = batches[0].id;
        $("batch-select").replaceChildren();
        batches.forEach((batch) => { const option = node("option", `${batch.name || "Exam comparison"} · ${label(batch.status)}`); option.value = batch.id; $("batch-select").append(option); });
        $("batch-select").value = selected;
        const requested = selected, batch = await api(`/api/exam-batches/${encodeURIComponent(requested)}`);
        if (current !== version || requested !== selected) return;
        currentBatch = batch; render(batch); repeat = !TERMINAL.has(batch.status);
        const status = await api("/api/status");
        if (current !== version || requested !== selected) return;
        renderQuestionControls(batch, status);
      }
      $("batch-error").hidden = true; $("batch-error").textContent = "";
    } catch (error) {
      if (current === version) { $("batch-error").textContent = error.message; $("batch-error").hidden = false; repeat = true; }
    } finally {
      if (current === version) {
        loading = false; $("batch-refresh").disabled = false;
        if (repeat) timer = setTimeout(refresh, 5000);
      }
    }
  }
  $("batch-refresh").addEventListener("click", refresh);
  $("batch-select").addEventListener("change", () => {
    selected = $("batch-select").value;
    window.history.replaceState(null, "", `/batch-results#${new URLSearchParams({batch: selected})}`);
    version += 1; loading = false; refresh();
  });
  window.addEventListener("hashchange", () => {
    selected = new URLSearchParams(window.location.hash.slice(1)).get("batch") || "";
    version += 1; loading = false; refresh();
  });
  refresh();
})();
