"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");
const sourcePath = path.join(__dirname, "../eth_harness/web/batch-results.js");
const {modelSummary, scoreText, runURL, sumKnown, comparisonWarnings, retrySummary, retryPolicyText, itemLabel, gradingReferences} = require(sourcePath);

function score(points, max_points, extra = {}) {
  return {status: "complete", policy: "provided_points", points, max_points, percent: points / max_points * 100, ...extra};
}
function fixture(items, extra = {}) {
  return {id: "invented-batch", name: "Invented comparison", status: "complete", models: ["Invented/Model"], grader_model: "Invented/Grader",
    exams: [{exam_id: "one", label: "Invented exam one"}, {exam_id: "two", label: "Invented exam two"}],
    items: items.map((item, index) => ({id: String(index), exam_id: index ? "two" : "one", model: "Invented/Model", status: "complete", ...item})),
    summary: {total: 2, completed: 2}, updated_at: "2026-01-01T00:00:00Z", ...extra};
}

test("solver and grading retry policies are displayed independently", () => {
  const legacy = retryPolicyText({grading_retry_policy: "until_graded"});
  assert.match(legacy, /solver questions get up to two retries/);
  assert.doesNotMatch(legacy, /solver answers retry without an attempt cap/);
  const continuous = retryPolicyText({solver_retry_policy: "until_solved_except_504", grading_retry_policy: "bounded"});
  assert.match(continuous, /solver answers retry without an attempt cap, except confirmed HTTP 504/);
  assert.match(continuous, /grading answers get up to two retries/);
  assert.doesNotMatch(continuous, /solver questions get up to two retries/);
  const limited = retryPolicyText({solver_retry_policy: "until_solved_except_504", solver_retry_limit: 4, grading_retry_policy: "until_graded"});
  assert.match(limited, /4 retries after its initial attempt/);
  assert.match(limited, /HTTP 504/);
  assert.doesNotMatch(limited, /solver answers retry without an attempt cap/);
  assert.match(limited, /grades retry without an attempt cap/);
});

test("mean exam percentage differs from explicitly pooled official points", () => {
  const result = modelSummary(fixture([{score: score(10, 10)}, {score: score(0, 90)}]), "Invented/Model");
  assert.equal(result.mean, 50); assert.equal(result.weighted, 10); assert.equal(result.completed, 2);
});

test("failed and incomplete runs do not become zeros or complete percentages", () => {
  const partial = score(5, 20, {status: "incomplete", percent: 25, points_are_subtotal: true});
  const batch = fixture([{score: score(8, 10)}, {score: partial, status: "partial"}]);
  const result = modelSummary(batch, "Invented/Model");
  assert.equal(result.mean, 80); assert.equal(result.completed, 1); assert.equal(result.total, 2);
  assert.deepEqual(scoreText(batch.items[1]), {main: "Incomplete", detail: "5 / 20 subtotal", complete: false});
  assert.equal(modelSummary(fixture([{status: "failed"}]), "Invented/Model").mean, null);
  assert.equal(scoreText({status: "failed"}).main, "Failed");
});

test("zero marks remain valid and mixed policies never pool incompatible units", () => {
  const batch = fixture([{score: score(0, 10)}, {score: score(1, 1, {policy: "equal_weight"})}]);
  assert.equal(scoreText(batch.items[0]).main, "0%");
  assert.equal(modelSummary(batch, "Invented/Model").mean, 50);
  assert.equal(modelSummary(batch, "Invented/Model").weighted, null);
});

test("a partial run with a zero policy shows its score, grading coverage and zero count", async () => {
  const partial = {status: "partial", score: score(47, 56, {scoring_basis: "missing_answers_zero", total: 31, graded_count: 29})};
  const batch = fixture([partial, {score: score(10, 10)}]);
  assert.equal(itemLabel(partial), "Incomplete");
  assert.deepEqual(scoreText(partial), {main: "83.93%",
    detail: "47 / 56 · provisional · 29 / 31 parts graded · 2 unanswered parts counted as zero", complete: true});
  assert.match(scoreText({...partial, score: {...partial.score, graded_count: 30}}).detail, /1 unanswered part counted as zero$/);
  const summary = modelSummary(batch, "Invented/Model");
  assert.equal(summary.completed, 2);
  assert.equal(summary.missingAnswerScores, 1);
  assert.equal(summary.mean, (47 / 56 * 100 + 100) / 2);
  const page = browser(url => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  await settle();
  for (const id of ["batch-matrix", "batch-runs"]) {
    assert.match(page.elements.get(id).textContent, /83\.93%.*29 \/ 31 parts graded · 2 unanswered parts counted as zero/);
  }
  for (const id of ["batch-matrix", "batch-models"]) {
    assert.match(page.elements.get(id).textContent, /2 \/ 2 exams with scores.*Unanswered parts count as zero in 1 exam/);
  }
});

test("queued and active point estimates stay out of means until a percentage is available", () => {
  const item = {point_resolution_pending: true, status: "queued_grading",
    grading: {completed_count: 4, total: 4},
    score: {status: "incomplete", graded_count: 2, total: 4, points: 3, points_are_subtotal: true}};
  assert.equal(scoreText(item).main, "Point estimate queued");
  assert.match(scoreText(item).detail, /All answers graded.*3 points subtotal/);
  item.status = "grading";
  assert.equal(scoreText(item).main, "Estimating missing points");
  assert.equal(modelSummary(fixture([item]), "Invented/Model").mean, null);
  item.status = "interrupted";
  assert.equal(scoreText(item).main, "Interrupted");
  item.status = "complete";
  delete item.point_resolution_pending;
  item.score = score(8, 10, {scoring_basis: "grader_estimated"});
  assert.equal(scoreText(item).main, "80%");
  assert.match(scoreText(item).detail, /provisional · estimated point allocation/);
  assert.equal(modelSummary(fixture([item]), "Invented/Model").mean, 80);
});

test("legacy Results distinguishes missing weights from missing or unassessable answers", async () => {
  const item = {status: "partial", grading: {completed_count: 2, total: 2},
    score: {status: "incomplete", graded_count: 0, total: 2, pending_count: 2},
    error: "Some answers or grades are missing. Displayed points are provisional."};
  const batch = fixture([item]);
  const view = browser((url) => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  await settle();
  assert.match(view.elements.get("batch-matrix").textContent, /Point weights missing.*All answers graded/);
  assert.doesNotMatch(view.elements.get("batch-runs").textContent, /answers or grades are missing/);
  for (const key of ["unassessable_count", "failed_count", "missing_count", "conflict_count"]) {
    assert.doesNotMatch(scoreText({...item, score: {...item.score, [key]: 1}}).detail, /All answers graded/);
  }
});

test("estimated parent scores retain their warning in means and comparisons", () => {
  const estimated = score(8, 10, {total: 2, grouped_parent_count: 1, original_question_count: 5,
    scoring_basis: "grader_estimated", estimated_group_count: 1});
  const batch = fixture([{exam_id: "one", score: estimated}, {exam_id: "one", score: score(7, 10, {total: 2})}]);
  assert.match(scoreText(batch.items[0]).detail, /provisional · estimated point allocation/);
  assert.equal(modelSummary(batch, "Invented/Model").estimatedRuns, 1);
  assert.equal(modelSummary(batch, "Invented/Model").mean, 75);
  assert.match(comparisonWarnings(batch)[0], /not directly comparable/);
});

test("grouped grading coverage is labelled as units, not separately scored answer parts", async () => {
  const batch = fixture([{grading_reference_policy: "solution_pdf",
    score: score(8, 10, {total: 2, grouped_parent_count: 1, original_question_count: 5,
      scoring_basis: "grader_estimated", estimated_group_count: 1}),
    grading: {completed_count: 2, total: 2, reference_count: 2, rubric_count: 2}}]);
  const view = browser((url) => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  await settle();
  const runs = view.elements.get("batch-runs").textContent;
  assert.match(runs, /Provisional score · estimated point allocation/);
  assert.match(runs, /Grading: 2 \/ 2 grading units completed/);
  assert.match(runs, /all 2 grading units/);
  assert.match(runs, /1 parent question is graded as whole groups across 5 original answer parts/);
  assert.match(runs, /estimates are not official marks/);
  assert.doesNotMatch(runs, /2 answers with supplied reference solutions/);
  assert.match(view.elements.get("batch-matrix").textContent, /Includes 1 score with estimated point allocations/);
});

test("original grades appear separately without completing a pending numeric regrade", async () => {
  const batch = fixture([{exam_id: "one", original_grade_score: {points: 9, total: 10, count: 5},
    score: score(3, 10, {status: "incomplete", total: 2, graded_count: 1, points_are_subtotal: true,
      grouped_parent_count: 2, original_question_count: 5, scoring_basis: "grader_estimated"})}]);
  const open = () => browser(url => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  const view = open(); await settle();
  for (const id of ["batch-runs", "batch-matrix"]) {
    assert.match(view.elements.get(id).textContent, /Original grades · 9 \/ 10 \(90%\) · provisional/);
  }
  assert.match(view.elements.get("batch-matrix").textContent, /Numeric regrade · Incomplete/);
  assert.equal(modelSummary(batch, "Invented/Model").mean, null);
  batch.items[0].original_grade_score.count = 4;
  const mismatch = open(); await settle();
  assert.doesNotMatch(mismatch.elements.get("batch-matrix").textContent, /Original grades/);
});

test("unknown usage stays unknown; observed partial usage is marked partial", () => {
  assert.deepEqual(sumKnown([undefined, null]), {value: null, partial: true});
  assert.deepEqual(sumKnown([0, 5, null]), {value: 5, partial: true});
  const batch = fixture([{solver: {latency_seconds: 10, usage: {input_tokens: 100, output_tokens: 5}}, grading: {latency_seconds: 40, usage: {input_tokens: null, output_tokens: null}}}]);
  const result = modelSummary(batch, "Invented/Model");
  assert.equal(result.solverSeconds.value, 10); assert.equal(result.gradingSeconds.value, 40);
  assert.deepEqual(result.input, {value: 100, partial: true});
});

test("run links only use encoded local fragments", () => {
  assert.equal(runURL({exam_id: "exam &1", run_id: "run?2"}), "/#exam=exam+%261&run=run%3F2");
  assert.equal(runURL({exam_id: "one"}), null);
});

test("different grading weights for the same exam warn about comparability", () => {
  const batch = fixture([{exam_id: "one", score: score(2, 10, {total: 2})}, {exam_id: "one", model: "Other", score: score(2, 12, {total: 2})}]);
  assert.equal(comparisonWarnings(batch).length, 1);
  batch.items[1].score.max_points = 10 + 1e-12;
  assert.equal(comparisonWarnings(batch).length, 0);
  batch.items[1].score.policy = "equal_weight";
  assert.equal(comparisonWarnings(batch).length, 1);
  batch.items[0].exam_sha256 = "invented-first-version"; batch.items[1].exam_sha256 = "invented-second-version";
  assert.match(comparisonWarnings(batch)[0], /different exam versions/);
});

test("retry totals count extra actual attempts per question without counting initial attempts", () => {
  const item = {solver_attempt_counts: {a: 3, b: 2, blocked: 0, success: 1}, grading_attempt_counts: {a: 2, b: 1}};
  const retries = retrySummary(item);
  assert.equal(retries.solverTotal, 3); assert.equal(retries.gradingTotal, 1);
  assert.deepEqual(retries.solver.map((part) => part.question_id), ["a", "b"]);
  assert.equal(modelSummary(fixture([item]), "Invented/Model").solverRetries, 3);
  assert.equal(itemLabel({status: "queued", retry_phase: "solver"}), "Waiting to retry solver");
  assert.equal(itemLabel({status: "queued", retry_phase: "preparation"}), "Waiting to retry preparation");
  assert.equal(itemLabel({status: "solving", retry_phase: "preparation"}), "Retrying preparation");
  assert.equal(itemLabel({status: "grading", retry_phase: "grading"}), "Retrying grading");
  assert.equal(itemLabel({status: "partial", retry_phase: "grading"}), "Incomplete");
});

test("solution reference labels distinguish requested, missing, partial and confirmed coverage", () => {
  const item = {grading_reference_policy: "solution_pdf", status: "queued_grading"};
  assert.equal(gradingReferences(item).status, "pending");
  assert.match(gradingReferences(item).short, /pending/);
  item.status = "failed"; assert.equal(gradingReferences(item).status, "unavailable");
  item.grading = {reference_count: 0, total: 3}; assert.equal(gradingReferences(item).status, "missing");
  item.grading.reference_count = 2; assert.equal(gradingReferences(item).status, "partial");
  item.grading.reference_count = 3; assert.equal(gradingReferences(item).status, "ready");
  delete item.grading.total; assert.equal(gradingReferences(item).status, "partial");
  delete item.grading.reference_count; assert.equal(gradingReferences(item).status, "unknown");
  item.grading_reference_policy = "available_materials"; assert.equal(gradingReferences(item).status, "available");
});

test("reference-policy mismatches warn and archived grades never enter current means or usage", () => {
  const old = {reference_policy: "available_materials", score: score(10, 10), grading: {usage: {input_tokens: 9000, output_tokens: 900}}};
  const batch = fixture([{exam_id: "one", grading_reference_policy: "solution_pdf", score: score(2, 10), grading: {usage: {input_tokens: 200, output_tokens: 20}}, grading_history: [old]},
    {exam_id: "one", model: "Other", grading_reference_policy: "available_materials", score: score(3, 10)}]);
  const summary = modelSummary(batch, "Invented/Model");
  assert.equal(summary.mean, 20); assert.equal(summary.input.value, 200);
  assert.match(comparisonWarnings(batch)[0], /different reference policies/);
  batch.items[0].score = null; batch.items[0].grading = null;
  assert.equal(modelSummary(batch, "Invented/Model").mean, null);
});

class Element {
  constructor(tag) { this.tagName = tag; this.children = []; this.handlers = {}; this.dataset = {}; this._text = ""; this.hidden = false; this.selectors = new Map(); }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((child) => child.textContent).join(""); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this._text = ""; this.children = [...children]; }
  addEventListener(event, fn) { this.handlers[event] = fn; }
  querySelector(selector) { if (!this.selectors.has(selector)) this.selectors.set(selector, new Element("span")); return this.selectors.get(selector); }
}
function browser(fetcher, hash = "") {
  const elements = new Map(), calls = [], timers = [], windowHandlers = {};
  const document = {getElementById(id) { if (!elements.has(id)) elements.set(id, new Element("div")); return elements.get(id); },
    createElement(tag) { return new Element(tag); }, querySelector() { return {content: "invented-local-token"}; }};
  const window = {location: {hash}, history: {replaceState() {}}, addEventListener(event, handler) { windowHandlers[event] = handler; }};
  const context = {document, window, URLSearchParams,
    setTimeout(fn) { timers.push(fn); return timers.length; }, clearTimeout() {},
    fetch: async (url, options) => { calls.push({url, options}); return {ok: true, json: async () => fetcher(url)}; }};
  vm.runInNewContext(fs.readFileSync(path.join(path.dirname(sourcePath), "question-controls.js"), "utf8"), context);
  vm.runInNewContext(fs.readFileSync(sourcePath, "utf8"), context);
  return {elements, calls, timers, windowHandlers};
}
async function settle() { for (let index = 0; index < 8; index++) await new Promise(setImmediate); }

test("page renders metadata safely, preserves provisional scores and uses only aggregate endpoints", async () => {
  const batch = fixture([{run_id: "run-one", score: score(0, 10), solver: {completed_count: 1, question_count: 1},
    grading: {completed_count: 1, total: 1, reference_count: 0, rubric_count: 1, modes: {reference_free: 1}}}, {status: "failed"}],
    {name: "<script>Invented name</script>", status: "partial", reasoning_effort: "low"});
  const view = browser((url) => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  await settle();
  assert.equal(view.elements.get("batch-name").textContent, "<script>Invented name</script>");
  assert.match(view.elements.get("batch-method").textContent, /Solver reasoning: low/);
  assert.match(view.elements.get("batch-matrix").textContent, /0%/);
  assert.match(view.elements.get("batch-matrix").textContent, /provisional/);
  assert.match(view.elements.get("batch-runs").textContent, /generated reference/);
  assert.match(view.elements.get("batch-runs").textContent, /0 answers with supplied reference solutions/);
  assert.match(view.elements.get("batch-runs").textContent, /No official reference solutions were used/);
  assert.deepEqual(view.calls.map((call) => call.url), ["/api/exam-batches", "/api/exam-batches/invented-batch", "/api/status"]);
  assert.ok(view.calls.every((call) => call.options.headers["X-UI-Token"] === "invented-local-token"));
  assert.equal(view.timers.length, 0);
});

test("results label the saved solver pipeline without calling Python runs baseline", async () => {
  for (const [solver_pipeline, expected] of [[undefined, "Standard baseline"], ["baseline", "Standard baseline"],
    ["qwen_python", "Qwen + Python"], ["deepseek_python", "DeepSeek + Python"]]) {
    const batch = fixture([], {solver_pipeline});
    const view = browser((url) => url === "/api/exam-batches" ? {batches: [batch]} : batch);
    await settle();
    assert.ok(view.elements.get("batch-method").textContent.startsWith(`${expected} · `));
    assert.match(view.elements.get("batch-method").textContent, /Three independent grading votes/);
  }
});

test("results distinguish same-model answer selection from grading votes", async () => {
  const answer_selection = {policy: "three-solver-judge-v1", candidate_count: 3, judge_policy: "same_as_solver", candidate_temperature: 0.7};
  const batch = fixture([], {answer_selection});
  const view = browser((url) => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  await settle();
  assert.match(view.elements.get("batch-method").textContent, /same solver model judges and selects one unchanged/);
  assert.match(view.elements.get("batch-method").textContent, /Three independent grading votes/);
});

test("Plan + verify distinguishes self-checks, final fixes and unfinished work", async () => {
  const plan_verify = "ple-plan-verify-v1";
  const batch = fixture([{solver: {plan_verify, plan_verify_counts: {groups: 3, passed: 1, unverified: 1}}}], {plan_verify});
  const page = browser((url) => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  await settle();
  assert.match(page.elements.get("batch-method").textContent, /Plan \+ verify.*unverified.*grading votes/);
  assert.match(page.elements.get("batch-runs").textContent, /1 \/ 3 subquestions passed.*1 unverified/);
  const view = questionView(), run = numberedRun();
  run.plan_verify = plan_verify;
  run.plan_verify_results = Object.fromEntries(["verifier", "fix", "verifier"].map((stage, i) => [`group${i + 1}`, {attempts: [{stage}]}]));
  view.context.renderMarkdownSubquestionResults(run, true);
  const records = view.elements.get("question-results").children.filter((node) => node.className === "question-response markdown-question-response");
  assert.match(records[0].textContent, /Solver check passed/);
  assert.match(records[1].textContent, /Final fix unverified/);
  assert.doesNotMatch(records[2].textContent, /Solver check passed/);
});

test("Python Plan + verify shows stage calls and Python runs separately even when a stage uses no tools", async () => {
  const plan_verify = "ple-plan-verify-v1", solver_pipeline = "deepseek_python";
  const plan_verify_counts = {groups: 2, passed: 1, unverified: 1, planner_calls: 4, worker_calls: 5, verifier_calls: 3, fix_calls: 4,
    planner_python_calls: 1, worker_python_calls: 3, verifier_python_calls: 0, fix_python_calls: 2};
  const batch = fixture([{solver: {plan_verify, plan_verify_counts}}], {plan_verify, solver_pipeline});
  const page = browser((url) => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  await settle();
  assert.match(page.elements.get("batch-method").textContent, /DeepSeek \+ Python.*Plan \+ verify.*fresh Python session/);
  const counts = page.elements.get("batch-runs").textContent;
  assert.match(counts, /tool turns and stage retries.*4 planner · 5 worker · 3 verifier · 4 fix/);
  assert.match(counts, /Python runs · 1 planner · 3 worker · 0 verifier · 2 fix/);
});

test("active batch refreshes automatically, and an empty catalog shows no details", async () => {
  const batch = fixture([], {status: "running"});
  const active = browser((url) => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  await settle(); assert.equal(active.timers.length, 1);
  const empty = browser(() => ({batches: []}));
  await settle(); assert.equal(empty.elements.get("batch-empty").hidden, false); assert.equal(empty.elements.get("batch-detail").hidden, true);
});

test("retry history links to initial runs and reports cumulative usage once", async () => {
  const batch = fixture([{status: "solving", run_id: "retry-run", retry_phase: "solver", retry_question_id: "q1",
    solver_attempt_counts: {q1: 3, q2: 1}, grading_attempt_counts: {q1: 2},
    solver: {usage: {input_tokens: 300, output_tokens: 50}, api_calls: 4},
    attempts: {solver: [{run_id: "initial-run", question_id: null, usage: {input_tokens: 100}}, {run_id: "retry-run", question_id: "q1", usage: {input_tokens: 200}}], grading: [{assessment_id: "assessment-two", question_id: "q1", status: "complete"}]}}], {status: "running"});
  const view = browser((url) => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  await settle();
  assert.match(view.elements.get("batch-matrix").textContent, /Retrying solver/);
  assert.match(view.elements.get("batch-runs").textContent, /q1: 2 retries \(3 attempts\)/);
  assert.match(view.elements.get("batch-runs").textContent, /Initial solver run/);
  assert.match(view.elements.get("batch-runs").textContent, /Grading retry · q1/);
  assert.match(view.elements.get("batch-retry-policy").textContent, /Valid incorrect answers are kept/);
  assert.equal(modelSummary(batch, "Invented/Model").input.value, 300);
  const links = [];
  function collect(element) { if (element.tagName === "a") links.push(element.href); element.children.forEach(collect); }
  collect(view.elements.get("batch-runs"));
  assert.ok(links.includes("/#exam=one&run=initial-run"));
});

test("pending solution regrading shows old scores only in a separate archive", async () => {
  const batch = fixture([{status: "queued_grading", run_id: "unchanged-solver-run", grading_reference_policy: "solution_pdf", grading: null, score: null,
    grading_history: [{reference_policy: "available_materials", assessment_id: "prior-assessment", grading: {status: "complete", reference_count: 0, usage: {input_tokens: 400, output_tokens: 50}}, score: score(9, 10)}]}],
    {reference_policy: "solution_pdf", status: "running"});
  const view = browser((url) => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  await settle();
  assert.match(view.elements.get("batch-reference-policy").textContent, /Full reference coverage recorded for 0 \/ 1 runs/);
  assert.match(view.elements.get("batch-reference-policy").textContent, /Each assessment grades its run's saved solver answers/);
  assert.match(view.elements.get("batch-matrix").textContent, /Solution references pending/);
  assert.doesNotMatch(view.elements.get("batch-matrix").textContent, /90%/);
  assert.match(view.elements.get("batch-runs").textContent, /Earlier grading · 1 archived assessment/);
  assert.match(view.elements.get("batch-runs").textContent, /Available materials policy · 90%/);
  assert.match(view.elements.get("batch-runs").textContent, /excluded from the current comparison and means/);
});

test("continuous grading policy shows uncapped unresolved retries while preserving solver allowance", async () => {
  const batch = fixture([{status: "queued_grading", run_id: "saved-run", retry_phase: "grading",
    solver_attempt_counts: {q1: 1}, grading_attempt_counts: {q1: 8}}],
    {status: "running", grading_retry_policy: "until_graded"});
  const view = browser((url) => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  await settle();
  assert.match(view.elements.get("batch-retry-policy").textContent, /without an attempt cap/);
  assert.match(view.elements.get("batch-retry-policy").textContent, /Valid incorrect answers are kept/);
  assert.match(view.elements.get("batch-retry-policy").textContent, /unknown point allocations/);
  assert.match(view.elements.get("batch-runs").textContent, /Failed solver questions get up to two retries/);
  assert.match(view.elements.get("batch-runs").textContent, /unassessable grades retry without an attempt cap until a grade is obtained/);
});

test("official reference coverage is displayed per run and never inferred from policy alone", async () => {
  const batch = fixture([{grading_reference_policy: "solution_pdf", score: score(2, 10), grading: {reference_count: 2, total: 2}},
    {grading_reference_policy: "solution_pdf", score: score(3, 10), grading: {reference_count: 1, total: 2}}], {reference_policy: "solution_pdf"});
  const view = browser((url) => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  await settle();
  assert.match(view.elements.get("batch-reference-policy").textContent, /coverage recorded for 1 \/ 2 runs/);
  assert.match(view.elements.get("batch-matrix").textContent, /Official solution PDF references/);
  assert.match(view.elements.get("batch-matrix").textContent, /Partial solution references/);
  assert.match(view.elements.get("batch-runs").textContent, /full coverage is not confirmed/);
});

test("switching batches ignores a late response from the previous selection", async () => {
  const first = fixture([], {id: "first", name: "First"}), second = fixture([], {id: "second", name: "Second"});
  let resolveFirst;
  const pending = new Promise((resolve) => { resolveFirst = resolve; });
  const view = browser((url) => url === "/api/exam-batches" ? {batches: [first, second]} : url.endsWith("first") ? pending : second);
  await settle();
  view.elements.get("batch-select").value = "second";
  view.elements.get("batch-select").handlers.change();
  await settle(); resolveFirst(first); await settle();
  assert.equal(view.elements.get("batch-name").textContent, "Second");
  assert.equal(view.elements.get("batch-refresh").disabled, false);
});

test("run deep links select only catalog exams and runs belonging to that exam", async () => {
  const appSource = fs.readFileSync(path.join(__dirname, "../eth_harness/web/app.js"), "utf8");
  const linkedFunction = appSource.match(/  async function openLinkedRun\(\) \{[\s\S]*?\n  \}/)[0];
  const selected = [];
  const context = {URLSearchParams, window: {location: {hash: "#exam=one&run=run-one"}},
    state: {exams: [{id: "one"}]},
    async selectExam(id) { selected.push(id); context.state.exam = {id, runs: [{id: "run-one"}]}; },
    async selectRun(id) { selected.push(id); }};
  vm.createContext(context); vm.runInContext(linkedFunction, context);
  await context.openLinkedRun(); assert.deepEqual(selected, ["one", "run-one"]);
  selected.length = 0; context.window.location.hash = "#exam=one&run=unrelated-run";
  await context.openLinkedRun(); assert.deepEqual(selected, ["one"]);
  selected.length = 0; context.window.location.hash = "#exam=unknown&run=run-one";
  await context.openLinkedRun(); assert.deepEqual(selected, []);
});

function questionView() {
  const source = fs.readFileSync(path.join(__dirname, "../eth_harness/web/app.js"), "utf8");
  const elements = new Map(), retries = [];
  const $ = (id) => { if (!elements.has(id)) elements.set(id, new Element("div")); return elements.get(id); };
  const context = {
    $, document: {createElement: (tag) => new Element(tag), createTextNode(text) { const node = new Element("#text"); node.textContent = text; return node; }},
    state: {markdownSolverMode: "subquestions", rateLimit: 10, run: null},
    solverRetryBlocked: () => false,
    retrySolverPart: (run, part, batch) => retries.push({runId: run.id, questionId: part.question_id, batch}),
    renderExams() {}, syncControls() {}, renderJobs() {}, trackJob() {}, loadRunSolutionPages() {},
    api: async () => ({}),
  };
  vm.createContext(context);
  // The extracted refreshState helper uses the same public model constants as
  // the complete app; include those declarations in this synthetic harness.
  for (const name of ["QWEN_PYTHON_MODEL", "PYTHON_GRADER_MODEL", "PYTHON_MODELS", "PLAN_VERIFY"]) {
    const declaration = source.match(new RegExp(`^  const ${name} = .*;$`, "m"));
    assert.ok(declaration, `Missing app constant ${name}`);
    vm.runInContext(declaration[0], context);
  }
  for (const name of ["element", "quantity", "pdfConcurrencyLabel", "numberedGroups", "inheritedFigurePlan", "sharedDiagramPlan", "formattingRetry", "executionLabel", "markdownRunPreparation",
    "partLabel", "previewableImages", "imageGallery", "solverPartRetry", "markdownPreparationRecord", "renderContextScopes", "diagramDescriptionDetails", "diagramContextOverview", "attachedDiagramContext", "attachedCoursePassages", "renderMarkdownSubquestionResults", "refreshState"]) {
    const start = source.search(new RegExp(`^  (?:async )?function ${name}\\(`, "m"));
    assert.ok(start >= 0, `Missing app function ${name}`);
    const rest = source.slice(start + 1);
    const next = rest.search(/^  (?:async )?function /m);
    vm.runInContext(source.slice(start, next < 0 ? undefined : start + 1 + next), context);
  }
  return {context, elements, retries};
}

test("new-run preparation follows the running server grouping and keeps older server fallbacks", async () => {
  const view = questionView();
  for (const [mode, expected, phrase] of [
    ["numbered_groups", "numbered_groups", /1\.1.*\(a\).*\(b\).*1\.2/],
    ["whole_problems", "whole_problems", /one problem with all its subparts/],
    [undefined, "subquestions", /individual subquestions/],
  ]) {
    view.context.api = async (url) => { assert.equal(url, "/api/state"); return {markdown_solver_mode: mode}; };
    await view.context.refreshState();
    assert.equal(view.context.state.markdownSolverMode, expected);
    assert.match(view.context.markdownRunPreparation().note, phrase);
  }
});

test("Plan + verify capabilities distinguish Python-enabled and older text-only servers", async () => {
  const {context} = questionView();
  for (const [data, text, python] of [[{plan_verify: "ple-plan-verify-v1", plan_verify_python: true}, true, true],
    [{plan_verify: "ple-plan-verify-v1"}, true, false], [{}, false, false]]) {
    context.api = async () => data;
    await context.refreshState();
    assert.equal(context.state.canPlanVerify, text);
    assert.equal(context.state.canPlanVerifyPython, python);
  }
});

function numberedRun() {
  const child = (group, letter) => ({id: `${group}_${letter}`, problem: "1", subproblem: `${group}(${letter})`, answer: `Invented ${group} ${letter} answer`, selected_option: null});
  const firstAnswers = [child("1.1", "a"), child("1.1", "b")];
  return {id: "invented-numbered-run", execution_mode: "markdown_subquestions", solver_concurrency: 4,
    subquestion_plan: {policy: "markdown-numbered-groups-v1", questions: [
      {id: "group1", parent_id: "problem1", problem: "1", subproblem: "1.1", answer_labels: ["a", "b"], markdown: "Invented 1.1 with a and b", depends_on: []},
      {id: "group2", parent_id: "problem1", problem: "1", subproblem: "1.2", answer_labels: ["c", "d"], markdown: "Invented 1.2 with c and d", depends_on: ["group1"]},
      {id: "group3", parent_id: "problem1", problem: "1", subproblem: "1.3", answer_labels: [""], markdown: "Invented 1.3", depends_on: []},
    ]}, markdown_results: [
      {question_id: "group1", status: "ok", answers: firstAnswers},
      {question_id: "group2", status: "ok", answers: [child("1.2", "c"), child("1.2", "d")], dependency_context: [
        {question_id: "group1", problem: "1", subproblem: "1.1", question: "Invented first question", answers: firstAnswers},
      ]},
      {question_id: "group3", status: "invalid_output", answers: [], error: "Invented malformed format"},
    ]};
}

function descendants(node) { return [node, ...node.children.flatMap(descendants)]; }

test("numbered subquestions render all child answers and all prerequisite answers without splitting requests", () => {
  const view = questionView(), run = numberedRun();
  view.context.renderMarkdownSubquestionResults(run, true);
  assert.match(view.context.executionLabel(run), /Numbered subquestions/);
  assert.match(view.elements.get("question-results-summary").textContent, /2 \/ 3 numbered subquestions answered/);
  const records = view.elements.get("question-results").children.filter((node) => node.className === "question-response markdown-question-response");
  assert.equal(records.length, 3);
  const firstParts = descendants(records[0]).filter((node) => node.tagName === "h4");
  assert.deepEqual(firstParts.map((node) => node.textContent), ["Problem 1 · 1.1(a)", "Problem 1 · 1.1(b)"]);
  const secondParts = descendants(records[1]).filter((node) => node.tagName === "h4");
  assert.deepEqual(secondParts.map((node) => node.textContent), ["Problem 1 · 1.1", "Problem 1 · 1.2(c)", "Problem 1 · 1.2(d)"]);
  const prerequisiteParts = descendants(records[1]).filter((node) => node.tagName === "h5");
  assert.deepEqual(prerequisiteParts.map((node) => node.textContent), ["Problem 1 · 1.1(a)", "Problem 1 · 1.1(b)"]);
  assert.match(records[1].textContent, /Invented 1\.1 a answer/);
  assert.match(records[1].textContent, /Invented 1\.1 b answer/);
  assert.match(records[1].textContent, /Each part is graded separately/);
  const retry = descendants(records[2]).find((node) => node.tagName === "button");
  assert.equal(retry.textContent, "Retry this subquestion and its parts");
  assert.match(retry.title, /all its nested parts.*depend on it/);
  retry.handlers.click();
  assert.deepEqual(view.retries, [{runId: run.id, questionId: "group3", batch: false}]);
});

test("historical individual subquestions keep their one-answer context and original retry scope", () => {
  const view = questionView(), run = numberedRun();
  run.subquestion_plan.policy = "markdown-subquestions-v1";
  run.markdown_results[1].dependency_context = [{question_id: "group1", problem: "1", subproblem: "a",
    answer: {text: "Invented legacy prerequisite answer", selected_option: "B"}}];
  view.context.renderMarkdownSubquestionResults(run, false);
  assert.match(view.context.executionLabel(run), /Markdown subquestions/);
  const content = view.elements.get("question-results");
  assert.match(content.textContent, /Invented legacy prerequisite answer/);
  assert.match(content.textContent, /Selected option: B/);
  const retry = descendants(content).find((node) => node.tagName === "button");
  assert.equal(retry.textContent, "Retry this subquestion");
  assert.match(retry.title, /saved subquestion and its dependent descendants/);
});

test("numbered subquestions show only diagrams actually sent, including an intentionally empty selection", () => {
  const view = questionView(), run = numberedRun();
  const diagram = (path) => ({path, mime_type: "image/png", data_url: "data:image/png;base64,AA=="});
  run.markdown_question_images = {problem1: [diagram("invented-all-parent-diagrams.png")]};
  run.question_images = {
    group1_part_1: [diagram("invented-first-selected-diagram.png")],
    group1_part_2: [diagram("invented-first-selected-diagram.png")],
    group2_part_1: [],
    group2_part_2: [],
  };
  view.context.renderMarkdownSubquestionResults(run, false);
  const images = descendants(view.elements.get("question-results")).filter((node) => node.tagName === "img");
  assert.deepEqual(images.map((image) => image.alt), ["invented-first-selected-diagram.png"]);
});

test("formatting failures retain solver output and offer formatting-only retry", () => {
  const view = questionView(), run = numberedRun();
  run.answer_formatting_policy = "verbatim-answer-format-v1";
  run.formatter_model = "Invented/Qwen";
  const part = run.markdown_results[2];
  part.raw_response = "Invented free answer with unescaped \\frac{x}{2}.";
  part.solver_request = {status: "ok", finish_reason: "stop", raw_response: part.raw_response};
  part.formatting = {model: run.formatter_model, status: "invalid_output", raw_response: "Invented malformed mapping", missing_answer_ids: [], usage: {output_tokens: 4}, latency_seconds: 2};
  view.context.renderMarkdownSubquestionResults(run, false);
  const content = view.elements.get("question-results");
  assert.match(content.textContent, /Formatting failed/);
  assert.match(content.textContent, /Invented free answer with unescaped/);
  assert.match(content.textContent, /Invented\/Qwen/);
  const retry = descendants(content).find((node) => node.tagName === "button");
  assert.equal(retry.textContent, "Retry formatting");
  assert.match(retry.title, /without rerunning this solver request/);
  retry.handlers.click();
  assert.deepEqual(view.retries, [{runId: run.id, questionId: "group3", batch: false}]);
  part.formatting = null;
  view.context.renderMarkdownSubquestionResults(run, false);
  assert.match(view.elements.get("question-results").textContent, /Awaiting formatting/);
  assert.doesNotMatch(view.elements.get("question-results-summary").textContent, /request error/);
  assert.match(view.elements.get("question-results-summary").textContent, /1 unfinished/);
  part.solver_request.status = "failed";
  view.context.renderMarkdownSubquestionResults(run, false);
  const solverRetry = descendants(view.elements.get("question-results")).find((node) => node.tagName === "button");
  assert.equal(solverRetry.textContent, "Retry this subquestion and its parts");
});

test("new formatter workflow is advertised only when the running server supports it", async () => {
  const view = questionView();
  view.context.api = async () => ({markdown_solver_mode: "numbered_groups", markdown_answer_formatting: "verbatim-answer-format-v1"});
  await view.context.refreshState();
  assert.match(view.context.markdownRunPreparation().note, /solver answers freely.*Qwen formatter/);
  view.context.api = async () => ({markdown_solver_mode: "numbered_groups"});
  await view.context.refreshState();
  assert.doesNotMatch(view.context.markdownRunPreparation().note, /Qwen formatter/);
});

test("full responses display the shared text once and identify all graded parts", () => {
  const view = questionView(), run = numberedRun();
  run.answer_formatting_policy = "full-response-v1";
  const part = run.markdown_results[0];
  part.raw_response = "Shared derivation";
  part.answers.forEach((answer) => { answer.answer = part.raw_response; });
  view.context.renderMarkdownSubquestionResults(run, true);
  const content = view.elements.get("question-results");
  assert.doesNotMatch(content.textContent, /Answer formatter/);
  const record = content.children.find((node) => node.className === "question-response markdown-question-response");
  assert.equal(record.textContent.split("Shared derivation").length, 2);
  for (const label of ["1.1(a)", "1.1(b)"]) assert.ok(record.textContent.includes(label));
});
