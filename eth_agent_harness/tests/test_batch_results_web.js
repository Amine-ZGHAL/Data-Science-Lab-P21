"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");
const sourcePath = path.join(__dirname, "../eth_harness/web/batch-results.js");
const {modelSummary, scoreText, runURL, sumKnown, comparisonWarnings, retrySummary, itemLabel, gradingReferences} = require(sourcePath);

function score(points, max_points, extra = {}) {
  return {status: "complete", policy: "provided_points", points, max_points, percent: points / max_points * 100, ...extra};
}
function fixture(items, extra = {}) {
  return {id: "invented-batch", name: "Invented comparison", status: "complete", models: ["Invented/Model"], grader_model: "Invented/Grader",
    exams: [{exam_id: "one", label: "Invented exam one"}, {exam_id: "two", label: "Invented exam two"}],
    items: items.map((item, index) => ({id: String(index), exam_id: index ? "two" : "one", model: "Invented/Model", status: "complete", ...item})),
    summary: {total: 2, completed: 2}, updated_at: "2026-01-01T00:00:00Z", ...extra};
}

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
  constructor(tag) { this.tagName = tag; this.children = []; this.handlers = {}; this._text = ""; this.hidden = false; }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((child) => child.textContent).join(""); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this._text = ""; this.children = [...children]; }
  addEventListener(event, fn) { this.handlers[event] = fn; }
}
function browser(fetcher, hash = "") {
  const elements = new Map(), calls = [], timers = [], windowHandlers = {};
  const document = {getElementById(id) { if (!elements.has(id)) elements.set(id, new Element("div")); return elements.get(id); },
    createElement(tag) { return new Element(tag); }, querySelector() { return {content: "invented-local-token"}; }};
  const window = {location: {hash}, history: {replaceState() {}}, addEventListener(event, handler) { windowHandlers[event] = handler; }};
  const context = {document, window, URLSearchParams,
    setTimeout(fn) { timers.push(fn); return timers.length; }, clearTimeout() {},
    fetch: async (url, options) => { calls.push({url, options}); return {ok: true, json: async () => fetcher(url)}; }};
  vm.runInNewContext(fs.readFileSync(sourcePath, "utf8"), context);
  return {elements, calls, timers, windowHandlers};
}
async function settle() { for (let index = 0; index < 8; index++) await new Promise(setImmediate); }

test("page renders metadata safely, preserves provisional scores and uses only batch endpoints", async () => {
  const batch = fixture([{run_id: "run-one", score: score(0, 10), solver: {completed_count: 1, question_count: 1},
    grading: {completed_count: 1, total: 1, reference_count: 0, rubric_count: 1, modes: {reference_free: 1}}}, {status: "failed"}],
    {name: "<script>Invented name</script>", status: "partial"});
  const view = browser((url) => url === "/api/exam-batches" ? {batches: [batch]} : batch);
  await settle();
  assert.equal(view.elements.get("batch-name").textContent, "<script>Invented name</script>");
  assert.match(view.elements.get("batch-matrix").textContent, /0%/);
  assert.match(view.elements.get("batch-matrix").textContent, /provisional/);
  assert.match(view.elements.get("batch-runs").textContent, /generated reference/);
  assert.match(view.elements.get("batch-runs").textContent, /0 answers with supplied reference solutions/);
  assert.match(view.elements.get("batch-runs").textContent, /No official reference solutions were used/);
  assert.deepEqual(view.calls.map((call) => call.url), ["/api/exam-batches", "/api/exam-batches/invented-batch"]);
  assert.ok(view.calls.every((call) => call.options.headers["X-UI-Token"] === "invented-local-token"));
  assert.equal(view.timers.length, 0);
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
  assert.match(view.elements.get("batch-reference-policy").textContent, /Saved solver answers are reused/);
  assert.match(view.elements.get("batch-matrix").textContent, /Solution references pending/);
  assert.doesNotMatch(view.elements.get("batch-matrix").textContent, /90%/);
  assert.match(view.elements.get("batch-runs").textContent, /Earlier grading · 1 archived assessment/);
  assert.match(view.elements.get("batch-runs").textContent, /Available materials policy · 90%/);
  assert.match(view.elements.get("batch-runs").textContent, /excluded from the current comparison and means/);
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
