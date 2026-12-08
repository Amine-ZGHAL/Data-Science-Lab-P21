"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");
const web = path.join(__dirname, "../eth_harness/web");
const html = fs.readFileSync(path.join(web, "index.html"), "utf8");
const source = fs.readFileSync(path.join(web, "app.js"), "utf8");

class Node {
  constructor(value = "") {
    this.value = value; this.textContent = ""; this.children = []; this.listeners = {};
    this.dataset = {}; this.hidden = false; this.disabled = false;
    this.classList = {add() {}, remove() {}, toggle() {}};
  }
  addEventListener(name, handler) { this.listeners[name] = handler; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  setAttribute() {}
  querySelectorAll() { return []; }
  querySelector() { return new Node(); }
  closest() { return new Node(); }
}

function browser() {
  const nodes = new Map([...html.matchAll(/<[^>]*\bid="([^"]+)"[^>]*>/g)].map((match) =>
    [match[1], new Node(/\bvalue="([^"]*)"/.exec(match[0])?.[1] || "")]));
  const context = vm.createContext({
    document: {
      getElementById(id) { assert.ok(nodes.has(id), `Missing DOM control: ${id}`); return nodes.get(id); },
      querySelector() { return {content: "synthetic-test-token"}; },
      querySelectorAll() { return []; }, createElement() { return new Node(); },
    },
    window: {addEventListener() {}, location: {hash: ""}},
    // The startup request remains pending. No network or real data is used.
    fetch() { return new Promise(() => {}); },
    setTimeout() {}, clearTimeout() {}, URLSearchParams,
  });
  vm.runInContext(fs.readFileSync(path.join(web, "question-controls.js"), "utf8"), context);
  const exports = "globalThis.testApp = {state, examRunPayload, syncControls, syncAssessmentControls, syncGraderChoice, renderJobs, renderPythonSummary, renderPlanVerifySummary, pythonCountsLabel};";
  assert.ok(source.endsWith("})();\n"));
  vm.runInContext(source.slice(0, -6) + exports + "\n})();\n", context);
  const app = context.testApp;
  app.state.loading = false; app.state.demoOnly = false;
  app.state.exam = {id: "invented-exam", available: true, runs: []};
  return {...app, nodes};
}

function plain(value) { return JSON.parse(JSON.stringify(value)); }
function content(node) { return [node.textContent, ...node.children.map(content)].join(" "); }

test("standard mode keeps the existing payload without Python options", () => {
  const b = browser();
  b.nodes.get("solver-model").value = "Invented/Standard";
  b.nodes.get("reasoning-effort").value = "high";
  assert.deepEqual(plain(b.examRunPayload()), {exam_id: "invented-exam", model: "Invented/Standard", reasoning_effort: "high"});
});

test("three-solver selection keeps the judge tied to the chosen solver in both modes", () => {
  for (const pipeline of ["", "qwen_python", "deepseek_python"]) {
    const b = browser(); b.state.canPythonSolver = true; b.state.canDeepSeekPython = true; b.state.canAnswerSelection = true;
    b.nodes.get("solver-pipeline").value = pipeline;
    b.nodes.get("answer-strategy").value = "three-solver-judge-v1";
    b.nodes.get("solver-model").value = "Invented/Solver";
    const payload = plain(b.examRunPayload());
    assert.deepEqual(payload.answer_selection, {policy: "three-solver-judge-v1", candidate_count: 3, judge_policy: "same_as_solver", candidate_temperature: 0.7});
    assert.equal(Object.hasOwn(payload.answer_selection, "judge_model"), false);
    if (pipeline) assert.equal(payload.solver_pipeline, pipeline);
  }
});

test("three-solver selection cannot silently fall back for unsupported inputs or servers", () => {
  for (const extra of [{canAnswerSelection: false}, {exam: {id: "invented", structured_questions: {questions: []}}}, {exam: {id: "invented", source_mode: "pdf_pages"}}]) {
    const b = browser(); b.state.canAnswerSelection = true; Object.assign(b.state, extra);
    b.nodes.get("answer-strategy").value = "three-solver-judge-v1";
    assert.throws(() => b.examRunPayload(), /Markdown exam/);
    b.syncControls();
    assert.equal(b.nodes.get("three-solver-option").disabled, true);
  }
});

test("Plan + verify is opt-in, keeps the chosen model and reports verifier passes separately", () => {
  const b = browser(), policy = "ple-plan-verify-v1";
  b.state.canPlanVerify = true;
  b.nodes.get("solver-model").value = "Invented/Solver";
  b.nodes.get("answer-strategy").value = policy;
  b.syncControls();
  assert.equal(b.nodes.get("plan-verify-option").disabled, false);
  assert.match(b.nodes.get("answer-strategy-note").textContent, /fresh conversation.*unverified.*no overall time limit/);
  assert.deepEqual(plain(b.examRunPayload()), {exam_id: "invented-exam", model: "Invented/Solver", reasoning_effort: null, plan_verify: policy});
  b.renderPlanVerifySummary({plan_verify: policy, plan_verify_counts: {groups: 3, passed: 1, unverified: 1, planner_calls: 3, worker_calls: 2, verifier_calls: 3, fix_calls: 2}});
  const summary = b.nodes.get("run-plan-verify-summary");
  assert.match(content(summary), /1 \/ 3 subquestions passed.*1 unverified.*3 planner.*2 worker.*3 verifier.*2 fix/);
  assert.doesNotMatch(content(summary), /Python/);
  b.renderPlanVerifySummary({});
  assert.equal(summary.hidden, true);
});

test("Plan + verify works with either Python model and applies the limits to each stage", () => {
  for (const [pipeline, model] of [["qwen_python", "SwissAI-Research/Qwen/Qwen3.8-27B"],
    ["deepseek_python", "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"]]) {
    const b = browser();
    Object.assign(b.state, {canPlanVerify: true, canPlanVerifyPython: true, canPythonSolver: true, canDeepSeekPython: true});
    b.nodes.get("solver-pipeline").value = pipeline;
    b.nodes.get("answer-strategy").value = "ple-plan-verify-v1";
    b.nodes.get("python-call-limit").value = "2";
    b.syncControls();
    assert.equal(b.nodes.get("plan-verify-option").disabled, false);
    assert.equal(b.nodes.get("run-button").disabled, false);
    assert.match(b.nodes.get("answer-strategy-note").textContent, /planner, worker and verifier.*each worker fix.*fresh Python session.*variables reset/);
    for (const id of ["python-model-limit-label", "python-call-limit-label"]) assert.match(b.nodes.get(id).textContent, /per stage/);
    const payload = plain(b.examRunPayload());
    assert.deepEqual(payload, {exam_id: "invented-exam", model, reasoning_effort: null, solver_pipeline: pipeline,
      plan_verify: "ple-plan-verify-v1", python_settings: {max_model_calls: 8, max_python_calls: 2}});
    b.renderPythonSummary(payload);
    assert.match(content(b.nodes.get("run-python-summary")), /8 model calls and 2 Python runs per stage/);
    b.nodes.get("answer-strategy").value = "";
    b.syncControls();
    assert.equal(Object.hasOwn(b.examRunPayload(), "plan_verify"), false);
    assert.match(b.nodes.get("python-call-limit-label").textContent, /per subquestion/);
  }
});

test("Plan + verify blocks unsupported servers, inputs and Python modes without falling back", () => {
  for (const [available, exam, pipeline] of [[false, {}, ""], [true, {structured_questions: {}}, ""],
    [true, {source_mode: "pdf_pages"}, ""], [true, {}, "qwen_python"], [true, {}, "deepseek_python"]]) {
    const b = browser();
    b.state.canPlanVerify = available;
    b.state.canPythonSolver = true;
    b.state.canDeepSeekPython = true;
    Object.assign(b.state.exam, exam);
    b.nodes.get("solver-pipeline").value = pipeline;
    b.nodes.get("answer-strategy").value = "ple-plan-verify-v1";
    b.syncControls();
    assert.equal(b.nodes.get("plan-verify-option").disabled, true);
    assert.equal(b.nodes.get("run-button").disabled, true);
    assert.throws(() => b.examRunPayload(), /Markdown exam and local server support/);
  }
});

test("Python mode fixes Qwen and sends only its explicit limits", () => {
  const b = browser(); b.state.canPythonSolver = true;
  b.nodes.get("solver-pipeline").value = "qwen_python";
  b.nodes.get("solver-model").value = "Invented/Other";
  b.nodes.get("reasoning-effort").value = "high";
  assert.deepEqual(plain(b.examRunPayload()), {
    exam_id: "invented-exam", model: "SwissAI-Research/Qwen/Qwen3.8-27B", reasoning_effort: null,
    solver_pipeline: "qwen_python", python_settings: {max_model_calls: 8, max_python_calls: 6},
  });
});

test("unsupported inputs or older servers cannot silently run Python mode", () => {
  for (const extra of [{canPythonSolver: false}, {exam: {id: "invented", structured_questions: {questions: []}}}, {exam: {id: "invented", source_mode: "pdf_pages"}}]) {
    const b = browser(); b.state.canPythonSolver = true; Object.assign(b.state, extra);
    b.nodes.get("solver-pipeline").value = "qwen_python";
    b.syncControls();
    assert.equal(b.nodes.get("run-button").disabled, true);
    assert.throws(() => b.examRunPayload(), /requires a Markdown exam/);
  }
});

test("limits reject invalid counts and preserve an explicit zero Python allowance", () => {
  const b = browser(); b.state.canPythonSolver = true;
  b.nodes.get("solver-pipeline").value = "qwen_python";
  for (const [id, values] of [["python-model-limit", ["", "0", "-1", "1.5", "101"]], ["python-call-limit", ["", "-1", "1.5", "101"]]]) {
    for (const value of values) {
      b.nodes.get("python-model-limit").value = "8"; b.nodes.get("python-call-limit").value = "6";
      b.nodes.get(id).value = value;
      assert.throws(() => b.examRunPayload(), /whole numbers/);
    }
  }
  b.nodes.get("python-model-limit").value = "8"; b.nodes.get("python-call-limit").value = "0";
  assert.equal(b.examRunPayload().python_settings.max_python_calls, 0);
});

test("switching modes restores the standard solver choice and locks Qwen", () => {
  const b = browser(); b.state.canPythonSolver = true;
  b.nodes.get("solver-model").value = "Invented/Saved";
  b.nodes.get("reasoning-effort").value = "high";
  const mode = b.nodes.get("solver-pipeline");
  mode.value = "qwen_python"; mode.listeners.change();
  assert.equal(b.nodes.get("solver-model").value, "SwissAI-Research/Qwen/Qwen3.8-27B");
  assert.equal(b.nodes.get("solver-model").disabled, true);
  assert.equal(b.nodes.get("run-button").disabled, false);
  assert.equal(b.nodes.get("python-settings").hidden, false);
  assert.equal(b.nodes.get("reasoning-effort").disabled, true);
  assert.equal(b.nodes.get("reasoning-effort").value, "");
  mode.value = ""; mode.listeners.change();
  assert.equal(b.nodes.get("solver-model").value, "Invented/Saved");
  assert.equal(b.nodes.get("solver-model").disabled, false);
  assert.equal(b.nodes.get("python-settings").hidden, true);
  assert.equal(b.nodes.get("reasoning-effort").disabled, false);
  assert.equal(b.nodes.get("reasoning-effort").value, "high");
});

test("Python runs use fixed DeepSeek without replacing another run's grader choice", () => {
  const b = browser(); b.nodes.get("grader-model").value = "Invented/Grader";
  b.state.run = {solver_pipeline: "qwen_python"}; b.syncAssessmentControls();
  assert.equal(b.nodes.get("grader-model").value, "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017");
  assert.equal(b.nodes.get("grader-model").disabled, true);
  assert.equal(b.nodes.get("python-grader-note").hidden, false);
  b.state.run = {}; b.syncGraderChoice();
  assert.equal(b.nodes.get("grader-model").value, "Invented/Grader");
  assert.equal(b.nodes.get("python-grader-note").hidden, true);
});

test("live and saved counters show actual zero counts and HTTP resends separately", () => {
  const b = browser();
  const counts = {model_calls: 2, http_attempts: 3, python_calls: 0, python_failures: 0};
  b.state.jobs.set("invented-job", {id: "invented-job", python_metrics: counts}); b.renderJobs();
  assert.match(content(b.nodes.get("job-list")), /Solver model calls: 2 · HTTP attempts: 3 · Python runs: 0/);
  b.renderPythonSummary({solver_pipeline: "qwen_python", python_counts: counts, python_settings: {max_model_calls: 8, max_python_calls: 6}});
  assert.match(content(b.nodes.get("run-python-summary")), /Splitting, legacy formatting and grading calls are separate/);
  b.renderPythonSummary({}); assert.equal(b.nodes.get("run-python-summary").hidden, true);
  assert.match(b.pythonCountsLabel({}), /Solver model calls: —/);
});


test("DeepSeek Python sends its explicit model and keeps Standard choices", () => {
  const b = browser(); b.state.canPythonSolver = true; b.state.canDeepSeekPython = true;
  b.nodes.get("solver-model").value = "Invented/Saved";
  b.nodes.get("reasoning-effort").value = "high";
  const mode = b.nodes.get("solver-pipeline");
  mode.value = "deepseek_python"; mode.listeners.change();
  assert.deepEqual(plain(b.examRunPayload()), {
    exam_id: "invented-exam", model: "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017",
    reasoning_effort: null, solver_pipeline: "deepseek_python",
    python_settings: {max_model_calls: 8, max_python_calls: 6},
  });
  assert.equal(b.nodes.get("solver-model").disabled, true);
  assert.match(b.nodes.get("run-button").textContent, /DeepSeek/);
  mode.value = "qwen_python"; mode.listeners.change();
  assert.equal(b.nodes.get("solver-model").value, "SwissAI-Research/Qwen/Qwen3.8-27B");
  mode.value = ""; mode.listeners.change();
  assert.equal(b.nodes.get("solver-model").value, "Invented/Saved");
  assert.equal(b.nodes.get("reasoning-effort").value, "high");
});

test("DeepSeek Python stays disabled on Qwen-only servers", () => {
  const b = browser(); b.state.canPythonSolver = true;
  b.nodes.get("solver-pipeline").value = "deepseek_python";
  b.syncControls();
  assert.equal(b.nodes.get("deepseek-python-option").disabled, true);
  assert.equal(b.nodes.get("run-button").disabled, true);
  assert.throws(() => b.examRunPayload(), /updated local server/);
});

test("DeepSeek Python saved runs show truthful labels and keep fixed grading", () => {
  const b = browser();
  const run = {solver_pipeline: "deepseek_python", python_counts: {model_calls: 2, http_attempts: 2, python_calls: 1, python_failures: 0}};
  b.renderPythonSummary(run);
  assert.equal(b.nodes.get("run-python-summary").hidden, false);
  assert.match(content(b.nodes.get("run-python-summary")), /DeepSeek \+ Python/);
  b.state.run = run; b.syncAssessmentControls();
  assert.equal(b.nodes.get("grader-model").value, "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017");
  assert.equal(b.nodes.get("grader-model").disabled, true);
});
