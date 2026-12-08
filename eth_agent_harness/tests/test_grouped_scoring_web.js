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
  const requests = []; let handler;
  const context = vm.createContext({
    document: {
      getElementById(id) { assert.ok(nodes.has(id), `Missing DOM control: ${id}`); return nodes.get(id); },
      querySelector() { return {content: "synthetic-token"}; },
      querySelectorAll() { return []; }, createElement() { return new Node(); },
    },
    window: {addEventListener() {}, location: {hash: ""}},
    fetch(url, options) {
      // Startup and job polling remain pending; no network or real inputs are used.
      if (!handler) return new Promise(() => {});
      requests.push({url, options}); return handler(url, options);
    },
    setTimeout() {}, clearTimeout() {}, URLSearchParams,
  });
  const exports = "globalThis.testApp = {state, renderModelScore, renderAssessmentHistory, pointResolutionEligible, resolveAssessmentPoints, applyRunSolutionSelection, syncAssessmentControls, startAssessment, assessmentMode, renderPrintedMarking, loadRunSolutionLibrary};";
  assert.ok(source.endsWith("})();\n"));
  vm.runInContext(source.slice(0, -6) + exports + "\n})();\n", context);
  const app = context.testApp;
  Object.assign(app.state, {loading: false, demoOnly: false,
    exam: {id: "invented-exam", available: true, runs: []},
    run: {id: "invented-run", status: "ok", answers: [{id: "invented-answer"}]},
    structured: {available: true}});
  return {...app, nodes, requests, fetchWith(value) { handler = value; }};
}

const grouped = {status: "complete", policy: "provided_points", points: 8, max_points: 10,
  percent: 80, total: 2, graded_count: 2, grouped_parent_count: 1, original_question_count: 5,
  scoring_basis: "grader_estimated", estimated_group_count: 1};
const saved = (exam_score = grouped, extra = {}) => ({id: "invented-assessment", status: "complete",
  model: "Invented/Grader", results: [], summary: {completed: 2, total: 2, failed: 0}, exam_score, ...extra});
function content(node) { return [node.textContent, ...node.children.map(content)].join(" "); }
function descendants(node) { return [node, ...node.children.flatMap(descendants)]; }

function gradingBrowser() {
  const b = browser();
  b.state.canAttachSolutionPages = true;
  b.state.materials = [{answer_id: "invented-answer", question: "", reference_solution: "", rubric: [], selected: true}];
  b.applyRunSolutionSelection({run_id: b.state.run.id, matching_official_pdf: "Invented_sol.pdf"});
  b.syncAssessmentControls();
  b.fetchWith(async () => ({ok: false, status: 400, json: async () => ({error: "Synthetic response"})}));
  return b;
}
function lastAssessmentRequest(b) {
  const request = b.requests.at(-1);
  assert.equal(request.url, "/api/exam-assess");
  return JSON.parse(request.options.body);
}

test("ordinary grading uses the matching PDF by default for either grade action, only after submission", async () => {
  for (const allAnswers of [true, false]) {
    const b = gradingBrowser();
    assert.equal(b.requests.length, 0);
    assert.equal(b.nodes.get("matching-solution-choice").hidden, false);
    assert.equal(b.nodes.get("use-matching-solution").checked, true);
    assert.equal(b.nodes.get("matching-solution-name").textContent, "Invented_sol.pdf");
    assert.match(b.assessmentMode(b.state.materials[0]), /matching official solution PDF/i);
    await b.startAssessment(allAnswers);
    assert.equal(lastAssessmentRequest(b).solution_pdf, true);
  }
});

test("ordinary grading respects opting out, entered reference text and manually assigned pages", async () => {
  const b = gradingBrowser();
  const choice = b.nodes.get("use-matching-solution");
  choice.checked = false; choice.listeners.change();
  await b.startAssessment();
  assert.equal(lastAssessmentRequest(b).solution_pdf, undefined);
  choice.checked = true; choice.listeners.change();
  b.state.materials[0].reference_solution = "Invented solution";
  b.syncAssessmentControls();
  assert.equal(choice.disabled, true);
  assert.equal(choice.checked, false);
  await b.startAssessment();
  const manual = lastAssessmentRequest(b);
  assert.equal(manual.solution_pdf, undefined);
  assert.equal(manual.materials[0].reference_solution, "Invented solution");
  b.state.materials[0].reference_solution = "";
  b.applyRunSolutionSelection({run_id: b.state.run.id, matching_official_pdf: "Invented_sol.pdf",
    groups: [{id: "problem", answer_ids: ["invented-answer"]}], assignments: [{answer_id: "invented-answer", pages: [1]}]});
  b.syncAssessmentControls();
  assert.equal(b.nodes.get("matching-solution-choice").hidden, true);
  assert.match(b.assessmentMode(b.state.materials[0]), /PDF solution/);
  await b.startAssessment();
  assert.equal(lastAssessmentRequest(b).solution_pdf, undefined);
});

test("custom answers and Python keep their existing grading request policy", async () => {
  const b = gradingBrowser();
  b.state.customAnswers = [{answer_id: "invented-answer", text: "Invented alternative", selected_option: "", selected: true}];
  await b.startAssessment(false, true);
  const custom = lastAssessmentRequest(b);
  assert.equal(custom.solution_pdf, undefined);
  assert.equal(custom.test_answers[0].text, "Invented alternative");
  b.state.run.solver_pipeline = "qwen_python";
  b.syncAssessmentControls();
  assert.equal(b.nodes.get("matching-solution-choice").hidden, true);
  await b.startAssessment();
  assert.equal(lastAssessmentRequest(b).solution_pdf, undefined);
});

test("changing the PDF folder refreshes matching without launching an assessment or discarding page drafts", async () => {
  const b = gradingBrowser();
  b.state.solutionPages.ranges = {problem: "3"};
  b.state.solutionPages.dirty = true;
  b.fetchWith(async (url) => ({ok: true, json: async () =>
    url === "/api/pdf-folder" ? {folder: "/synthetic/new", documents: []} : {run_id: b.state.run.id}}));
  await b.loadRunSolutionLibrary("/synthetic/new");
  assert.deepEqual(b.requests.map(({url}) => url), ["/api/pdf-folder", "/api/run-solution-pages/invented-run"]);
  assert.equal(b.state.solutionPages.ranges.problem, "3");
  assert.equal(b.state.solutionPages.dirty, true);
  assert.equal(b.nodes.get("matching-solution-choice").hidden, true);
});

test("printed mark details disclose both cached groups and fresh requests", () => {
  const b = browser();
  const reused = {batch_id: "p1", status: "read", reused: true, api_calls: 0};
  const fresh = {batch_id: "p2", status: "read", api_calls: 1};
  function marking(batches) { return content(b.renderPrintedMarking({printed_marking: {batches}})); }
  assert.match(marking([reused, fresh]), /Reused printed marking information for 1 of 2 problem groups/);
  assert.match(marking([reused, fresh]), /1 reading request ·/);
  assert.match(marking([reused, fresh]), /p1 · Reused/);
  assert.match(marking([reused]), /0 reading requests/);
  assert.doesNotMatch(marking([fresh]), /Reused printed marking information/);
});

test("individual exam and history display a partial percentage with explicit coverage", () => {
  const b = browser();
  const raw = {status: "incomplete", policy: "provided_points", total: 31, graded_count: 29,
    failed_count: 2, points: 47, max_points: 56, percent: null};
  b.state.assessments = [saved(raw, {report_score: {...raw, status: "complete", percent: 100 * 47 / 56,
    scoring_basis: "missing_answers_zero"}})];
  b.renderModelScore(); b.renderAssessmentHistory();
  for (const container of ["model-score-summary", "assessment-history"]) {
    const text = content(b.nodes.get(container));
    assert.match(text, /83\.93%/);
    assert.match(text, /29 \/ 31 parts graded/);
    assert.match(text, /2 unanswered.*zero/);
  }
  assert.equal(b.state.assessments[0].exam_score.percent, null);
});

test("saved grouped score displays estimates and distinguishes units from original parts", () => {
  const b = browser(); b.state.assessments = [saved()];
  b.renderModelScore(); b.renderAssessmentHistory();
  const score = content(b.nodes.get("model-score-summary"));
  assert.match(score, /Provisional score · estimated point allocation/);
  assert.match(score, /8 \/ 10 points · 2 grading units/);
  assert.match(score, /5 original answer parts/);
  assert.match(score, /estimates are not official marks/);
  const history = content(b.nodes.get("assessment-history"));
  assert.match(history, /2 of 2 grading units assessed/);
  assert.match(history, /Grading units graded sequentially/);
  assert.doesNotMatch(history, /2 of 2 answers assessed/);
});

test("estimated weights can show preserved binary verdicts during regrading without filling gaps", () => {
  const b = browser();
  const inventory = ["a", "b"].map(id => ({answer_id: id, question_id: "q" + id}));
  const original = saved({}, {id: "first", run_id: b.state.run.id, grading_context: {inventory},
    results: ["correct", "incorrect"].map((verdict, i) => ({
      question_id: inventory[i].answer_id, verdict, status: "needs_review", points: null
    }))});
  const group = {total_basis: "printed", total: 10, allocations: [
    {question_id: "qa", max_points: 6}, {question_id: "qb", max_points: 4}]};
  const child = saved({...grouped, status: "incomplete", percent: null}, {
    parent_id: "first", grouped_scoring: {groups: [group]}});
  b.state.assessments = [{...child, id: "retry", parent_id: child.id}, child, original];
  const render = () => { b.renderModelScore(); return content(b.nodes.get("model-score-summary")); };
  assert.match(render(), /Original grades · 6 \/ 10 \(60%\) · provisional/);
  assert.match(render(), /Incomplete/);
  original.results[1].verdict = "partially_correct";
  assert.doesNotMatch(render(), /Original grades/);
  original.results.pop();
  assert.doesNotMatch(render(), /Original grades/);
});

test("legacy assessment labels stay unchanged without optional grouped metadata", () => {
  const b = browser(); b.state.assessments = [saved({status: "complete", policy: "provided_points",
    points: 8, max_points: 10, percent: 80, total: 2})];
  b.renderModelScore(); b.renderAssessmentHistory();
  assert.match(content(b.nodes.get("model-score-summary")), /PROVISIONAL EXAM SCORE/);
  assert.match(content(b.nodes.get("model-score-summary")), /8 \/ 10 points · 2 questions/);
  assert.match(content(b.nodes.get("assessment-history")), /2 of 2 answers assessed/);
  assert.doesNotMatch(content(b.nodes.get("model-score-summary")), /estimated point allocation/);
});

test("graded answers with unresolved weights are distinguished from absent grades", () => {
  const b = browser();
  b.state.assessments = [saved({status: "incomplete", graded_count: 1, total: 2,
    items: [{status: "graded"}, {status: "points_unknown"}]})];
  b.renderModelScore();
  assert.match(content(b.nodes.get("model-score-summary")), /Point weights missing/);
  assert.doesNotMatch(content(b.nodes.get("model-score-summary")), /ungraded questions/);
  b.state.assessments = [{...saved({...grouped, status: "incomplete", percent: null}),
    status: "running", grouped_scoring: {groups: []}}];
  b.renderModelScore();
  assert.match(content(b.nodes.get("model-score-summary")), /Estimating points/);
});

test("estimated parent maxima are disclosed separately", () => {
  const b = browser(); b.state.assessments = [saved({...grouped, estimated_total_count: 1})];
  b.renderModelScore(); b.renderAssessmentHistory();
  assert.match(content(b.nodes.get("model-score-summary")), /1 parent maximum is also estimated/);
  assert.match(content(b.nodes.get("assessment-history")), /does not use entirely official weights/);
});

test("point resolution is opt-in and excludes running, conflicting, grouped or completed scores", () => {
  const b = browser(); const candidate = saved({status: "incomplete", conflict_count: 0});
  assert.equal(b.pointResolutionEligible(candidate), true);
  for (const assessment of [saved(), {...candidate, status: "running"}, {...candidate, kind: "test"},
    {...candidate, grouped_scoring: {policy: "invented-group-policy"}},
    saved({status: "incomplete", conflict_count: 1}), saved({status: "unavailable"})]) {
    assert.equal(b.pointResolutionEligible(assessment), false);
  }
  b.state.assessments = [candidate]; b.renderAssessmentHistory();
  const button = descendants(b.nodes.get("assessment-history")).find((node) => node.dataset.action === "resolve-points");
  assert.equal(button.textContent, "Resolve missing point allocations");
  assert.equal(b.requests.length, 0);
});

test("resolution submits only the saved assessment ID and tracks the resulting job", async () => {
  const b = browser(); const candidate = saved({status: "incomplete", conflict_count: 0});
  b.state.assessments = [candidate];
  b.fetchWith((url) => {
    if (url === "/api/assessment-point-resolution") return Promise.resolve({ok: true, json: async () => ({job_id: "invented-job"})});
    if (url === "/api/exam-assessments/invented-run") return Promise.resolve({ok: true, json: async () => ({assessments: [candidate], structured: {available: true}})});
    return new Promise(() => {});
  });
  await b.resolveAssessmentPoints(candidate.id);
  const request = b.requests.find(({url}) => url === "/api/assessment-point-resolution");
  assert.equal(request.options.method, "POST");
  assert.deepEqual(JSON.parse(request.options.body), {assessment_id: "invented-assessment"});
  assert.equal(b.state.jobs.get("invented-job").kind, "assessment");
  assert.equal(b.state.jobs.get("invented-job").run_id, "invented-run");
  await b.resolveAssessmentPoints(candidate.id);
  assert.equal(b.requests.filter(({url}) => url === "/api/assessment-point-resolution").length, 1);
});

test("resolution leaves an active solver alone", async () => {
  const b = browser(); const candidate = saved({status: "incomplete", conflict_count: 0});
  b.state.assessments = [candidate]; b.state.jobs.set("active-solver", {kind: "exam", run_id: "invented-run"});
  b.fetchWith(() => { assert.fail("Must not send a request while this run is solving"); });
  await b.resolveAssessmentPoints(candidate.id);
  assert.equal(b.requests.length, 0);
});
