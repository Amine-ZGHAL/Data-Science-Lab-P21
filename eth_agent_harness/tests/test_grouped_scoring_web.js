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
  const exports = "globalThis.testApp = {state, renderModelScore, renderAssessmentHistory, pointResolutionEligible, resolveAssessmentPoints};";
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

test("legacy assessment labels stay unchanged without optional grouped metadata", () => {
  const b = browser(); b.state.assessments = [saved({status: "complete", policy: "provided_points",
    points: 8, max_points: 10, percent: 80, total: 2})];
  b.renderModelScore(); b.renderAssessmentHistory();
  assert.match(content(b.nodes.get("model-score-summary")), /PROVISIONAL EXAM SCORE/);
  assert.match(content(b.nodes.get("model-score-summary")), /8 \/ 10 points · 2 questions/);
  assert.match(content(b.nodes.get("assessment-history")), /2 of 2 answers assessed/);
  assert.doesNotMatch(content(b.nodes.get("model-score-summary")), /estimated point allocation/);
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
