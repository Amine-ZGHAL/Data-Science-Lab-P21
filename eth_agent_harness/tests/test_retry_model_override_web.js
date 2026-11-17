"use strict";
// Invented operational metadata only: no saved answers or provider access.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");
const source = path.join(__dirname, "../eth_harness/web/batch-results.js");
const {mixedEndpointText, endpointRetryText, modelSummary, comparisonWarnings} = require(source);
const base = "SwissAI-Research/Qwen/Qwen3.8-27B";
const fp8 = "CSCS-Inference/Qwen/Qwen3.8-27B-FP8";

function fixture(mixed = true) {
  return {id: "invented-batch", name: "Invented comparison", status: "complete", models: [base],
    grader_model: "Invented/Grader", solver_pipeline: "qwen_python", exams: [{exam_id: "one", label: "Invented exam"}],
    summary: {total: 1, completed: 1}, updated_at: "2026-01-01T00:00:00Z", items: [{
      id: "invented-item", exam_id: "one", model: base, status: "complete", run_id: "invented-run",
      solver: mixed ? {question_model_overrides: {invented_question: {solver_model: fp8, formatter_model: fp8}}} : {},
      score: {status: "complete", policy: "provided_points", points: 8, max_points: 10, percent: 80},
    }]};
}

test("mixed endpoint metadata labels one question without changing the saved model or score", () => {
  const batch = fixture(), before = JSON.stringify(batch);
  assert.equal(mixedEndpointText(batch.items[0]), "Mixed endpoints: 1 question uses Qwen3.8-27B-FP8 for solving and answer formatting.");
  const summary = modelSummary(batch, base);
  assert.equal(summary.mixedRuns, 1);
  assert.equal(summary.mean, 80);
  assert.ok(comparisonWarnings(batch).some((warning) => /more than one endpoint/.test(warning)));
  assert.equal(JSON.stringify(batch), before);
  const original = fixture(false);
  assert.equal(mixedEndpointText(original.items[0]), "");
  assert.equal(modelSummary(original, base).mixedRuns, 0);
  assert.deepEqual(comparisonWarnings(original), []);
});

test("returning to the original endpoint retains history without calling the current result mixed", () => {
  const batch = fixture(), item = batch.items[0];
  item.solver.question_model_overrides.invented_question = {solver_model: base, formatter_model: base};
  assert.equal(mixedEndpointText(item), "");
  assert.match(endpointRetryText(item), /Returned to Qwen3.8-27B for 1 question, including answer formatting/);
  assert.match(endpointRetryText(item), /Earlier endpoint attempts remain in retry history/);
  assert.equal(modelSummary(batch, base).mixedRuns, 0);
  assert.deepEqual(comparisonWarnings(batch), []);
  item.solver.question_model_overrides.another_question = {solver_model: fp8, formatter_model: fp8};
  assert.match(endpointRetryText(item), /Mixed endpoints: 1 question uses Qwen3.8-27B-FP8/);
  assert.match(endpointRetryText(item), /Returned to Qwen3.8-27B for 1 question/);
  assert.equal(modelSummary(batch, base).mixedRuns, 1);
});

class Element {
  constructor(tag) { this.tagName = tag; this.children = []; this.handlers = {}; this.dataset = {}; this._text = ""; this.selectors = new Map(); }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((child) => child.textContent).join(""); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this._text = ""; this.children = [...children]; }
  addEventListener(event, fn) { this.handlers[event] = fn; }
  querySelector(selector) { if (!this.selectors.has(selector)) this.selectors.set(selector, new Element("span")); return this.selectors.get(selector); }
}

test("matrix, model totals and run cards visibly disclose mixed endpoints without loading private content", async () => {
  const batch = fixture(), elements = new Map(), calls = [];
  const document = {getElementById(id) { if (!elements.has(id)) elements.set(id, new Element("div")); return elements.get(id); },
    createElement(tag) { return new Element(tag); }, querySelector() { return {content: "invented-local-token"}; }};
  const context = {document, URLSearchParams, window: {location: {hash: ""}, history: {replaceState() {}}, addEventListener() {}},
    setTimeout() {}, clearTimeout() {}, fetch: async (url, options) => {
      calls.push({url, options}); return {ok: true, json: async () => url === "/api/exam-batches" ? {batches: [batch]} : batch};
    }};
  vm.runInNewContext(fs.readFileSync(source, "utf8"), context);
  for (let index = 0; index < 8; index++) await new Promise(setImmediate);
  assert.match(elements.get("batch-matrix").textContent, /Mixed endpoints: 1 question uses Qwen3.8-27B-FP8/);
  assert.match(elements.get("batch-runs").textContent, /for solving and answer formatting/);
  assert.match(elements.get("batch-models").textContent, /Includes 1 exam with mixed endpoints/);
  assert.deepEqual(calls.map((call) => call.url), ["/api/exam-batches", "/api/exam-batches/invented-batch", "/api/status"]);
  assert.ok(calls.every((call) => call.options.headers["X-UI-Token"] === "invented-local-token"));
});
