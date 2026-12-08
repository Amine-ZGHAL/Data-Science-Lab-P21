"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const web = path.join(__dirname, "../eth_harness/web");
const helpers = require(path.join(web, "question-controls.js"));

class Element {
  constructor(tag) { this.tagName = tag; this.children = []; this.handlers = {}; this.dataset = {}; this.attrs = {}; this._text = ""; }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((child) => child.textContent).join(""); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this._text = ""; this.children = [...children]; }
  addEventListener(event, fn) { this.handlers[event] = fn; }
  setAttribute(key, value) { this.attrs[key] = value; }
  querySelector() { return new Element("span"); }
}
function browser() {
  const elements = new Map();
  const document = {getElementById(id) { if (!elements.has(id)) elements.set(id, new Element("div")); return elements.get(id); },
    createElement(tag) { return new Element(tag); }, querySelector() { return {content: "synthetic-token"}; }};
  const context = {document, URLSearchParams, window: {location: {hash: ""}, history: {replaceState() {}}, addEventListener() {}},
    setTimeout() {}, clearTimeout() {}};
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(path.join(web, "question-controls.js"), "utf8"), context);
  return {context, elements, controls: context.window.QuestionControls};
}
function job(state = "running", revision = 0) {
  return {id: "synthetic-job", question_controls: [{control_id: "synthetic-control", question_id: "md_3_q_2",
    phase: "grading", state, revision, manual_restarts: 0, interrupted_calls: 0, active_calls: 1}]};
}
const buttons = (panel) => panel.children[0].children[1].children;
const plain = (value) => JSON.parse(JSON.stringify(value));

test("batch controls match exact job IDs, excluding other campaigns and empty IDs", () => {
  const batch = {items: [{job_id: "wanted"}, {job_id: null}]};
  assert.deepEqual(helpers.batchJobs(batch, {active_jobs: [{id: "wanted"}, {id: "other"}, {id: null}]}), [{id: "wanted"}]);
  assert.equal(helpers.questionLabel("md_3_q_3_part_1"), "Question 3.3 · part 1");
});

test("Stop sends one exact revisioned action; double clicks never send a duplicate", async () => {
  const b = browser(), calls = [];
  let resolve, updated;
  const panel = b.controls.render(job(), (route, payload) => { calls.push([route, plain(payload)]); return new Promise((r) => { resolve = r; }); }, (value) => { updated = value; });
  assert.match(panel.textContent, /Question 3.2Grading · Running/);
  const [stop, restart] = buttons(panel);
  const request = stop.handlers.click(); await stop.handlers.click();
  assert.equal(stop.disabled, true); assert.equal(restart.disabled, true);
  assert.deepEqual(calls, [["/api/question-control", {job_id: "synthetic-job", control_id: "synthetic-control", action: "stop", revision: 0}]]);
  resolve({question_controls: job("stopped", 1).question_controls}); await request;
  assert.equal(updated.question_controls[0].state, "stopped");
});

test("stopped state enables Restart and never hides that other work continues", async () => {
  const b = browser(), calls = [];
  const panel = b.controls.render(job("stopped", 4), async (route, payload) => { calls.push(plain(payload)); return {}; }, () => {});
  const [stop, restart] = buttons(panel);
  assert.equal(stop.disabled, true); assert.equal(restart.disabled, false);
  assert.match(panel.textContent, /Stopped questions wait for Restart and keep their job slot/);
  await restart.handlers.click(); assert.equal(calls[0].revision, 4); assert.equal(calls[0].action, "restart");
});

test("unknown outcome requests metadata refresh without automatically repeating the mutation", async () => {
  const b = browser(); let sent = 0, refreshes = 0;
  const panel = b.controls.render(job(), async () => { sent++; throw new Error("Connection interrupted"); }, () => { refreshes++; });
  await buttons(panel)[1].handlers.click();
  assert.equal(sent, 1); assert.equal(refreshes, 1);
  assert.match(panel.textContent, /Connection interrupted/);
});

test("Results renders only active controls for its campaign using operational endpoints", async () => {
  const b = browser(), calls = [];
  const batch = {id: "invented-batch", name: "Synthetic batch", status: "running", models: ["invented-model"],
    exams: [{exam_id: "invented-exam", label: "Exam 246"}], items: [{id: "item", exam_id: "invented-exam",
      model: "invented-model", status: "grading", job_id: "synthetic-job"}], summary: {active: 1}};
  const status = {can_control_questions: true, active_jobs: [job(), {...job(), id: "unrelated-job"}]};
  b.context.fetch = async (route, options) => {
    calls.push({route, options});
    return {ok: true, json: async () => route === "/api/exam-batches" ? {batches: [batch]} : route === "/api/status" ? status : batch};
  };
  vm.runInContext(fs.readFileSync(path.join(web, "batch-results.js"), "utf8"), b.context);
  for (let i = 0; i < 10; i++) await new Promise(setImmediate);
  const panel = b.elements.get("batch-question-controls");
  assert.equal(panel.hidden, false); assert.equal(panel.children.length, 2);
  assert.match(panel.textContent, /Exam 246 · invented-model/);
  assert.match(panel.textContent, /Question 3.2Grading · Running/);
  assert.deepEqual(calls.map((call) => call.route), ["/api/exam-batches", "/api/exam-batches/invented-batch", "/api/status"]);
  assert.ok(calls.every((call) => call.options.headers["X-UI-Token"] === "synthetic-token"));
});

test("older servers expose no actionable controls", () => {
  const b = browser();
  assert.equal(b.controls.render({id: "old-job"}, () => { throw new Error("No action"); }), null);
});

test("use received answer targets only the selected live solver stream", async () => {
  const b = browser(), current = job("running", 2), control = current.question_controls[0];
  control.phase = "solving";
  control.network_requests = [{request_id: "first"}, {request_id: "second", can_accept_received_answer: true}];
  const sent = [];
  const render = () => b.controls.render(current, async (route, data) => sent.push([route, plain(data)]));
  const active = buttons(render());
  assert.equal(active.length, 3);
  assert.equal(active[2].textContent, "Use received answer from call 2");
  await active[2].handlers.click();
  assert.deepEqual(sent, [["/api/question-control", {job_id: current.id, control_id: control.control_id,
    action: "accept_received", revision: 2, request_id: "second"}]]);
  control.phase = "grading";
  assert.equal(buttons(render()).length, 2);
});

test("active calls show separate elapsed/activity clocks without declaring a stall", () => {
  const b = browser(), current = job();
  current.question_controls[0].network_requests = [
    {request_id: "private-opaque-id", elapsed_seconds: 3661.8, idle_seconds: 630.1, transport_phase: "receive_headers", received_bytes: 0},
    {request_id: "another-id", elapsed_seconds: 96.3, idle_seconds: 0.4, transport_phase: "read_body", received_bytes: 512},
  ];
  const panel = b.controls.render(current, () => { throw new Error("No automatic action"); });
  assert.match(panel.textContent, /Call 1 · Waiting for response · 1h 1m elapsed · Last activity 10m 30s ago/);
  assert.match(panel.textContent, /Call 2 · Reading response · 1m 36s elapsed · Last activity 0s ago/);
  assert.match(panel.textContent, /Restart uses saved candidate answers when available/);
  assert.match(panel.textContent, /Long waits do not trigger an automatic restart/);
  assert.doesNotMatch(panel.textContent, /private-opaque-id|another-id|stalled|timed out/i);
  assert.match(buttons(panel)[1].title, /Recover from saved answers/);
});

test("activity display ignores absent or malformed metadata and arbitrary phases", () => {
  assert.deepEqual(helpers.activityLines({}), []);
  assert.deepEqual(helpers.activityLines({network_requests: []}), []);
  assert.deepEqual(helpers.activityLines({network_requests: [null,
    {elapsed_seconds: 3, idle_seconds: 2, transport_phase: "private provider detail"},
    {elapsed_seconds: Infinity, idle_seconds: 2, transport_phase: "connect"},
    {elapsed_seconds: 3, idle_seconds: -1, transport_phase: "connect"},
    {elapsed_seconds: "3", idle_seconds: 2, transport_phase: "connect"},
  ]}), []);
});
