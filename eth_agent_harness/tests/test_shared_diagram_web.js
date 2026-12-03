"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "../eth_harness/web/app.js"), "utf8");

class Node {
  constructor(tagName = "div") {
    this.tagName = tagName; this.textContent = ""; this.children = []; this.listeners = {};
    this.dataset = {}; this.hidden = false; this.disabled = false; this.value = "";
    this.classList = {add() {}, remove() {}, toggle() {}};
  }
  set innerHTML(_) { assert.fail("Descriptions must use plain text, not HTML"); }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  setAttribute() {}
  querySelectorAll() { return []; }
  querySelector() { return new Node("span"); }
}

function browser() {
  const nodes = new Map();
  const context = vm.createContext({
    document: {
      getElementById(id) { if (!nodes.has(id)) nodes.set(id, new Node()); return nodes.get(id); },
      querySelector() { return {content: "invented-ui-token"}; }, querySelectorAll() { return []; },
      createElement(tag) { return new Node(tag); },
      createTextNode(text) { const node = new Node("text"); node.textContent = text; return node; },
    },
    window: {addEventListener() {}, location: {hash: ""}},
    fetch() { return new Promise(() => {}); }, setTimeout() {}, clearTimeout() {}, URLSearchParams,
  });
  const exports = "globalThis.testApp = {numberedGroups, diagramContextOverview, attachedDiagramContext, renderMarkdownSubquestionResults};";
  assert.ok(source.endsWith("})();\n"));
  vm.runInContext(source.slice(0, -6) + exports + "\n})();\n", context);
  return {...context.testApp, nodes};
}
const content = (node) => [node.textContent, ...node.children.map(content)].join(" ");
const descendants = (node) => [node, ...node.children.flatMap(descendants)];
const description = {id: "figure_1", text: "> **Figure description:** An invented beam.\n> Load F points down.\n",
  start_line: 12, end_line: 13, source_pages: [2], parent_ids: ["md_1"]};
const question = {id: "md_1_q_1", parent_id: "md_1", problem: "1", subproblem: "1.1", markdown: "Invented beam task.",
  start_line: 4, end_line: 6, source_pages: [1], context: "Given F = 2.", depends_on: [],
  answer_labels: ["a", "b"], diagram_refs: ["figure_1"]};
const plan = () => ({policy: "markdown-numbered-groups-diagrams-v2", questions: [question],
  diagram_descriptions: [description], diagram_coverage: {status: "complete", unmapped_refs: [], ambiguous_refs: [], excluded_count: 0}});

test("shared and later description appears on each relevant question with its exact source", () => {
  const b = browser(), prepared = plan();
  prepared.questions.push({...question, id: "md_1_q_2", subproblem: "1.2", start_line: 7, end_line: 9});
  b.renderMarkdownSubquestionResults({execution_mode: "markdown_subquestions", subquestion_plan: prepared,
    markdown_results: prepared.questions.map((q) => ({question_id: q.id, status: "ok", answers: []}))}, true);
  const rendered = b.nodes.get("question-results");
  const sections = descendants(rendered).filter((node) => node.className === "attached-diagram-context");
  assert.equal(sections.length, 2);
  for (const section of sections) {
    assert.match(content(section), /Source lines 12–13 · Source pages 2/);
    assert.equal(descendants(section).find((node) => node.tagName === "pre").textContent, description.text);
  }
  assert.match(b.nodes.get("question-results-summary").textContent, /2 \/ 2 numbered subquestions answered/);
  assert.match(content(rendered), /Independent question; it does not receive earlier solver answers/);
  assert.match(content(rendered), /Parts sent together: a · b/);
});

test("duplicate references are shown once and unrelated descriptions are not attached", () => {
  const b = browser(), prepared = plan();
  prepared.diagram_descriptions.push({...description, id: "unused", text: "UNREFERENCED_INVENTED_DESCRIPTION"});
  const panel = b.attachedDiagramContext(prepared, {...question, diagram_refs: ["figure_1", "figure_1"]});
  assert.equal(descendants(panel).filter((node) => node.tagName === "pre").length, 1);
  assert.doesNotMatch(content(panel), /UNREFERENCED/);
});

test("unmapped and ambiguous descriptions remain inspectable before solving", () => {
  const b = browser(), prepared = plan();
  prepared.diagram_descriptions.push({...description, id: "figure_2", start_line: 15, end_line: 16, text: "Invented ambiguous diagram."});
  prepared.diagram_coverage = {status: "blocked", unmapped_refs: ["figure_1"], ambiguous_refs: ["figure_2"], excluded_count: 2};
  const panel = b.diagramContextOverview(prepared);
  assert.match(content(panel), /Solving has not started: diagram mappings need review/);
  assert.match(content(panel), /1 unmapped · 1 ambiguous/);
  assert.match(content(panel), /Unmapped description · figure_1/);
  assert.match(content(panel), /Ambiguous description · figure_2/);
  assert.match(content(panel), /2 solution descriptions were excluded from solver context/);
  assert.equal(descendants(panel).filter((node) => node.tagName === "pre").length, 2);
});

test("empty and missing references have explicit labels without falling back to every diagram", () => {
  const b = browser(), prepared = plan();
  assert.match(content(b.attachedDiagramContext(prepared, {...question, diagram_refs: []})), /No diagram descriptions are attached/);
  const panel = b.attachedDiagramContext(prepared, {...question, diagram_refs: ["missing"]});
  assert.match(content(panel), /missing from this saved plan/);
  assert.equal(descendants(panel).filter((node) => node.tagName === "pre").length, 0);
});

test("description markup remains literal text", () => {
  const b = browser(), prepared = plan();
  const literal = "> **Figure description:** <img src=x onerror=alert(1)> & exact whitespace\n>   x\n";
  prepared.diagram_descriptions[0] = {...description, text: literal};
  const panel = b.attachedDiagramContext(prepared, question);
  assert.equal(descendants(panel).find((node) => node.tagName === "pre").textContent, literal);
  assert.equal(descendants(panel).filter((node) => node.tagName === "img").length, 0);
});

test("legacy plans keep existing grouping and no inferred description context", () => {
  const b = browser(), legacy = {...plan(), policy: "markdown-numbered-groups-v1"};
  assert.equal(b.numberedGroups({subquestion_plan: legacy}), true);
  assert.equal(b.numberedGroups({subquestion_plan: plan()}), true);
  assert.equal(b.numberedGroups({subquestion_plan: {policy: "markdown-subquestions-v1"}}), false);
  assert.equal(b.diagramContextOverview(legacy), null);
  assert.equal(b.attachedDiagramContext(legacy, question), null);
});

test("v3 solution exclusions are informational while uncertain boundaries stop solving", () => {
  const b = browser(), prepared = {...plan(), policy: "markdown-numbered-groups-diagrams-v3",
    source_selection: {status: "complete", excluded_ranges: [{start_line: 20, end_line: 25}], review_ranges: []}};
  assert.equal(b.numberedGroups({subquestion_plan: prepared}), true);
  let panel = b.diagramContextOverview(prepared);
  assert.match(content(panel), /1 identified solution region was excluded, including its text and linked images/);
  assert.doesNotMatch(content(panel), /Solving has not started/);
  assert.equal(descendants(b.attachedDiagramContext(prepared, question)).filter((node) => node.tagName === "pre").length, 1);
  prepared.source_selection.status = "blocked";
  prepared.source_selection.review_ranges = [{start_line: 30, end_line: 35}];
  panel = b.diagramContextOverview(prepared);
  assert.match(content(panel), /question and solution boundaries need review/);
  assert.doesNotMatch(content(panel), /Repair the linked image/);
});

test("v4 shows inheritance, evidence for a restriction, and nonblocking outside ranges", () => {
  const b = browser(), prepared = {...plan(), policy: "markdown-numbered-groups-diagrams-v4",
    source_selection: {status: "complete", excluded_ranges: []},
    figure_exceptions: [{figure_line: 12, parent_id: "md_1", subproblems: ["1.1"], evidence_line: 11}]};
  prepared.questions.push({...question, id: "md_1_q_2", subproblem: "1.2", diagram_refs: []});
  prepared.diagram_coverage.outside_refs = ["diagram_31_34"];
  assert.equal(b.numberedGroups({subquestion_plan: prepared}), true);
  const overview = content(b.diagramContextOverview(prepared));
  assert.match(overview, /shared context that applies to that problem/);
  assert.match(overview, /without numbered subquestions stays together/);
  assert.match(overview, /Figure line 12 · Parent 1 · Only 1\.1 · Evidence line 11/);
  assert.match(overview, /diagram_31_34 · Source lines 31–34/);
  assert.doesNotMatch(overview, /Solving has not started/);
  assert.match(content(b.attachedDiagramContext(prepared, question)), /Inherited figure · figure_1/);
  assert.doesNotMatch(content(b.attachedDiagramContext(prepared, prepared.questions[1])), /figure_1/);
  prepared.source_selection.status = "blocked";
  assert.match(content(b.diagramContextOverview(prepared)), /question and solution boundaries need review/);
});
