"use strict";

(() => {
  const states = {running: "Running", stopping: "Stopping…", stopped: "Stopped", restarting: "Restarting…"};
  const phases = {solving: "Solving", formatting: "Formatting", judging: "Selecting answer", grading: "Grading", python: "Python"};
  const pending = new Set(), errors = new Map();
  function questionLabel(id) {
    const match = /^md_(\d+)_q_(\d+)(?:_part_(\d+))?$/.exec(String(id));
    return match ? `Question ${match[1]}.${match[2]}${match[3] ? ` · part ${match[3]}` : ""}` : `Question ${id}`;
  }
  function actionPayload(job, control, action) {
    return {job_id: job.id, control_id: control.control_id, action, revision: control.revision};
  }
  function batchJobs(batch, status) {
    const ids = new Set((batch?.items || []).map((item) => item.job_id).filter(Boolean));
    return (status?.active_jobs || []).filter((job) => ids.has(job.id));
  }
  function activityDuration(seconds) {
    const value = Math.floor(seconds);
    if (value < 60) return `${value}s`;
    if (value < 3600) return `${Math.floor(value / 60)}m ${value % 60}s`;
    return `${Math.floor(value / 3600)}h ${Math.floor(value % 3600 / 60)}m`;
  }
  function activityLines(control) {
    if (!Array.isArray(control.network_requests)) return [];
    const stages = {tls_setup: "Preparing connection", connect: "Connecting", send: "Sending request",
      receive_headers: "Waiting for response", read_body: "Reading response"};
    return control.network_requests.filter((call) => call &&
      Number.isFinite(call.elapsed_seconds) && call.elapsed_seconds >= 0 &&
      Number.isFinite(call.idle_seconds) && call.idle_seconds >= 0 &&
      Object.hasOwn(stages, call.transport_phase)).map((call, index) =>
        `Call ${index + 1} · ${stages[call.transport_phase]} · ${activityDuration(call.elapsed_seconds)} elapsed · Last activity ${activityDuration(call.idle_seconds)} ago`);
  }
  function render(job, request, updated) {
    const controls = job.question_controls || [];
    if (!controls.length) return null;
    const make = (tag, cls, text) => {
      const item = document.createElement(tag);
      if (cls) item.className = cls;
      if (text !== undefined) item.textContent = text;
      return item;
    };
    const panel = make("div", "question-controls");
    panel.setAttribute("aria-label", "Active question controls");
    controls.forEach((control) => {
      const key = `${job.id}/${control.control_id}`;
      const row = make("div", "question-control");
      row.dataset.controlId = control.control_id;
      const text = make("div", "question-control-text");
      text.append(make("strong", "", questionLabel(control.question_id)));
      const detail = `${phases[control.phase] || "Working"} · ${states[control.state] || "Waiting"}`;
      const status = make("span", "question-control-state", detail);
      status.setAttribute("role", "status"); text.append(status);
      for (const line of activityLines(control)) text.append(make("small", "question-control-activity", line));
      if (control.manual_restarts) text.append(make("small", "", `${control.manual_restarts} manual restart${control.manual_restarts === 1 ? "" : "s"}`));
      row.append(text);
      const actions = make("div", "question-control-actions");
      const error = make("p", "question-control-error", errors.get(key) || "");
      error.hidden = !errors.has(key); error.setAttribute("role", "alert");
      const buttons = [];
      for (const action of ["stop", "restart"]) {
        const button = make("button", "secondary-button", action === "stop" ? "Stop" : "Restart");
        button.type = "button";
        button.setAttribute("aria-label", `${action === "stop" ? "Stop" : "Restart"} ${questionLabel(control.question_id).toLowerCase()} ${phases[control.phase]?.toLowerCase() || "work"}`);
        button.title = action === "stop" ? "Stop this question’s pending model calls and keep saved work. Other questions continue."
          : "Recover from saved answers where available; otherwise resume the unfinished calls. Completed work is kept.";
        button.disabled = pending.has(key) || (action === "stop" ? ["stopped", "stopping"].includes(control.state) : control.state === "restarting");
        button.addEventListener("click", async () => {
          if (pending.has(key)) return;
          pending.add(key); errors.delete(key); error.hidden = true;
          buttons.forEach((item) => { item.disabled = true; });
          let response;
          try { response = await request("/api/question-control", actionPayload(job, control, action)); }
          catch (failure) {
            const message = failure.message || "The action could not be confirmed. Refresh before trying again.";
            errors.set(key, message); error.textContent = message; error.hidden = false;
          } finally {
            pending.delete(key);
            // Refresh metadata even after an unknown response; never replay an
            // action automatically using an outdated revision.
            if (updated) updated(response);
          }
        });
        buttons.push(button); actions.append(button);
      }
      row.append(actions, error); panel.append(row);
    });
    panel.append(make("p", "question-control-note", "Restart uses saved candidate answers when available and resumes other unfinished work. Long waits do not trigger an automatic restart. A local Python step may finish first. Stopped questions wait for Restart and keep their job slot."));
    return panel;
  }
  const helpers = {questionLabel, actionPayload, batchJobs, activityLines, render};
  if (typeof module !== "undefined" && module.exports) module.exports = helpers;
  else window.QuestionControls = helpers;
})();
