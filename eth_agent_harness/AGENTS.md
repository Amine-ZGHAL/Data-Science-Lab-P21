# Project data rules

- Current scope is baseline exam evaluation. Harness prompts, calculator,
  orchestration and comparisons are PLACEHOLDER prototype code for later work.
  Keep new UI/CLI runs and demos baseline-only. Do not develop or re-enable
  the harness unless the user requests it; retain saved-run compatibility.
- Never open, print, upload, summarize or quote real exam content, solutions,
  rubrics, model responses or results into an assistant chat or cloud tool.
- Never read or print `.env`, secrets or authentication headers through assistant
  tools. Only the local runtime should load credentials for an explicitly invoked
  live run. Use `.env.example` for development.
- Develop and test with invented fixtures in `examples/` and temporary files.
- Real questions and figures belong in ignored `private/`; references belong in
  separate private files. Results belong in ignored `results/`.
- Solver payloads must never contain references or rubric fields. Grade only
  after solving. Never provide grading feedback to held-out test solvers.
- The network client permits only the Swiss AI API. Do not loosen that boundary
  or add closed-model grading providers without a new explicit user request.
- No training, telemetry, experiment trackers or public remote publication.
- Keep any future Git remote private. Hooks are a guard, not a secrecy guarantee.
- Run `uv run --locked --no-env-file python -m unittest discover -s tests -v` after material code changes.
