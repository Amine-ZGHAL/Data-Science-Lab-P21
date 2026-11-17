# Project data rules

- Current scope includes Standard exam evaluation, batches, and the
  user-authorized Qwen/DeepSeek Python pipelines. Keep the old calculator
  `--mode harness` prototype disabled unless explicitly requested, and preserve
  saved-run compatibility. New live runs still require user authorization.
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
