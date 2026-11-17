# Workspace rules

- Never read, display or inspect `.env` files. Do not load credentials while
  developing or testing. Only an explicitly requested live app action may use
  the app's existing local credential loader.
- Do not open or inspect PDF extractor exams or output files. Do not scan those
  directories. Keep real exam content, solutions and results out of tools/chat.
- Use the repository's shared uv environment and lockfile. Run Python
  with `uv run --locked --no-env-file`; do not activate component-specific venvs.
- App code is in `eth_agent_harness/`; its AGENTS.md adds data safeguards.
  Standard and user-authorized Python solving are active. The old calculator
  `--mode harness` prototype remains disabled; preserve saved-run compatibility.
- Test with synthetic fixtures only. Never run the extractor against real exams
  or send live API requests as part of migration or environment verification.
