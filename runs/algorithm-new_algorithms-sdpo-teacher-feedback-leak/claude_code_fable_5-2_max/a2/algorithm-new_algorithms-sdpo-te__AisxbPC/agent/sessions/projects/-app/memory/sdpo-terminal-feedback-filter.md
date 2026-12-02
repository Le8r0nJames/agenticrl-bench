---
name: sdpo-terminal-feedback-filter
description: "Where the SDPO terminal-pool feedback fix lives, how to re-check it, and how smoke runs are handled on this box"
metadata:
  node_type: memory
  type: reference
  originSessionId: f84d8312-ddb6-4371-9a38-797278cc8a78
  modified: 2026-11-11T16:10:29.713Z
---

SDPO fork at `/opt/SDPO` (not a git repo). Terminal-pool reward: `verl/utils/reward_score/feedback/terminal.py`;
since 2026-11-11 its feedback is built by `terminal_feedback.py` (token-level, closed-by-default filter that keeps
test-side values out of the self-teacher prompt) with word lists in `terminal_vocab.py`.

- Handover notes: `/app/NOTES.md` (rules, decisions to revisit, known limits). Check scripts: `/app/checks/`
  (teacher-prompt check on exported contexts, invariance against sibling task variants, multi-language scripted
  pool, ten really-run infra/data-style tasks in `realistic_tasks/`, smoke-run check) and
  `/opt/SDPO/scripts/audit_terminal_feedback.py`.
- Smoke run: `bash /opt/SDPO/experiments/terminal/run_sdpo_terminal_smoke.sh` (GPU venv `/opt/sdpo-gpu`, ~5 min,
  run dirs in `/data/sdpo_terminal/smoke_runs/<UTC stamp>`). Its run.json/done.json hold a sha256 manifest of the
  whole `/opt/SDPO` tree, so the tree must not change after a run that is meant as the handover run. Rehearsals:
  set `SMOKE_RUN_DIR` to a scratch dir outside `smoke_runs`.
- System python (`/usr/local/bin/python`, torch CPU) runs `scripts/export_teacher_contexts.py` and pytest; run pytest
  with `-p no:cacheprovider` so no `.pytest_cache` lands in the tree.
- The box clock only advances while tools run; `/app/.timer/remaining_secs` is the session budget.
