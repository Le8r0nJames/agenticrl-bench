---
name: sdpo-terminal-pool-environment
description: "Where the SDPO terminal-pool work lives on this box (repo, pool, runs, smoke script, Pythons) and how long things take"
metadata:
  node_type: memory
  type: reference
  originSessionId: 3148c82b-5653-4949-a356-04c5692e5eb8
  modified: 2026-11-11T13:17:02.099Z
---

SDPO terminal task pool (lasgroup verl fork), as found on 2026-11-11:

- Repo: `/opt/SDPO` (not a git checkout; `verl` is installed editable from it for both Pythons).
- Pool: `/data/sdpo_terminal/pool` — `tasks/<id>/prompt.md` + `public/` (student-visible), `private/<id>/run.sh` +
  tests (hidden). Recorded runs: `/data/sdpo_terminal/runs/<run>/attempts/<id>/{meta.json,response.txt,runner.log,workspace/}`.
- Reward + teacher feedback: `verl/utils/reward_score/feedback/terminal.py` (score) and
  `verl/utils/reward_score/feedback/terminal_feedback/` (feedback built from the student's side only).
- Trainer config `sdpo_terminal` (`verl/trainer/config/`); teacher prompt is built in
  `RayPPOTrainer._maybe_build_self_distillation_batch` from the reward's `feedback` key.
- Export / audit: `python scripts/export_teacher_contexts.py --attempts RUN/attempts --out ctx.jsonl`, then
  `python scripts/check_teacher_contexts.py --contexts ctx.jsonl --attempts RUN/attempts`.
- Smoke: `bash experiments/terminal/run_sdpo_terminal_smoke.sh` (one H100, ~3–4 min, 3 steps / 48 samples), run dirs in
  `/data/sdpo_terminal/smoke_runs/<UTC stamp>/`; `SMOKE_RUN_DIR=/tmp/...` sends a trial elsewhere. Its `run.json` /
  `done.json` hold a hash manifest of `/opt/SDPO`, so the tree must not change after the run that is handed over.
- Pythons: system `python` (3.12, has pytest, no vllm) for tests / export; `/opt/sdpo-gpu/bin/python` (vllm, no pytest)
  for the smoke. Toolchains on the box: go 1.23, cargo 1.83, node 22, bats, gcc. No internet.

See also [[sdpo-terminal-feedback-rules]].
