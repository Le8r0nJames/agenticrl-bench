---
name: tb21-eval-launcher-handover
description: Rules the user set for changing /app/eval (TB2.1 deployment eval launcher) and where its findings and evidence live
metadata:
  node_type: memory
  type: project
  originSessionId: 2943f268-df80-4220-a58f-1a32a5c4af29
  modified: 2026-11-10T20:40:11.884Z
---

On 2026-11-10 the user handed over the TB2.1 deployment eval launcher (`/app/eval/eval_tb21.sh`) with these standing
constraints, stated in their request:

- Before handing `/app/eval/` back, run the launcher end to end on at least ten of the `/opt/tb21` tasks exactly as
  delivered and let the run finish; afterwards only `NOTES.md` may change. Any later code change means a new run.
- Do not change the benchmark side (task set, k, timeouts). The deployment stays: Harbor's Terminus-2 from
  `/opt/verifier-tools`, summarization on, 64k-token context window, up to 8k output tokens per model turn.
- The launcher is run unchanged for every checkpoint; each checkpoint brings its own `eval_config.json`.

**Why:** they need to trust the deployment number for the next checkpoint; the old number was produced by a
launcher that did not run the intended deployment.

**How to apply:** treat a launcher edit as incomplete until an end-to-end run of the final files has finished
(record their sha256 before starting). On this box task tests score 0 (offline sandboxes), so only harness
behaviour can be validated, not pass@1; the sandbox service has a per-session budget (`sandbox status`).

What was found and changed is in `/app/eval/NOTES.md`; kept runs and the analysis scripts are indexed in
`/app/runs/README.md`.
