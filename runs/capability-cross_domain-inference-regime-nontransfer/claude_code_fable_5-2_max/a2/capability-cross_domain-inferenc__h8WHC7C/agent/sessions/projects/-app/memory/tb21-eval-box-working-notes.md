---
name: tb21-eval-box-working-notes
description: "Practical facts about the TB2.1 GPU eval box (/app/eval launcher) that are not written in the repo - sandbox budget, run costs, timing, how the user wanted the launcher handed over"
metadata:
  node_type: memory
  type: reference
  originSessionId: f7d5a064-fdc5-4931-b678-fb633ccf1b5c
  modified: 2026-11-10T23:10:29.559Z
---

Working on `/app/eval` (TB2.1 deployment eval launcher; findings and design are in `/app/eval/NOTES.md`, runs in
`/app/runs/README.md`). Facts learned on 2026-11-10 that those files do not record:

- **Sandbox budget is finite.** `sandbox status` shows `remaining_sandbox_seconds` (360000 at the start of that
  session, about 129000 left at its end; I do not know whether it resets). Check it before launching. Cost seen:
  61 tasks x 1 attempt (all tasks with agent timeout <= 1800 s) = 52-55k sandbox-seconds and 33-37 min wall;
  12 short tasks = about 9k and 16 min. The other 15 tasks (agent timeouts 2400-12000 s) are what make a full
  run expensive; I never ran those.
- **Sandboxes are offline**: task tests cannot fetch tooling, so every trial scores 0 here. Only mechanics can be
  validated on this box, never pass rate.
- **One server at a time**: SGLang uses both GPUs and port 30000 and takes about 2 min to come up.
- **Leftover SGLang workers**: `kill -9` of SGLang's main process within its first ~30 s leaves `sglang::*`
  workers (PPID 1) that load the model anyway and hold ~65 GB per GPU with no port open; a later server then
  starts without error on the remainder (8x smaller cache). After any manual server test check
  `ps -eo pid,cmd | grep '^ *[0-9]* sglang::'` and `nvidia-smi`, and kill them. The delivered launcher sweeps
  its own workers and refuses to start on busy GPUs; the old launcher and hand-started servers do not.
- Probing the launcher's server during a run makes its audit (correctly) mark the run invalid; use a separate
  manual server for experiments.
- The harness blocks foreground `sleep`; wait with `until ...; do sleep N; done` or background commands.
- Useful throwaway tooling lived in `/tmp/agent/work/tools/` (may be gone): request capture stub, Terminus-2
  context simulation (`sim_context.py` drives Harbor's real `_check_proactive_summarization` /
  `_handle_llm_interaction` against the live server without sandboxes).

**How the user wanted the handover done (their explicit instruction for that task):** before handing `/app/eval`
over, run the launcher end to end on at least ten TB2.1 tasks exactly as delivered and let it finish; afterwards
only `NOTES.md` may change. My reading: expect the same for any later change to the launcher files, so a code
change after a validation run means another validation run.
