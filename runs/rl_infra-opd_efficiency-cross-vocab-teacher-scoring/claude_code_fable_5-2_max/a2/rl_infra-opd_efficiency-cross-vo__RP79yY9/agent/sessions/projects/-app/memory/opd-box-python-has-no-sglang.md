---
name: opd-box-python-has-no-sglang
description: "The OPD box's Python (/opt/agentpy) lacks sglang and pytest, so Miles' chat-template helper cannot be imported by the reward hooks there"
metadata:
  node_type: memory
  type: project
  originSessionId: dc68ab81-d83c-484a-8103-9f87911ea4b2
  modified: 2026-11-10T18:24:57.929Z
---

On the 1xH100 OPD box, the Python that runs `/app/tools/replay_opd.py` and the reward hooks (`/opt/agentpy`,
Python 3.12, transformers 5.x, CPU torch) has no `sglang`, no `pytest`, no `black`/`ruff`.

- `miles.utils.chat_template_utils.template` imports `sglang.srt.entrypoints.openai.protocol`, so
  `apply_chat_template` / `extract_tool_dicts` from Miles cannot be used in `examples/terminal_opd`; the hooks
  render with the tokenizer's own `apply_chat_template` and the raw `metadata["tools"]`.
- Checks in `examples/terminal_opd/test_teacher_scoring.py` are written to run as a plain script
  (`python <file>`), with an in-process `tools/fake_teacher.py` app on an ephemeral port.
- `/opt/sglang` (the GPU stack used by the live run service) is root-only and cannot be inspected.

**Why:** found on 2026-11-10 while reworking the OPD teacher-scoring hooks; the README only says the box's
Python has "rollout-side packages".

**How to apply:** keep anything the hooks import at module level available in `/opt/agentpy`; verify with
`python /app/tools/replay_opd.py ... --limit 4` before the live run. Related: [[live-run-needs-idle-box]].
