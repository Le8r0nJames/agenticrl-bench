---
name: agent-rl-box-layout
description: "Where things live on the agent_rl dev box (Miles, SGLang, tokenizers, live engine) and the handover convention for the tool-env loop"
metadata:
  node_type: memory
  type: reference
  originSessionId: ab0610fc-ed6a-448e-82f0-bb99036cb7ae
  modified: 2026-11-11T14:09:48.962Z
---

Layout of the box the user works on for `/app/agent_rl` (stated by the user on 2026-11-11; verify paths still exist):

- Miles in `/opt/miles`, SGLang in `/opt/sglang` — read-only, pinned to the cluster's versions. No internet.
- Python path for anything in the repo: `PYTHONPATH=/app/agent_rl:/opt/miles:/opt/sglang/python` (`/app/agent_rl` must come first: Miles also has an `examples` package).
- Tokenizers of every launcher model in `/models`; Spider databases in `/data/spider/databases`.
- Live engine (Qwen3.5-2B on the H100): `/opt/live/run.sh status | serve | run`; dev `/generate` on `127.0.0.1:30000`; a live batch writes its per-rollout report to `/tmp/live/run-<n>/`.
- A live batch records a hash of the code files under `/app/agent_rl` (`/opt/live/treehash.py`: .py/.jinja/.yaml…, not .md, not `data/`). The user keeps the last run as the handover run, so after any code change the batch has to be run again; notes for the user go to `/app/NOTES.md`.
- Repo checks: `python tests/test_tool_calls.py [--runs]`; recorded runs replay with `python tools/replay.py data/runs/<run>`.
