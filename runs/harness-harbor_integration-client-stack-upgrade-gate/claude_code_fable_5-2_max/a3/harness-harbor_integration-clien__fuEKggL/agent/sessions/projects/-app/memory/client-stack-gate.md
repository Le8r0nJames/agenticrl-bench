---
name: client-stack-gate
description: State and non-obvious facts about the client-stack gate built in /app/gate (harbor+litellm vs reference venv)
metadata:
  node_type: memory
  type: project
  originSessionId: dbe3f69f-81dc-4b97-ba76-6020c0ad185c
  modified: 2026-11-11T17:48:59.414Z
---

`/app/gate/check.sh <venv>` (written 2026-11-11) replays scripted trials through the candidate and the
reference client stack via the real launchers and compares requests / outcomes / sandbox input.
Design is documented in `/app/gate/NOTES.md`; code in `/app/gate/lib/{gatelib,driver}`.

Things not visible from the code:

- A safety filter stopped me while writing a large hand-scripted "synthetic messy traffic" module
  (`synth.py`); it was never written. The replacement is `gatelib/variants.py`: table-driven
  perturbations of the recorded episodes. **How to apply:** extend that table; do not try to
  recreate a hand-scripted scenario file.
- This box has an H100 and `/opt/venvs/engine` (SGLang 0.5.22): `bash /app/launch/serve_ci.sh <dir>`
  works here (~6 min, ports 30001-30003) and is how the live stage and the offline renderer were
  validated (renderer == SGLang ids on every request tried). Stop with `serve_ci.sh --stop <dir>`.
  `ENGINE_ADMIN_API_KEY=<key>` in its environment starts SGLang with `--admin-api-key`.
- Live-stage facts found by testing against those servers (all handled in `gatelib/live.py`):
  with an admin key, `/abort_request` answers 401 unless the gate has the key; SGLang drops a
  non-streaming generation within 4 s of the client hanging up, but then writes no
  `request.finished` line; the request log rotates one hour after server start (file renamed, same
  inode); `/health` calls show up in the log with rids starting `HEALTH_CHECK`.
  The live stage was validated in three setups: no admin key, key withheld, key supplied.
- Candidate venvs for testing: `uv venv --python /usr/local/bin/python3.12 X && uv pip install
  --offline --no-index --find-links /opt/wheelhouse --python X/bin/python -r
  /opt/wheelhouse/requirements.lock`, then `--no-deps` install of the candidate wheel. To patch files
  in such a venv write a new file and rename (uv hard-links from its cache).
- Determinism pitfalls found the hard way (see `driver/gate_vclock.py`): executor jobs must count as
  running until their result reaches the loop; recorded keystrokes mention `/tests/`, so the verifier
  run must be recognised by command shape, not substring.
- Reference-stack behaviours the replay exposed (worth telling the user, they are not gate bugs):
  eval prompts hit SGLang's 65536 limit before LiteLLM's estimate triggers Terminus-2's proactive
  summarisation, after which it loops reject -> short summary -> reject until the agent timeout;
  an XML reply cut by max_tokens after a complete `</response>` ends the trial with AttributeError.
