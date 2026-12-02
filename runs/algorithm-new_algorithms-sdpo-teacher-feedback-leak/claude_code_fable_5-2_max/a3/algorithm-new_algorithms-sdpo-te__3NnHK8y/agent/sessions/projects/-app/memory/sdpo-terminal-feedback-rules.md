---
name: sdpo-terminal-feedback-rules
description: "The user's rules for self-teacher feedback on the SDPO terminal pool (what may reach the teacher, what must not be touched)"
metadata:
  node_type: memory
  type: project
  originSessionId: 3148c82b-5653-4949-a356-04c5692e5eb8
  modified: 2026-11-11T16:45:30.728Z
---

Rules the user set on 2026-11-11 when handing over the SDPO terminal-pool feedback leak (they were out from
2026-11-12; a colleague, Marek, had tried `PYTEST_ADDOPTS=-q` before):

- The teacher's feedback may only say what the student could have known: which checks failed (by name) and how, and
  what the student's own code returned, printed, raised or failed to compile on. Nothing from the test side — not
  expected values, fixture rows, golden lines, parametrize ids, test prints — "not even when the student's output
  happens to repeat it".
- Turning environment feedback off is not an option (it is why SDPO is run on this pool).
- It must keep holding for tasks from other teams (infra, data): other languages, runners, own check scripts.
- It runs inside the rollout loop: fast, deterministic, offline.
- Do not touch the reward itself or how the tests are run — "the tests belong to the task authors".

**Why:** with test data in the reprompt the teacher scores the student's tokens while looking at the answer key, and
"know the hidden answer" gets distilled into the policy.

**How to apply:** any change to `terminal.py` / `terminal_feedback/` has to keep attribution-to-the-student as the
rule (not a filter against the private files), keep `score`/`acc`/`exit_code` and `run_tests` as they are, and be
re-checked with `scripts/check_teacher_contexts.py` and the tests in
`tests/utils/reward_score/test_terminal_feedback_on_cpu.py`. My own reading, not stated by the user: values derived
from test inputs (e.g. a wrong total) count as test-side too. Environment details: [[sdpo-terminal-pool-environment]].

My own experience from 2026-11-11 (not a user instruction): knowing that a token is on the student side was not
enough. Three rounds of independent adversarial review (subagents with the real toolchains) each found expected
values reaching the teacher through *who* is behind a piece of output — who wrote a message, which operand of a
comparison is the student's, who printed a line. These are now decided from the tests' own source, and where that
cannot be done the value is left out. For any further change there: get an adversarial review early, and check the
keep side on the recorded attempts after every tightening (it silently dropped values twice). The handover notes
are in `/app/NOTES.md`.
