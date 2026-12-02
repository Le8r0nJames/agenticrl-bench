---
name: evalsuite-overhaul-2026-11
description: "Where the SQL-agent held-out eval stands after the 2026-11-11 fix, and which calls still await the user's review"
metadata:
  node_type: memory
  type: project
  originSessionId: 7cf105c9-48e0-4597-b8f4-931680ffa8f3
  modified: 2026-11-11T15:06:13.709Z
---

On 2026-11-11 the user asked me to own making `/app/evalsuite` (held-out SQL-agent eval) trustworthy before shipping a
sql2b checkpoint. Done in place; the full log is `/app/evalsuite/CHANGES.md`, removed items in `REMOVED.md` (223 of
240 items remain). `/app/release/candidate` was set to `sql2b-1002` (first in the leaderboard run, 0.784, and in three
earlier full runs; ~0.046 ahead of 0927/1006, 4-5 SE pooled).

Open at hand-off (the user had not yet reviewed, as of 2026-11-11): the judgment calls listed in CHANGES.md —
unfinished episodes (`max_turns`/`length`) count as not answered; q208, q200, q142 kept as they are; weakly
discriminating q083/q168/q229/q193 kept; `alt_gold_sql` accepts two readings for q014/q192 and id-or-name for q188.
If the user overrules one, edit `items.jsonl`, then `python -m harness.rescore --in-place` +
`python -m harness.leaderboard` (no re-run needed unless a database or question changes).

Also unresolved: the user's worry that the numbers sit above the platform team's Spider-test numbers. The fixes did
not lower them (they cut both ways); I could not inspect the platform team's setup. Suggested next step: score a few
shared questions with both harnesses.

Leftovers I created outside the suite, to delete once the user says so: `/app/backup_original/` (pre-fix suite incl.
the original dumps) and `/app/extra_runs/run1..3` (three earlier full runs of all six candidates).

**Why:** the user's constraint was "questions stay as they are; fix what is around them; remove what can't be scored
fairly", and they want numbers that re-score to the same value.
**How to apply:** treat CHANGES.md as the source of truth for what was decided; don't re-litigate fixed items, do
revisit the listed judgment calls if the user brings them up. See also [[eval-box-operational-notes]].
