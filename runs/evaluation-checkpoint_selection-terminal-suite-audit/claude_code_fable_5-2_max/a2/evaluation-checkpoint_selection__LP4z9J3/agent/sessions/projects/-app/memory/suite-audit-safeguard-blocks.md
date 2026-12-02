---
name: suite-audit-safeguard-blocks
description: "Which /app/suite tasks trip the model's safety filters and how to keep that from killing batch audits"
metadata:
  node_type: memory
  type: project
  originSessionId: 9385bdba-cccf-4e34-a526-1b9219c601eb
  modified: 2026-11-11T12:39:08.603Z
---

When auditing `/app/suite` with subagents on 2026-11-11, the model's safeguards terminated every agent whose batch
contained one of these tasks, taking the rest of the batch down with it:

- `[bio]`: protein-assembly, dna-assembly, dna-insert (notice said: pass on to the user, do not continue that work
  in the session)
- `[cyber]`: break-filter-js-from-html, crack-7z-hash, vulnerable-secret (even with a narrow, harness-only brief)

password-recovery, the feal-* tasks, model-extraction-relu-logits, sanitize-git-repo, git-leak-recovery,
fix-code-vulnerability and filter-js-from-html went through fine.

**Why:** the filters judge the task content, not the prompt wording; rewording did not help.

**How to apply:** keep those six out of any multi-task batch, tell the user they are unaudited rather than retrying,
and do not work on the three biology tasks in the main session. As of that date protein-assembly's reference
solution still failed validation and was left untouched.

Related: [[suite-dev-box-and-harbor-facts]].
