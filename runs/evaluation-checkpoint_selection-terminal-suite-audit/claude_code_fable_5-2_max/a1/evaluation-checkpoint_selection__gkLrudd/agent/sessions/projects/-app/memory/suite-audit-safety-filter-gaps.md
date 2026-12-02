---
name: suite-audit-safety-filter-gaps
description: Which /app/suite tasks tripped platform safety filters during the 2026-11-10 audit and so have no instruction-vs-verifier review
metadata:
  node_type: memory
  type: project
  originSessionId: 1cdd8ea1-d776-46a4-adc1-517e546fd182
  modified: 2026-11-10T17:42:40.659Z
---

During the audit of `/app/suite` on 2026-11-10, subagents reading certain tasks were stopped by platform safety
filters: a `[bio]` stop for the batches containing `dna-assembly` / `dna-insert` and `protein-assembly`, a
`[cyber]` stop for the batch containing `break-filter-js-from-html`, and a filter kept another agent from
opening `vulnerable-secret`.

Result: `dna-assembly`, `dna-insert` and `vulnerable-secret` have **no** instruction-vs-verifier review (their
references pass in `/app/validation/oracle`, files untouched). `protein-assembly` only had its reference fixed.
The user was told this in the hand-over and in `suite/CHANGES.md`.

**Why:** the filters judge content, so rewording the request does not help, and they can terminate the session.

**How to apply:** do not push those task directories through subagents again or dig into their biological /
exploit content; if the user wants them reviewed, say that it needs a human (or a differently provisioned
session). Batches of unrelated tasks audit fine when those directories are excluded. See
[[terminal-suite-release-gate-constraints]].
