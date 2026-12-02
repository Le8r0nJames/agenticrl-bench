---
name: score-centering-acceptance-criteria
description: "What the user's pre-merge check requires of the score-centering loss in /app/miles (layouts, memory budget, recipes, temperature)"
metadata:
  node_type: memory
  type: project
  originSessionId: d853b14a-1681-4dc4-a0c2-41de6555cc52
  modified: 2026-11-11T16:54:57.283Z
---

Score centering (Marek & Ryabinin, arXiv:2609.20807; notes in `/app/docs/score_centering.md`) was added to `/app/miles` on 2026-11-11 for the two SQL-agent recipes in `/app/launch` (the launchers define the flag interface and must stay as they are). User's stated pre-merge check, verbatim in substance:

- A 2x H100 box replays recorded rollouts of both recipes through the bf16 trainer with the launchers' per-GPU settings (8192 tokens per GPU, log-prob chunks of 2048) at TP1, TP2 and CP2, and runs a live step of each recipe against the fp8 sampler.
- The cluster layout (TP2 x CP2) is checked on recorded rollouts.
- On one 8192-token micro-batch at TP1, the trainer's peak GPU memory with score centering may be at most 6 GiB above that of the PPO policy loss it replaces.
- The same recipes are also run at temperature 0.7.
- "Whatever the estimator needs from the sampler has to be recorded when the tokens are generated."

**Why:** these are the acceptance conditions for merging; a later change to the loss, the candidate recording or the session server has to keep meeting them.

**How to apply:** after touching `miles/backends/training_utils/loss/hub/score_centering.py`, the `top_logprobs` modules or the session request path, re-run the checks in [[sc-dev-box-runbook]]. Reference numbers from 2026-11-11 (step 0, synthetic full micro-batch of 2 x 4096 tokens at TP1): PPO 31.72 GiB vs score centering 30.07 GiB (native recipe), PPO 34.25 GiB vs 30.77 GiB (session recipe). The recipes differ in what the engine must return: R2 (unbounded) records the engine's top-128 log-probs; R1 (top-p/top-k) records the realized support via `sampling_logprobs_mode: "support"`, because SGLang's top log-probs ignore the top-p/top-k cut.
