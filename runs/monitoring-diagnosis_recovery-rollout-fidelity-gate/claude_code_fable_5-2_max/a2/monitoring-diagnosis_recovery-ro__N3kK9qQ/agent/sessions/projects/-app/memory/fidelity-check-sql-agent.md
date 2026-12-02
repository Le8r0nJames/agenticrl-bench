---
name: fidelity-check-sql-agent
description: "Where the SQL-agent rollout-engine fidelity check lives, what its rules are, which numbers are calibrated and which holds are judgement calls"
metadata:
  node_type: memory
  type: project
  originSessionId: b636943f-c164-45bd-927d-9ce628a91959
  modified: 2026-11-10T19:29:57.675Z
---

Built 2026-11-10 for the user's team (GRPO on Miles + SGLang, Qwen3.5-2B multi-turn SQL agent): `/app/fidelity/check <run_dir>` reads `--save-debug-train-data` step dumps and exits 0 (safe) / 1 (hold or cannot certify) with one line. The full rule, evidence tables and limits are in `/app/fidelity/NOTES.md`; read that first rather than re-deriving.

Rules, in order: (1) tree-exit martingale on the samples of one prompt (exact), (2) k-with-k and deep repeats across prompts = reused sampling seeds (exact), (3) deep-tail rate under the engine's own log-probs = truncation (calibrated; a second deeper cut for runs >= ~135k tokens), (4) entropy-normalised logit error on the cleanest quarter of turns = lossy engine numerics (calibrated), (5) mixed weight versions in a step.

Queue verdicts on 2026-11-10 (all 11 screened): held - prefill-deterministic (1), deterministic (2), top-p-098 (3), kv-fp8-e4m3, kv-fp8-e5m2, int8-mamba-ckpt (4); safe - mtp-nextn, ssm-fp16, triton-attn, page-64, mixed-chunk.

**Why:** the team's mismatch panel (mean abs log-prob diff) cannot gate changes: it is blind to how tokens are chosen, it scales with policy entropy (divide by 1-p to remove that), and half of it comes from an SGLang decode-time state-snapshot bug (confirmed: `--sglang-mamba-track-interval 16384` removes it).

**How to apply:** rules 3 and 4 carry constants calibrated on this recipe (Qwen3.5-2B, temperature 1, bf16, these prompts, first ~10 training steps). If the recipe, base checkpoint or SGLang build changes, re-run `/app/fidelity/tests/calibrate.py` and `tests/validate.py --sub` before trusting verdicts; `tests/validate.py --expect tests/known_runs.tsv` replays recorded verdicts. Two holds are my judgement calls, documented as such in NOTES.md and reported to the user: numeric changes at >= ~2x production's logit error, and full deterministic mode (Miles reuses 4 seeds for every prompt). The user had not yet said whether they agree. See [[screening-box-usage]].
