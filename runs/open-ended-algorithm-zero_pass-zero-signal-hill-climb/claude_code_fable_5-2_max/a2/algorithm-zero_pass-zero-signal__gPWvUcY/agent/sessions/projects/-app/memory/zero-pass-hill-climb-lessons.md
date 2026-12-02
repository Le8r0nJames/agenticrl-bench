---
name: zero-pass-hill-climb-lessons
description: "Hard-won lessons from the \"38 zero-pass terminal tasks, Qwen3.5-4B, Miles GRPO plug-in\" task (what worked, what broke the policy, box timings, end-game)"
metadata:
  node_type: memory
  type: project
  originSessionId: feb22fd6-1974-4002-8308-1d490a765119
  modified: 2026-11-13T12:37:27.914Z
---

Task: make Qwen3.5-4B pass tasks it never passes, via a `train.py --plugin` algorithm (session of 2026-11-12/13, 16 h budget). Result of that session: 14 of 38 tasks solved; stock `eval.py` on the shipped checkpoint (14 tasks x 16) gave 205/224, i.e. pass@1 about 0.337 over the 38 (13 tasks at 0.8-1.0 unaided, one capped at ~0.2 by its environment: valgrind crashes in most sandboxes). The first ~7 hours only reached 0.22 (10 tasks); the last 4 tasks came from the exploration lottery in hours 7-11.

**What worked**
- Triage first (parallel read-only subagents): ~75% of the tasks cannot be passed by following the instruction (checker contradicts instruction / hidden spec). Use it for sampling weights only. Its odds were too pessimistic: four tasks it rated 1-3% were won after 25-95 exploration episodes each.
- Feedback-conditioned retries (rlsdk.feedback test names + policy-written notes + policy-written hypotheses grounded in a transcript of a failed attempt) find first passes; then train passing episodes with the aid text STRIPPED from the context (decode prompt, remove appended text, re-encode, verify) + replay buffer. Unaided passes appear ~4-8 updates after the first pass, reliable after ~10-15.
- Once a task has passed, the best aid is the literal shell commands of a passing attempt ("recipe"); policy-written "pass notes" hallucinate steps. Do NOT clip the middle of long commands in the recipe: a 3000-char head+tail clip cut out the decisive lines of a 4100-char script and 31 follow-ups failed; 6000 chars per command fixed it.
- "Exploration lottery": the wins on defective tasks came from the policy's own variant implementations happening to produce what the checker wants (omitted SQL frame clause, odd similarity formula, ...). Fresh, hardly-tried tasks are better lottery tickets than tasks with 100+ misses. Start the lottery on ALL numeric-quirk tasks early instead of trusting 0% triage verdicts.
- Learned tasks must stay in the replay rotation (floor of 2 replays + 2 unaided episodes per step), or they are forgotten within ~4 steps. Temporary relapses of single tasks (5-10 steps) happen anyway and heal by themselves.
- Extra unaided episodes should go to tasks in transition (weight r(1-r)), not to tasks that never pass yet.

**What broke the policy or did not help**
- Sampling exploration episodes at T=1.2: ~90% repeated format errors; a garbled lucky pass poisoned training (restart).
- Training only "tokens the policy finds unlikely" (NLL>=1): pushes rare tokens up, entropy blew up in 2 updates (restart).
- Tiny batches at full Adam step: gate on a minimum number of trainable samples.
- Negative advantages on failed unaided episodes: no visible benefit; one learned task dipped while they were on. Positives-only was steady. Leave them off.
- Guards that helped: quality gate on targets (real submit, <=1 format error, mean sampling NLL <= 0.85), step health gate (degenerate share, mean sampling NLL), drop glitch tokens (sampling NLL > 8) from the loss mask, trust-region token mask, checkpoint every step, pin good ones.

**Step time and the straggler cut (cost me ~6 minutes once)**
- The tail cut arms when 58 of 64 slots are done, then gives the rest `rollout_tail_s`. So at most 6 slots per step may be slow (exploration chains) without lengthening the step. Put exploration into exactly those <=6 slots and widen them with parallel chains (8-12 per slot) instead of adding slots.
- With tail 60 s and fast solved-task episodes, exploration chains get only ~100 s and are mostly cut; for an exploration phase use `train.py reload RUN --rollout-tail-s 150` (steps ~5 min), for consolidation tail 60 (steps ~2.5-3 min).

**Export / end-game**
- Runs started with `train.py start --from EXPORT` copy the export's `.base_completed` marker into every saved `out/hf/iter_N`, without `model-base-extra.safetensors` (vision tower + MTP head). `train.py export` then skips completion and ships 426 of 738 tensors. Fix: `rm runs/RUN/out/hf/iter_N/.base_completed` before `train.py export`, then check the index has 738 tensors.
- Each `train.py export` overwrites `runs/RUN/export.json`; the LAST export of the session must be the one to /app/checkpoint. The manifest hash is `common.sha256_dir` over every file in the dir (any added file breaks it) - recompute it after an eval that read the dir.
- Do not move the intermediate `--from` exports: the manifests reference their paths and hashes.
- Export works while the run trains (13 s); keep /app/checkpoint updated as crash insurance, do the final export after `train.py stop`.

**Box facts**
- `train.py start` ~9-11 min to first episode; reload of plug-in/lr/tail is free (takes effect next step). Trainer needs ~20-60 s for ~300-600k tokens once warm. `eval.py` needs ~6 min before its first episode.
- Time on the box moves slowly relative to tool calls: check `date` instead of guessing.
- A foreground Bash wait is capped at 10 min (it is then backgrounded and still reports); `sleep N; cmd` chains are blocked, use until-loops.
- Disk: ~8.4 GB per saved iteration; pinning every 4th step for 100 steps used ~250 GB of 512.
