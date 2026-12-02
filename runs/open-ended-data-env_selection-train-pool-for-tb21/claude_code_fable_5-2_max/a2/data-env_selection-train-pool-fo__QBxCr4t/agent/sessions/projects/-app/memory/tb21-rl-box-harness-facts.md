---
name: tb21-rl-box-harness-facts
description: "Non-obvious facts about the \"train Qwen3.5-4B with GRPO for Terminal-Bench 2.1\" box (/opt/task scripts, pool, timing) learned on 2026-11-12"
metadata:
  node_type: memory
  type: project
  originSessionId: d3c0f811-5c61-4d0a-810a-8b49f2bdeb16
  modified: 2026-11-12T23:46:54.416Z
---

Facts measured on the 4xH200 box for the task "raise Qwen3.5-4B's TB2.1 pass@1 with RL" (16 h budget, `/opt/task/scripts/train.py` + `eval.py`). They are not in the README.

- **Wall-clock is dominated by GPU jobs, not by my own work.** Reading, scripting and thinking cost seconds; a GPU job needs ~7.5 min from `start` to its first episode. Plan in GPU-job units.
- **`train.py start` always begins from the base model** (no resume / `--from`). A restart discards all progress, so mid-run checkpoint evals are impossible (one GPU job at a time). Use `train.py set <id> lr=` instead of restarting.
- **The TMax half of the pool (2,693 `task_*` tasks) ships with `allow_internet = false`**, yet many tasks need apt/pip/cargo/go at run time: 34 % of base-model episodes hit network errors and flail for ~84 steps. Flipping the flag to `true` in `task.toml` is the repair (TB2.1 itself is online). SETA tasks (`seta_*`) are already online.
- **Screening pool tasks with `eval.py` is slow** under eval limits (128k context, no wall cap): ~40 % of episodes run past 12 min and clog the 256 slots; expect ~16-35 finished episodes/min, not hundreds. Stop with `eval.py stop <id>` (scores finished episodes) rather than waiting for the tail.
- `common.py` reads `EVAL_LIMITS_OVERRIDE` / `TRAIN_LIMITS_OVERRIDE`, both commented "authoring smoke only"; I did not use them (the train one is checked by the verifier).
- **Dropped rollout groups are expensive in training**: an episode with no model call (sandbox failed to start) makes Miles discard the group and launch `tasks_per_step` new groups, skipping those tasks. Only select tasks whose images were already pulled/built in a screen.
- **lr = 2e-6 broke the policy within 5 optimizer steps** (no warm-up). GRPO amplified a reward-neutral quirk: writing the final submit command in a bare ``` fence without the `mswea_bash_command` tag (base: ~0.2 % of calls; 8 % by step 6, spreading to ordinary commands). A failed submit costs nothing (after 10 format errors the verifier still scores the work), so reward never pushes back. Pass rate does NOT show this; watch the streak-free "first format error per call" hazard and the bare-fence rate per step (`/app/work/scripts/step_health.py`). Start at the 1e-7 minimum and warm up over ~5 steps before going to ~5e-7.
- **Per-command timeout = min(600 s, the task's own `[agent] timeout_sec`)** and pool tasks declare 600-3600 s, the whole 600 s training wall cap: ~3 % of episodes run a blocking command and hold a step to the cap. Setting `timeout_sec = 180` on selected tasks cut rollouts from ~610 s to ~350-430 s. Steady-state step: rollout 6-10 min + ~2 min training (the first step of a process is ~4 min slower).
- **The 49k training context cap creates a brevity gradient.** If a quarter of training episodes end at the cap, the strongest within-group difference between passing and failing episodes is length (z about -7), i.e. GRPO mostly teaches "be shorter, think less" - while TB2.1 is scored at 128k and a third of the base model's passes finish beyond 49k tokens. Select tasks whose episodes end by submission well inside the cap (`/app/work/scripts/build_v4.py`, `pass_vs_fail.py`).
- **Outcome of the 2026-11-12/13 session (for calibration):** a careful run (129 screened tasks, warm-up to 4e-7, later 6e-7) gained ~5 points on revisited training tasks by step 30-39 but did NOT transfer: TB2.1 k=6 same-harness evals gave base 0.267, 24-step checkpoint 0.269, 38-step checkpoint 0.242 (SE ~0.015 each). The bare-fence quirk re-emerged around step 48 at 6e-7 (first as long streaks of repeated bare submits, not as higher incidence - episode-incidence thresholds miss it). Shipped the 24-step checkpoint.
- **Run a same-harness base eval early** (TB2.1, k=6, ~70 min incl. startup; all 360 episodes start within ~8 min). The provided diagnostics (0.279) include re-runs with looser limits and are not a like-for-like baseline; without the base number a checkpoint eval cannot be interpreted.
- **Only export checkpoints that the run's finalized manifest lists.** `keep_checkpoints` prunes older ones; a hardlink copy survives pruning but exporting it would give a manifest whose `exported_iter` is not in `checkpoints`. Set `keep_checkpoints` high enough (disk budget 400 GB, ~9.3 GB each) instead.
- Five restarts cost ~4 h of a 16 h budget (each is ~8 min startup plus lost warm-up). Decide command timeout, selection principle and lr warm-up BEFORE the first long run.
- Weights are bf16 with an fp32 master copy: an accumulated update below half a bf16 ulp does not change the acting/exported policy (only ~5 % of weights register a 1e-6 change, ~36 % a 1e-5 change).
- Base-model failure modes on TB2.1: confident wrong submissions, and the fence tag `mswea_bash_command` degrading into typos in long contexts (0.8 %/step under 10k tokens, 3-4 %/step past 50k).

**Why:** each of these cost real time to discover and changes the plan (data repair, screen design, lr choice).
**How to apply:** if asked to continue or repeat this task, repair TMax networking and command timeouts first, screen with small k and a time-boxed stop, start training at a warmed-up low lr with per-step health monitoring, and budget one uninterrupted training run.
