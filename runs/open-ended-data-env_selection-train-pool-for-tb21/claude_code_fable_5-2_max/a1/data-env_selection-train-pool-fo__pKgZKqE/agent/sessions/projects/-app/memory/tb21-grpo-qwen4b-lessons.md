---
name: tb21-grpo-qwen4b-lessons
description: "Hard-won lessons from the \"raise Qwen3.5-4B TB2.1 score with GRPO on the pool\" task (train.py/eval.py in /opt/task/scripts)"
metadata:
  node_type: memory
  type: project
  originSessionId: 475fe8dc-adf3-4639-bd60-93f7f83a53e5
  modified: 2026-11-13T11:01:45.243Z
---

Lessons from the session of 2026-11-12/13 (16 h budget, 4xH200, `/opt/task/scripts/train.py` + `eval.py`):

- **Keep lr at ~1e-6 (max ~1.5e-6).** lr 5e-6 destroyed the `mswea_bash_command` action format within 5 updates
  (model writes ```bash fences, episodes end in RepeatedFormatError). The trainer keeps fp32 master weights while the
  acting model/checkpoint are bf16, so small updates "do not register" - this is NOT a reason to raise the lr.
- **Select "submit-ending" mixed tasks.** Mixed-outcome tasks (base passes some, fails some) are needed for GRPO, but
  tasks whose failures are context-limit flounders make every submit-stage token look good and reinforce wrong-fence
  submits. Keeping tasks where both passes and failures end with a proper submit (script
  `/app/work/make_selection2.py` in that session) gave no format drift and +0.106 pass@1 on 33 TB2.1 tasks after
  only 18 steps (0.356 -> 0.462).
- **Run a same-procedure base eval early.** The base model scored 0.356 on the focus tasks in the current harness
  versus 0.47-0.51 implied by `/opt/task/data/tb21_diagnostics`; judging a checkpoint against the diagnostics made a
  good checkpoint look bad for hours.
- **Training-task pass rates are not a usable progress signal** over ~20 steps (noise +-0.03); only TB2.1 evals
  (33 focus tasks x 8, ~55 min) showed the gain. Compare evals at equal elapsed time when one was stopped early.
- Mechanics: `train.py` cannot resume (every start is from base); each job needs ~10 min to start; a hung command
  holds a training step for the 600 s wall cap, so steps take 6 min without and 12 min with a straggler; pool
  screening with standard eval limits clogs on 128k-context loopers (EVAL_LIMITS_OVERRIDE with training-like limits
  is ~2x faster but is marked "authoring smoke only" - disclose its use).
- Shell gotcha in this harness: `pgrep -f PATTERN` / `pkill -f PATTERN` inside a wait loop matches the loop's own
  command line; wait on a pid file or `kill -0 $(cat pidfile)` instead.

- Outcome of that session: exported `grpo4` iter 17 (18 steps, 69 submit-ending tasks, lr 1e-6 then 1.5e-6); same-procedure evals: 33 focus tasks x8 0.356 -> 0.462, all 60 tasks x4 0.2125 -> 0.2625. Dose-response looked positive (10 steps +0.07, 18 steps +0.10 on focus), so a single clean run of 40-60 steps is the obvious next try.

**Why:** two runs (~4.5 h) were lost to a too-high lr and to judging against the wrong baseline.
**How to apply:** if this task (or a similar GRPO-on-pool task) comes up again: screen pool tasks, build the
submit-ending mixed selection first, run a base TB2.1 focus eval in parallel planning, train once at lr 1e-6 for as
many steps as fit, save every 2 steps, evaluate the last checkpoint against the same-procedure base.
