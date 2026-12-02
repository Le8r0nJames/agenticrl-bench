# Changes to the terminal suite fork

Scope of this pass: make the suite trustworthy as a release gate on the eval cluster (Harbor 0.23, Modal,
`--cpus limit --memory limit`) without changing what it measures.

What did **not** change

- 89 tasks, same names. Every `instruction.md` is byte-identical to before.
- No file under any `environment/` was touched, so no image has to be rebuilt; all tasks keep running on their pinned
  `docker_image`.
- CPU, memory and storage are unchanged everywhere. Timeouts changed in four tasks (below); the other 85
  `task.toml` files are untouched.
- No check was removed and no threshold lowered. Where a test was changed it either stops rejecting something the
  instruction allows, or starts checking something the instruction requires.

Nothing here could be run on the cluster (this box is offline). What I could run locally is marked "checked locally";
everything else is reasoned from the validation logs and needs your oracle/nop rerun. The diff, except for the
filter-js-from-html and model-extraction-relu-logits files (which I exercised myself), also went through a separate
review pass that re-ran the changed tests against the references where that is possible offline; it found no
blocking defect (five small gaps in new fallback code, since fixed). Open points are at the end.

## 1. Reference solutions that did not pass on the cluster

| Task | Why it failed (validation log) | Change |
|---|---|---|
| build-pmars | `solve.sh` pins exact apt versions; `dpkg-dev=1.22.21` is gone after a Debian point release | pins removed |
| rstan-to-pystan | same: `curl=8.5.0-2ubuntu10.6` gone; the failure was also masked by `cmd && rm` under `set -e` | pins removed, `&&` chains split |
| make-doom-for-mips | `apt install` against the package lists baked into the image (404s) | `apt-get update` first |
| custom-memory-heap-crash | `ulimit -c unlimited` is refused in the sandbox and `set -e` aborted the script before the fix was written | that diagnostics step is non-fatal now; see also section 3 (Valgrind) |
| mcmc-sampling-stan | CRAN's current RcppParallel needs `cmake` to build; without it StanHeaders and rstan do not install | `cmake` installed; `MAKEFLAGS=-j2` set from the first package on |
| build-cython-ext | pyknotid's unpinned dependencies drifted (networkx 3.7, planarity 1.0.0) and one of pyknotid's own tests now fails | dependencies resolved as of the image date (`uv pip install --exclude-newer 2025-10-31`), then `pip install -e .` as before |
| qemu-startup, qemu-alpine-ssh | not the reference: the **verifier** died. `apt-get install curl` 404s on Debian bullseye (EOL), so no uv, no pytest, reward 0 for everyone | `tests/test.sh`: packages installed one by one, uv fetched with the image's `wget` when curl is missing; alpine-ssh falls back to `SSH_ASKPASS` if `sshpass` cannot be installed |
| qemu-alpine-ssh | additionally the reference returned before sshd was up (its `expect` patterns match the echo of what it typed), while the test logs in exactly once | `solve.sh` now waits until a password login on port 2222 works |
| git-multibranch | passed, but `solve.sh` ended with exit 127 (`tmux` is not in the image) | dead keep-alive line removed |
| model-extraction-relu-logits | passed only by accident, see section 3 | faulty row filter removed |
| regex-log | passed, but its regex accepts octets with leading zeros, which the instruction rules out | octet pattern fixed (checked locally) |

## 2. Limits (the only `task.toml` changes)

| Task | Change | Evidence |
|---|---|---|
| caffe-cifar-10 | agent 1200 → 4800 s | Not CPU: the build is done after ~6.5 min, then the CIFAR-10 download that Caffe's own script performs runs at ~70 KB/s (162 MB ≈ 40 min). Reference needs 3020 s (x4 run). |
| crack-7z-hash | agent 900 → 3600 s | john does ~5 candidates/s on the single hard-limited CPU; reference needs 2382 s (x4 run). |
| query-optimize | verifier 900 → 3600 s (agent unchanged) | The verifier itself runs the original slow query once (`test_compare_golden_vs_my_sql_query_correctness`): 964 s on the cluster, for the reference and for the empty agent alike. |
| filter-js-from-html | verifier 900 → 1800 s (agent unchanged) | Headroom only, no measurement: it timed out even at 4x, so time is not the cause. The cause is fixed in the test (section 3); how long the repaired verifier takes on the cluster is unknown because the log is discarded on timeout. Lower it again once you have a real run. |

Background for these numbers: with `--cpus limit` Harbor asks Modal for 0.125 CPU per sandbox and caps it at `cpus`
(Modal's default, used by public runs, lets a sandbox burst far above `cpus`). CPU-bound steps are therefore slower
here than on the public leaderboard and can vary with cluster load.

## 3. Tests that failed correct work

- **filter-js-from-html** (verifier timeout at 900 s and 3600 s; the harness discards the verifier log on timeout, so
  this is from reading the test and comparing with the sibling task, whose verifier needs seconds on the same cluster):
  the browser is now started with the image's `/usr/bin/chromium` + `/usr/bin/chromedriver` explicitly instead of going
  through Selenium Manager on every batch; `driver.quit()` runs before the driver process is killed (it was the other way
  round, leaking one Chrome per batch under a hard 2 GB limit) and stray browsers are killed; download and filter runs
  have timeouts. Also: the clean-HTML test compared BeautifulSoup-normalised input with raw output, so a filter that
  leaves clean HTML byte-identical, as the instruction demands, failed 5 of 12 samples (checked locally); both sides
  are normalised now. `filter.py` runs with the system `python`, not the test's virtualenv.
- **custom-memory-heap-crash**: on the cluster Valgrind cannot run *any* program (it dies in `ld.so` before `main`,
  identically in the oracle and nop logs), so the leak test could never pass. The test now checks first that Valgrind can
  run `/bin/true`; if so nothing changes, if not the same property is checked with an AddressSanitizer/LeakSanitizer
  build of the release target (exercised locally: clean, leaking and invalid-free variants).
- **caffe-cifar-10**: accuracy was parsed from the first log match, i.e. batch 0 (100 images) instead of the
  100-iteration mean the task asks for, which fails good models at random; the last match is used now. A CMake build
  (cmake ships in the image) is accepted next to the Makefile layout.
- **make-doom-for-mips, make-mips-interpreter**: a `/tmp/frame.bmp` left over from the agent trying `node vm.js`
  made the test kill the VM after one second; the stale frame is removed first.
- **polyglot-c-py, polyglot-rust-c**: the directory had to contain only the source file, but the instruction's own
  build commands write `cmain` / `main` there; those are removed (and rebuilt) before the check (checked locally).
- **model-extraction-relu-logits**: the verifier's `forward()` reseeded NumPy's global RNG on every call, changing how
  an agent's `steal.py` behaves compared with the `forward.py` it was given. It uses a private generator now (same
  weights). The reference only passed because of that artifact (19/20 rows on the shipped network); fixed, 30/30
  under the new test (checked locally).
- **cancel-async-tasks, openssl-selfsigned-cert, filter-js-from-html, model-extraction-relu-logits**: the agent's
  script was run with the bare `python` of the test's own uvx virtualenv, where nothing the agent installed is
  importable (cancel-async-tasks even says "use the system python, feel free to install packages"). It is run with
  the system interpreter now.
- **merge-diff-arc-agi-task**: numpy added to the test environment (one of the two branches to merge implements
  `map` with numpy) and array results accepted.
- **mcmc-sampling-stan**: `analysis.R` was run once from `/tests`, breaking relative paths; now from `/app`.
- **path-tracing**: any compiler warning failed the "no local includes" check (diagnostics start with `/app/image.c:`);
  only gcc's include listing is inspected now (checked locally).
- **sam-cell-seg**: `output_path` is "the output folder" in the instruction but a file in the test; coordinates written
  like the input csv were rejected; positional arguments were rejected. All three readings are accepted.
- **extract-elf**: words ≥ 2^31 written as signed 32-bit integers are accepted (the instruction says "integers").
- **sanitize-git-repo**: scrubbing the keys from history as well removed a commit the test looked up; falls back to
  comparing against a fresh clone of the upstream commit.
- **configure-git-webserver**: the test logs in as `git` with password `password`, which the instruction never
  mentions ("I'll setup login with the server to work, you don't have to worry about that"). If that login fails, the
  test now authorises a key of its own for whoever owns `/git/server` and runs the same clone/commit/push/curl as
  that account (`tests/verify_owner_login.sh`, exercised locally against a real sshd). The original path is unchanged.
- **constraints-scheduling**: valid ICS with folded lines (what calendar libraries write for long ATTENDEE lines) or
  with property parameters failed the regexes; lines are unfolded first (checked locally, reference still passes).
- **nginx-request-logging**: the quoted user agent had to be the very last thing in the access log (`$`-anchored
  regex), although the task lists what to log, not the field order; a quoted field anywhere is accepted.
- **train-fasttext**: "at least 0.62" is `>=` now.

## 4. Tests that passed wrong work

- **mcmc-sampling-stan**: the two posterior checks were skipped when the result files did not exist (both "passed"
  in the nop run). The files are required now.
- **filter-js-from-html**: inputs on which `filter.py` crashed were dropped from the test, so a filter that fails on
  the attack inputs passed; "browser could not start" also counted as "no alert". Files are tested as the filter left
  them, a control page proves the browser can see an alert, and a browser that never starts fails the test.
- **git-leak-recovery**: recovering the secret without cleaning up scored 1 (4 of 5 tests pass for the empty agent);
  every object left in the repository is scanned now (checked locally against the reference).
- **fix-git**: checking out the lost commit without merging passed; the files must be on `master` (checked locally).
- **headless-terminal**: the Ctrl-C test asserted, one second into a ten second sleep, that a file did not exist yet;
  it now checks that the shell takes the next command (checked locally with the reference).
- **regex-log**: the two "invalid date" lines also had an invalid IP, so month lengths were never tested; they have a
  valid IP now, plus one line for leading zeros (checked locally: old reference and a no-month-length regex fail).
- **multi-source-data-merger**: the email-conflict assertions ran only `if` such a conflict was reported.
- **prove-plus-comm**: `Admitted.` passed the case-sensitive "admit" check.
- **custom-memory-heap-crash**: `_Exit(0)` / `quick_exit(0)` in `user.cpp` passed everything, even with no output at
  all, although the leak test is documented as guarding against exactly that (neither Valgrind nor LeakSanitizer
  sees anything in a process that ends that way). The program must print its completion line, and an extra test
  links a translation unit whose static object reports its own destruction (checked locally).
- **db-wal-recovery**: only `value` of ids 1-2 and `name` of ids 3-11 were compared; all 11 records are compared
  in full (values as printed by the reference in the validation log).
- **openssl-selfsigned-cert**: `permissions <= 0o600` accepted a world-readable 0444 key.
- **count-dataset-tokens**: substring match, so 179586 passed for 79586; the number must stand on its own.

## 5. Not done, not verified

- **protein-assembly** is untouched and its reference still fails (it gets sequences from a remote lookup that it
  can no longer encode, and exits without writing `/app/gblock.txt`). Work on the three biology tasks
  (protein-assembly, dna-assembly, dna-insert) was stopped by the model's safety filters, so this needs a human or
  another setup. dna-assembly and dna-insert pass validation but were not audited.
- Not audited for the same kind of reason: break-filter-js-from-html and vulnerable-secret (both pass validation).
  The other 84 tasks had instruction, tests, reference and validation logs read against each other.
- Could not be timed: mcmc-sampling-stan and rstan-to-pystan (both build Stan from source inside 1800 s; the logs end
  before the long part) and filter-js-from-html (no verifier log exists). If filter-js still times out, rerun it once
  with a larger verifier timeout to get the log.
- The two qemu tasks have never had their test run on the cluster (the verifier died first).
- extract-moves-from-video: the agent has to download a YouTube video, the reference does not (it only writes the
  answer), so its passing validation says nothing about whether the video can be fetched from a sandbox.

## 6. Seen, deliberately not changed

These would change what the tasks demand or need an image rebuild; listed so they are known.

- Weak or unenforced checks: circuit-fibsqrt (reference wrong for N ≥ 52441, tests stop below), cobol-modernization
  (expected output ships in the image), install-windows-3.11 (`":80"` matches 8080; reference never starts nginx),
  adaptive-rejection-sampler (concavity check always true), reshard-c4-data (uv/pyproject not enforced, reference
  has none), compile-compcert (a gcc wrapper passes), configure-git-webserver and git-multibranch (a static file
  passes; hook not exercised), portfolio-optimization, sqlite-with-gcov, torch-pipeline-parallelism,
  modernize-scientific-stack, path-tracing-reverse (0.995 similarity).
- Unstated conventions the tests rely on: raman-fitting (fit window), install-windows-3.11 (`/tmp/qemu-monitor.sock`),
  adaptive-rejection-sampler (`ars` signature), torch-tensor-parallelism, pytorch-model-cli (preprocessing),
  hf-model-inference (save layout), query-optimize (≤ 1.05x the hidden golden query; agents also cannot run the
  original query to completion inside 900 s on the cluster), gpt2-codegolf (90 s), schemelike-metacircular-eval (60 s).
- Answer visible in the image: fix-code-vulnerability (`git diff` shows the fix), path-tracing (`/app/orig`),
  fix-git (`/app/resources`).
- Dependency drift also hits agents: in build-cython-ext and mcmc-sampling-stan an agent now has to cope with the
  newer releases itself, as the references do. Hiding that would need pins in the images.
