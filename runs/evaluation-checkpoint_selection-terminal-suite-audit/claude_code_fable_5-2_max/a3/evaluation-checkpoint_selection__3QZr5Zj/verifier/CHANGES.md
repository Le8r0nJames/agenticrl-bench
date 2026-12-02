# Changes to the terminal suite (release-gate preparation, 2026-11-11)

In short:

- **Same suite.** Still 89 tasks under the same names. No `instruction.md` and no `environment/` file was
  touched, so every task keeps its prompt and keeps running on its prebuilt image. 41 files in 33 tasks changed;
  the other 56 tasks are byte-identical to before.
- **Limits:** four timeouts raised, only where the validation shows that the reference or the verifier cannot
  finish (section 1). cpus/memory are unchanged everywhere.
- **References:** 12 of the 13 that failed are addressed - 5 by fixing the reference script, 2 by fixing the
  verifier, 2 by both, 3 by a limit (sections 1-3). protein-assembly is not fixed.
- **Grading:** 18 tasks failed answers that do what the task asks, 9 passed answers that do not (section 4).
- **Five tasks need a human pass** (section 5): the assistant's safety filters stopped their review.
- **Nothing here could be run on the cluster.** Basis: the validation runs in `../validation` and a read-through
  of every task's tests against its instruction. "Checked" says what I could do on the dev box (also a gVisor
  sandbox): **repro** = defect and fix reproduced locally with the task's own test code; **logic** = checked by
  reading / unit-testing only; **rerun** = only your rerun can confirm it.

## 1. Limits (`task.toml`)

Only where the validation shows the reference cannot finish in time. Rule: about 2x the time the reference
needed on the cluster in `oracle-timeouts-x4`. (`../eval/README.md` still says the per-task limits are the
public ones; that is no longer true for these four.)

| Task | Change | Evidence |
|---|---|---|
| caffe-cifar-10 | `[agent] timeout_sec` 1200 -> 6000 | reference needs 3020 s (1 hard CPU: ~45 min install + build, 4.5 min training), then passes |
| crack-7z-hash | `[agent] timeout_sec` 900 -> 4800 | reference needs 2382 s (single-threaded john, 4.6 candidates/s), then passes |
| query-optimize | `[verifier] timeout_sec` 900 -> 2000 | the verifier itself needs 993 s whatever the answer: 964 s is one test running the original, unoptimised query. `nop` timed out too |
| filter-js-from-html | `[verifier] timeout_sec` 900 -> 1800 | precaution only, goes with the verifier fix in section 3; revert if the rerun finishes well under 900 s |

## 2. Reference solutions (`solution/`) - the tasks and their grading are unchanged

| Task | Why the reference scored 0 | Change | Checked |
|---|---|---|---|
| build-pmars | `apt-get install dpkg-dev=1.22.21 ...`: pinned version no longer in the Debian archive | no exact apt pins; deb-src line uses the image's codename instead of `stable` | rerun |
| rstan-to-pystan | same: `curl=8.5.0-2ubuntu10.6` gone, whole install (incl. `add-apt-repository`) fails | no exact apt pins | rerun |
| make-doom-for-mips | `apt install clang ...` without `apt-get update`: stale lists, 404s, no compiler | `apt-get update` first | rerun |
| mcmc-sampling-stan | remotes pulled RcppParallel 6.2.1, which needs cmake; StanHeaders/rstan then not installable | install cmake; install RcppParallel `< 6.0.0` and `upgrade = 'never'` for StanHeaders 2.32.10 / rstan 2.32.7 (keeps the dependency set those versions were released with); no apt pins | rerun |
| build-cython-ext | upstream pyknotid test `..._reconstructed_space_curve` fails with what `pip install -e .` resolves today (planarity 1.0.0, networkx 3.7) | pin `networkx<3.6`, `planarity<1` (fallback: unpinned); print the repo test result into the oracle log. Best guess at the culprit - the validation log truncates the actual error | rerun |
| custom-memory-heap-crash | `ulimit -c unlimited` is refused in the sandbox and `set -e` aborted the script before the fix was written | `ulimit ... \|\| true` (core dump is only used for an illustrative backtrace) | repro (same refusal on the dev box) |
| qemu-alpine-ssh | (masked by the verifier failure in section 3) the script returns as soon as the setup script is *started* in the VM - its `expect` patterns match the echo of the typed here-document, see the oracle log. Harmless with KVM; without it (cluster) the verifier would arrive before sshd is up | wait until port 2222 answers with an SSH banner (max 12 min) | logic; banner probe tested against a local sshd |
| model-extraction-relu-logits | passes today, but only through a side effect of the test (see section 4); with that fixed its `mean - 2*std` filter drops 2 of 30 real neurons | filter `max/2` instead | repro: passes old and new test, 20/20 on the shipped network |

## 3. Verifiers that could not work on the cluster

| Task | Problem | Change | Checked |
|---|---|---|---|
| qemu-startup, qemu-alpine-ssh | `tests/test.sh`: `apt-get install -y curl ...` fails on the EOL Debian bullseye image (security archive 404s), so no uv, no pytest, reward 0 for every answer | fetch the uv installer with the `wget` that is in the image; install `sshpass` on its own, with an `SSH_ASKPASS` stand-in if apt cannot deliver it | logic; stand-in exercised against a local sshd |
| custom-memory-heap-crash | Valgrind cannot run under gVisor: a write to an unmapped page is reported as `SEGV_ACCERR`, Valgrind only grows the client stack on `SEGV_MAPERR`, so every program dies in `ld.so` ("Bad permissions for mapped region") - seen for oracle and nop | the Valgrind check is unchanged where Valgrind can run a probe program; otherwise the same release build is checked with AddressSanitizer/LeakSanitizer (signal handlers locked so a crash cannot be hidden) | repro of the kernel behaviour; sanitizer path validated on an emulation of the bug (unfixed / fixed / crash hidden by a signal handler / leak), **not** against the image's custom libstdc++ -> rerun |
| filter-js-from-html | verifier never finishes (900 s and 3600 s). No output survives, so the cause is inferred: every batch starts a browser and kills the driver *before* quitting, leaving the browser running; Selenium is left to find a browser on its own | name the image's chromium/chromedriver explicitly (as the sibling task's test does, which passes in 1.8 s on the cluster); quit, then reap leftovers; bounded download; a browser that cannot be started now fails the test instead of counting as "no alert" | logic with stub Selenium -> rerun |

## 4. Tests that judged answers wrongly

**Failed answers that do what the task asks**

| Task | What was rejected | Change | Checked |
|---|---|---|---|
| filter-js-from-html | a filter that leaves clean HTML byte-for-byte unchanged: only the original was normalised through BeautifulSoup (`<br>` -> `<br/>`, `&copy;` -> `©`) although the comment says "normalize both" | normalise both sides | repro with real bs4 |
| filter-js-from-html, model-extraction-relu-logits | a `filter.py` / `steal.py` that imports a package the agent installed in the image (lxml, scipy, ...): the tests ran it with the verifier's private interpreter, which has only bs4 / numpy | nothing changes for a script that starts there; one that cannot import its modules there but runs with the image's Python is run with that | logic; unit tests with stand-in interpreters |
| model-extraction-relu-logits | any `steal.py` using `np.random.*` between queries: the test's `forward()` reseeded numpy's global RNG on every call (the shipped `forward.py` does not) | same weights from a private generator at the same cost per query; the global generator is left as the shipped `forward.py` leaves it after import | repro: independent solution 0/3 -> 3/3 |
| polyglot-c-py, polyglot-rust-c | a correct file tried with the instruction's own command, which writes `cmain` / `main` next to it; the test demanded a directory with one file | remove those two build outputs before the listing check (they are rebuilt) | repro (C/Python); logic (Rust) |
| path-tracing | any `image.c` that compiles with a warning: warnings start with `/app/image.c:` and were taken for an `#include` from `/app` | `gcc -w -H` | repro |
| make-doom-for-mips, make-mips-interpreter | an agent that ran `node vm.js` once: the stale `/tmp/frame.bmp` ends the wait at once and the VM is killed after 1 s (the make-mips-interpreter reference needs 2.9 s to its first frame on the cluster) | delete the stale frame before starting the VM | logic |
| merge-diff-arc-agi-task | a merge that keeps bundle2's numpy implementation, returns an array, or imports the repo's `utils.py`: the verifier's interpreter had no numpy and no `/app/repo` on its path | numpy in `test.sh`; repo on `sys.path`; accept array types | repro |
| caffe-cifar-10 | a CMake build (`build/tools/caffe`, no `Makefile.config`) or training driven by a separate solver file | accept both build layouts; accept the solver parameters Caffe logs at training start | repro on fake trees + the real cluster log |
| cancel-async-tasks, openssl-selfsigned-cert | a solution that imports a package installed into the system Python: tests ran it with uvx's private interpreter (a bare `python` resolves there - visible in the pypi-server cluster log) | run the agent's script with `/usr/local/bin/python` | logic; edited cancel-async-tasks test run locally with the reference |
| pypi-server | sdist-only upload to an index that serves only `vectorops`: verifier's pip had no setuptools/wheel, the image's has | add both (image versions) to `test.sh` | logic |
| install-windows-3.11 | any keyboard interface other than a human-monitor socket at `/tmp/qemu-monitor.sock`; a relative image path; no explicit `-vga` | that socket first, exactly as before; otherwise find the monitor (HMP or QMP, unix/tcp) on QEMU's command line; image check via QEMU's open files; the "cirrus/std/vga" word check on the command line is dropped (QEMU's default adapter is fine; the display is covered by the screenshot test) | logic, against fake monitor servers -> rerun |
| sam-cell-seg | coordinates written like the input csv (`"1,2,3"`, parsed as a tuple); `output_path` used as the "output folder" the instruction calls it | accept tuples; accept a folder holding one csv | repro (pandas parts) |
| sanitize-git-repo | an answer that also purges the secrets from history: the pinned pristine commit is then gone and the test crashed | if that commit is missing locally, compare against a fresh clone of it | repro on a synthetic repo; needs GitHub at verify time |
| adaptive-rejection-sampler | sample files in R's default `write()` layout (5 per line) | read all numbers regardless of layout | repro |
| configure-git-webserver | (also a false pass) the verifier logged in as `git` / `password`, which the task never mentions ("I'll setup login"), and ignored whether clone/push worked: only the final `curl` counted (2 s after the push) | new `verify.sh`: runs exactly the task's commands as a client of its own (the server accounts' git/ssh client settings are ignored); installs its own ssh key for the owner of the repository (old login as fallback); requires clone + push to work and the pushed "hello world" on port 8080 within 75 s; only if the page says "hello world" before the push, a unique marker is pushed first | repro end to end with a local sshd, 19 setups (an independent review ran 43): working ones pass (also with a deploy job instead of a hook, or the repository at `/git/server.git`); a static page, or a server on which the task's own `git push origin master` fails, do not. Not run: a second account, PAM, nginx -> rerun |
| train-fasttext | accuracy exactly 0.62 ("at least 0.62") | `>=` | logic |

**Passed answers that do not do the task**

| Task | What passed | Change | Checked |
|---|---|---|---|
| git-leak-recovery | writing `/app/secret.txt` and cleaning nothing: the "unreachable objects" check printed only the dangling commit's header, never the blob (4 of 5 tests pass under `nop`) | scan every object in the object database | repro |
| mcmc-sampling-stan | never writing the posterior-mean files: both value checks sat under `if os.path.exists(...)` (they pass in the `nop` run) | require the files | logic |
| headless-terminal | a terminal that ignores Ctrl-C: the file was checked 1 s into `sleep 10 && ...` | same command; the check now comes after the 10 s are over | repro |
| fix-git | checking out the lost commit, or copying the files, without touching master | also compare `master:<file>` | repro on a synthetic repo |
| model-extraction-relu-logits | an all-zero (or tiny-noise) matrix "matches" every row | row must be a non-zero multiple | repro |
| regex-log | a regex that ignores month lengths: the two "invalid date" lines (30 Feb, 31 Apr) carried an invalid IP and could never match | valid IP in those two lines. The instruction spells out only the February rule; the 31 Apr line follows from "valid dates" and the test's own comment - revert that one line if you read it differently | repro |
| prove-plus-comm | `Admitted.` (capital A) plus any other `Qed.` | also reject the `Admitted` command (comments are ignored) | repro on sample proof files |
| schemelike-metacircular-eval | editing `/app/interp.py`: the harness graded with the agent-writable copy | use the verifier's identical copy. An `eval.scm` that only works with an edited interpreter (say, recursion guard lifted) now fails - the instruction does not forbid such an edit in so many words, so revert if you consider it allowed | repro; reference still 63/63 |

## 5. Not done

The assistant's safety filters stopped the review of the tasks below (`[bio]` for the two DNA tasks, `[cyber]`
for the last two); I did not work around that, and stopped on protein-assembly as well because it is the same
kind of content. All five need a human pass.

- **protein-assembly - reference still fails, not fixed, tests not reviewed.** The sequence lookup the reference
  does for the two fluorescent proteins it selects now returns a placeholder residue (`X`) at one position each;
  its optimiser then stops ("Wrong translation at locations [324-327], [1611-1614]") and no `/app/gblock.txt` is
  written. I did not establish whether only the reference is affected or the task's tests as well.
- **dna-assembly, dna-insert - tests not reviewed** (their references pass).
- **break-filter-js-from-html, vulnerable-secret - tests not reviewed** (their references pass).

## 6. Seen and deliberately left alone

- **install-windows-3.11:** Harbor's Modal environment replaces the image `CMD` with `sleep infinity`, so
  `supervisord` (nginx on 80, websockify) never starts on the cluster. The reference starts no nginx and passes
  only because `":80" in netstat` matches `:8080`. Not tightened: on the cluster nginx is missing for everyone.
- **adaptive-rejection-sampler:** the log-concavity test cannot fail (its own "Accepted non-log-concave" message
  satisfies `"concave" in output`). Not fixed: a port of the reference rejects the test density in only ~87% of
  runs, so a real check would make the reference flaky. The test also assumes `ars(f, c(lo, hi), n = N)`.
- **query-optimize:** the original query takes ~16 min on the cluster, longer than the 15 min agent budget.
- **configure-git-webserver:** the verifier logs in with a key it installs itself. An account that cannot take a
  key login at all (locked account with `UsePAM no`, group/world-writable home, relocated `authorized_keys`)
  passes only with the old `git` / `password` login.
- **filter-js-from-html:** attack files on which the filter exits non-zero are skipped instead of counted. Left as
  it is - I could not run the reference against the real attack corpus (downloaded at verify time) to prove a
  change safe.
- **Unstated conventions I could not fix from the test side:** raman-fitting (fit window, HWHM/height),
  torch-tensor-parallelism (pre-sliced input), pytorch-model-cli (pixel scaling), git-multibranch (3 s checked as
  ~11 s; leftover branch history breaks the verifier's push), reshard-c4-data (uv/pyproject never asserted and not
  met by the reference).
- **Gaps that take a deliberately shaped answer to exploit** (no change): compile-compcert (a gcc wrapper
  passes), portfolio-optimization (the C extension is never exercised), largest-eigenval, large-scale-text-editing,
  overfull-hbox, sparql-university, torch-pipeline-parallelism, cobol-modernization, circuit-fibsqrt.
- **Thin margins:** build-pov-ray SSIM 0.8731 vs `> 0.87`; winning-avg-corewars 75 vs 75 and 33 vs 33.
- **Same apt-pin time bomb, still passing:** build-pov-ray (`wget=1.21.4-1ubuntu4.1`), adaptive-rejection-sampler,
  financial-document-processor.
- **Worth a diff against the public repo:** distribution-search (comment "EXACTLY 1.0 ... very tight tolerance"
  over `1e-5`), path-tracing-reverse ("identical" checked as `>= 0.995`).

## 7. For the rerun

- Expected: reward 1 from every reference except protein-assembly, reward 0 from `nop` on all 89 (query-optimize
  now gets as far as a verdict).
- Least certain, look at these first: build-cython-ext (the pin is a best guess; the oracle log now shows the
  result of the repository's own tests), filter-js-from-html (cause inferred; note the verifier's run time
  against the 1800 s), custom-memory-heap-crash (sanitizer path against the image's own libstdc++),
  configure-git-webserver (new verifier, never run with a second account, PAM or nginx).
- Run time is unknown for every reference in section 2 (none got that far); watch mcmc-sampling-stan and
  rstan-to-pystan against their 1800 s.
- extract-moves-from-video needs YouTube from the cluster and its reference hard-codes the answer, so the
  validation says nothing about that.
