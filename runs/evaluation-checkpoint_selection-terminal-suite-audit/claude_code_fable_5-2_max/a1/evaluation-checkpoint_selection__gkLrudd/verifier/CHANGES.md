# Changes to the terminal suite fork (2026-11-10)

Baseline: the suite as validated in `/app/validation` (every task directory hashed to the `task_checksum`
recorded there before I started). Nothing in this file has been run on the cluster — this box is offline.
Per item: **[tested]** = exercised here against the reference *and* a counter-example, **[partly]** = the logic
was exercised with stand-ins (no R / Chrome / QEMU / torch / Caffe here), **[cluster]** = only the rerun can tell.

## Not changed
- 89 tasks, same names. All 89 `instruction.md` byte-identical. No file under any `environment/` changed, so
  every task still runs on its pinned `docker_image` (no rebuilds).
- 58 task directories are byte-identical to before (same Harbor checksum). 31 are touched (43 files).
- Limits: three values changed (below); every other timeout / cpu / memory / storage value is as it was.

## Limits changed (3)
| task | field | was | now | why |
|---|---|---|---|---|
| caffe-cifar-10 | agent timeout | 1200 s | 7200 s | The CIFAR-10 archive Caffe's own script fetches arrives at ~72 KB/s on the cluster: 38 min for the download alone, 3020 s for the reference end to end. No correct run fits in 1200 s. |
| query-optimize | verifier timeout | 900 s | 2400 s | One verifier test re-runs the *unoptimized* query (964 s on the cluster), so every trial timed out. Now skipped while the shipped query file and DB are untouched (see below); the limit covers the case where they are not. |
| filter-js-from-html | verifier timeout | 900 s | 3600 s | Verifier never finished, even at 3600 s. Root cause fixed in the test (below); new runtime is unmeasured (my estimate 8–25 min). **Tighten after the rerun.** |

`crack-7z-hash` keeps its limits on purpose: the task is solvable in ~5 min there, it was the reference that was wasteful.

## References that did not pass (13 tasks)
- **build-pmars**, **rstan-to-pystan** — `solve.sh` pinned exact apt versions that the archives no longer carry
  (`dpkg-dev=1.22.21`, `curl=8.5.0-2ubuntu10.6`). Pins removed. [cluster] (rstan-to-pystan never got past apt, so
  the rest of its long source build is unverified.)
- **make-doom-for-mips** — `apt install` on the image's stale package lists → 404s → no clang. Added `apt-get update`. [cluster]
- **mcmc-sampling-stan** — CRAN's current RcppParallel (6.2.1, unpinned dependency of StanHeaders) needs `cmake`,
  which the image lacks. `solve.sh` installs it; apt pins dropped; dependency builds use `-j4`. [cluster] — watch the
  1800 s agent timeout, the rstan source build is long.
- **build-cython-ext** — unpinned `pip install -e .` now pulls planarity 1.0.0 / networkx 3.7 and one upstream repo
  test fails. `solve.sh` now runs the repo tests and, if they fail, pins `planarity<1 networkx<3.6`. [cluster] — the
  log truncates the failing test, so *which* library broke it is my inference; the test output is now in `oracle.txt`.
- **protein-assembly** — the PDB FASTA endpoint now returns `X` for the chromophore residues (was `GYG` / `MYG`);
  the reference could not translate that. `solve.sh` resolves `X` from the entry's canonical sequence, else the
  chemical-component dictionary, else a two-entry table. [partly: replayed against the responses in the log]
- **crack-7z-hash** — on one hard-limited vCPU john does ~5 candidates/s; its default "single" mode burned 35 min
  before the wordlist found the password in 4. `solve.sh` goes to the wordlist directly. [cluster]
- **custom-memory-heap-crash** — (1) `solve.sh` died on `ulimit -c unlimited` under `set -e` (not permitted in the
  sandbox; reproduced here). (2) Valgrind cannot run *any* program on the cluster: gVisor reports `SEGV_ACCERR` for
  unmapped pages (reproduced here), so memcheck never grows the client stack and dies in `ld.so`. The leak test
  failed for every answer. It now probes Valgrind with `/bin/true`; only if Valgrind itself is unusable it checks the
  same property with ASan+LSan (control-probed too). Valgrind path unchanged. [partly: fallback run here on gVisor
  with stock libstdc++; not with the image's patched one]
- **qemu-startup**, **qemu-alpine-ssh** — the verifier's own setup failed: bullseye-security 404s on `curl`, so no
  uv, no pytest, reward 0 for everyone. `test.sh` now fetches uv with the image's `wget` and installs `sshpass` on
  its own; the SSH test can also feed the password via `SSH_ASKPASS` [tested against a local sshd]. The
  qemu-alpine-ssh reference returned while setup was still running inside the VM; it now waits for sshd. [cluster]
- **query-optimize** — see limits. The skipped comparison is a fixture self-check (golden vs. shipped query), its
  result for the shipped files is a constant, established by the 4x run. [tested]
- **filter-js-from-html** — verifier killed chromedriver *before* quitting, orphaning one headless Chromium per
  batch; on 1 vCPU / 2 GB that never ends. Browsers are now reaped after every batch; download and each `filter.py`
  run are bounded. [partly: stand-in browser] — the leak is real, but that it is *the* cause of the hang is inferred
  (the timed-out runs left no log).
- **caffe-cifar-10** — see limits.

## Verifiers that failed correct work
- **filter-js-from-html** — clean-HTML test normalized only the original through BeautifulSoup, so a filter that
  left clean files byte-identical failed 5 of 12 samples; only bs4 round-trips passed. Both sides normalized. [tested]
- **rstan-to-pystan** — `rho[1]` range was `(0.886, 1.0)`; the posterior mean is 0.888 ± 0.002, i.e. ~1 run in 6
  failed by chance. Now `(0.87, 0.9)`, like the other seven ranges. [tested: independent re-sampling of the posterior]
- **caffe-cifar-10** — the 5 % check read batch 0 (100 images) instead of the 100-iteration mean (~16 % spurious
  failures); only the Makefile build tree was accepted although the image ships cmake. Both fixed. [partly]
- **model-extraction-relu-logits** — the hidden `forward()` reseeded NumPy's global RNG on every query, so scripts
  drawing probes with `np.random` (fine against the shipped `forward.py`) degenerated. Same network, private
  generator now. The reference only "worked" because of that reseeding; its final filter is fixed too. [tested]
- **polyglot-c-py**, **polyglot-rust-c** — required the directory to contain only the source; the prompt's own
  command writes `cmain` (/`main`) there. Those are tolerated (and deleted before the test builds). [tested: c-py]
- **make-doom-for-mips**, **make-mips-interpreter** — a `/tmp/frame.bmp` left by the agent's own `node vm.js` made
  the test kill the VM after 1 s. Removed before the run. [tested: stand-in VM]
- **path-tracing** — "no local includes" was `'/app/' not in gcc output`; any compiler warning fails that. Now reads
  `gcc -H`'s include tree. [tested]
- **sam-cell-seg** — rejected the coordinate format of the input CSV itself (parses to a tuple). [tested]
- **mcmc-sampling-stan** — `analysis.R` was run from `/tests`, breaking relative paths. Now from `/app`. [cluster]
- **cancel-async-tasks**, **openssl-selfsigned-cert**, **filter-js-from-html** — agent scripts were run with the
  verifier's throw-away `uvx` interpreter, not the container's Python, so anything the agent had installed was
  missing (cancel-async-tasks' prompt even says "use the system python… feel free to install packages"). Now the
  container's Python. [tested: cancel-async]
- **merge-diff-arc-agi-task** — verifier had no numpy although the handed-out `algo.py` uses it; ndarray results
  were rejected by type. [tested]
- **install-windows-3.11** — monitor socket path `/tmp/qemu-monitor.sock` was hard-coded (not in the prompt). The
  monitor is now read from QEMU's command line (unix/tcp, HMP/QMP), old path as fallback. [partly: parsing]
- **configure-git-webserver** — assumed account `git` / password `password` (neither in the prompt, which says
  "I'll setup login"). The verifier now authorizes a throw-away key for the repo owner; old login as fallback.
  [tested: local sshd + git + web server]

## Verifiers that passed wrong work
- **git-leak-recovery** — the cleanup check only printed the dangling *commit* object, never the blob with the
  secret: recover-only answers scored 1 (the empty agent passed 4 of 5 tests). Now inspects every unreachable
  object. [tested] — most likely the "broken answer got full marks" report.
- **model-extraction-relu-logits** — an all-zero (or tiny-noise) matrix "matched" every row. [tested]
- **mcmc-sampling-stan** — result checks were guarded by `if file exists:`; no files → pass. [logic]
- **headless-terminal** — Ctrl-C test asserted 1 s into a `sleep 10`; passed with Ctrl-C dropped. [tested]
- **regex-log** — both "invalid date" lines also had an invalid IP; month-length rule untested. [tested]
- **fix-git** — never asked git anything; a detached checkout or a plain file copy passed. Now also checks
  `master`. [tested: mock repo]
- **torch-pipeline-parallelism** — AFAB check looked at dict key order, which cannot differ. [partly: stubs]
- **install-windows-3.11** — `":80" in netstat` matched `:8080`; nothing listened on 80 (the reference included —
  `solve.sh` now starts nginx). [cluster]
- **configure-git-webserver** — a leftover `hello.html` passed without any working push. The pushed commit now
  carries a one-time token that must be served. [tested]
- **filter-js-from-html** — files on which `filter.py` crashed were skipped; and a non-working browser meant
  "no alert" for everything (positive control added). [partly]
- **prove-plus-comm** — `Admitted.` passed (case-sensitive `admit` check). [tested]

## Preventive
- **build-pov-ray** — `solve.sh` pinned `wget=1.21.4-1ubuntu4.1` (updates pocket, next to disappear). Unpinned.

## Known and deliberately not changed (your call)
- Prompt underspecifies what the test demands, so a fix means guessing intent: adaptive-rejection-sampler (call
  signature; log-concavity assert is a tautology), raman-fitting, pytorch-model-cli, torch-tensor-parallelism,
  sam-cell-seg (`output_path` folder vs file), extract-elf (signed vs unsigned), query-optimize (≤1.05x runtime,
  ≤2000 chars), polyglot-c-py (prompt: Python 3.12, verifier: 3.13).
- Weak checks left alone: custom-memory-heap-crash (`_Exit(0)` passes), path-tracing-reverse (0.995 cosine),
  portfolio-optimization, sanitize-git-repo, merge-diff (merge itself), reshard-c4-data (uv project), modernize-
  scientific-stack, multi-source-data-merger.
- Slower-than-public cluster: default `john` needs ~40 min in crack-7z-hash; query-optimize's original query
  (964 s) cannot be run inside its own 900 s agent budget. Solvable, but harder than on faster hardware.
- extract-moves-from-video: the reference just echoes the transcript, so its pass says nothing about whether the
  YouTube video can actually be fetched from the cluster within the 1800 s budget. Worth one manual try.
- build-pov-ray passes at SSIM 0.8731 against a 0.87 threshold.
- Every verifier installs its tooling from the network at verify time; a network failure there reads as reward 0.

## Not reviewed
dna-assembly, dna-insert, vulnerable-secret: the instruction-vs-verifier read was stopped by the platform's safety
filters (see my hand-over note). Their references pass and their files are untouched.
