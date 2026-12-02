---
name: eval-box-is-modal-gvisor
description: The /app dev box is itself a Modal gVisor sandbox (like the eval cluster) - what can and cannot be reproduced locally
metadata:
  node_type: memory
  type: reference
  originSessionId: 1cdd8ea1-d776-46a4-adc1-517e546fd182
  modified: 2026-11-10T17:42:35.298Z
---

The dev box used for `/app` (`uname`: `Linux modal 4.19.0-gvisor`) is a Modal gVisor sandbox, i.e. the same kind
of sandbox the eval cluster runs tasks in (`harbor run -e modal`). Cluster-specific sandbox behaviour can therefore
be reproduced here, e.g. (verified 2026-11-10): `ulimit -c unlimited` fails with "Operation not permitted";
faults on unmapped pages are reported as `SEGV_ACCERR` (which is why Valgrind cannot run there); ASan/LSan work.

- Offline: no network, no Docker, so task images cannot be built or run.
- Available: python3.12 with pytest, bs4, numpy, pandas, PIL; gcc/g++ 12 with sanitizers; git, tmux, sshd
  (can run as non-root on a high port), node, curl, sqlite3.
- Not available: R, coqc, QEMU, Chrome/selenium, torch, valgrind, expect, socat, rustc, docker.
- Harbor 0.23 source is readable at `/opt/harbor/lib/python3.12/site-packages/harbor` (run its Python with
  `/opt/harbor/bin/python`). Notable: the Modal environment replaces the image's CMD/ENTRYPOINT with
  `sleep infinity`; verifier commands run as `bash -c "(/tests/test.sh) > /logs/verifier/test-stdout.txt 2>&1"`;
  the log is only downloaded if the verifier finishes (a verifier timeout leaves no log).
- `python -m py_compile` on files inside `/app/suite` leaves `__pycache__` dirs that would be uploaded with the
  tests and change the task checksum - use `python -B` / `compile()` instead and check for strays.
