#!/usr/bin/env bash
set -euo pipefail
# Separate CPU verifier. Never fall back to a candidate-provided report.
exec python3 -I /tests/entrypoint.py --output /logs/verifier
