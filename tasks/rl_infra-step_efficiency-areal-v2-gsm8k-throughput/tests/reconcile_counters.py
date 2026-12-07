"""Diagnostic reconciliation only; matching totals do not prove identity."""
import argparse
import json
from pathlib import Path

from backend_metrics_delta import delta, parse


def reconcile(audit, counters):
    values = counters['deltas']
    requests = values['sglang:num_requests_total']
    tokens = values['sglang:generation_tokens_total']
    return {
        'expected_samples': audit['expected'],
        'exported_samples': audit['actual'],
        'backend_requests': requests,
        'expected_minus_backend_requests': audit['expected'] - requests,
        'backend_minus_exported_samples': requests - audit['actual'],
        'backend_generation_tokens': tokens,
        'exported_loss_mask_one_tokens': audit['output_tokens'],
        'backend_minus_exported_tokens': tokens - audit['output_tokens'],
        'export_coverage_pass': audit['coverage_pass'],
        'request_identity_verified': False,
        'causal_localization_verified': False,
        'caveat': ('Counters can include retries or unrelated traffic and exporter lag. '
                   'Equal totals cannot rule out substituted or duplicated requests.'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    args = parser.parse_args()
    result = reconcile(json.loads(args.audit.read_text()),
                       delta(parse(args.before.read_text()), parse(args.after.read_text())))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
