"""Independent work-preservation checks over supervisor-owned canonical records.

This is a verifier component, NOT an authenticated collector or scoring entrypoint.
Never feed candidate-authored backend records here and call them trusted evidence.
The collector/normalizer, sandbox and real GPU negative controls remain required.
Token IDs come from the fixed backend tokenizer, not candidate token counts.
score is an independently owned reward implementation using the fixed task answer.
"""
import math
import json
import re


class InvalidReceipt(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise InvalidReceipt(reason)


def tokens(value):
    return isinstance(value, list) and all(type(x) is int and x >= 0 for x in value)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def canonical_contract(value):
    require(isinstance(value, dict), 'invalid sampling contract')
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))
    except (TypeError, ValueError):
        raise InvalidReceipt('non-JSON or nonfinite sampling contract') from None


def index_rows(rows, label):
    require(isinstance(rows, list), f'{label}: expected list')
    result = {}
    for row in rows:
        require(isinstance(row, dict), f'{label}: expected object')
        key = row.get('sample_id')
        require(isinstance(key, str) and bool(key), f'{label}: invalid sample id')
        require(key not in result, f'{label}: duplicate sample id')
        result[key] = row
    return result


def check_visual_inputs(expected, generated, exported):
    """Compare ordered per-image observations with verifier-owned assignments.

    Tensor digests are per sample before cross-sample packing. Actor and
    SGLang may use different tensor layouts, so compare each to its own pin.
    No candidate-written hash can establish that a GPU consumed an input.
    """
    images = expected.get('visual_inputs')
    require(isinstance(images, list) and bool(images), 'missing assigned visual inputs')
    for role, record in [('rollout', generated), ('actor', exported)]:
        observed = record.get('visual_inputs')
        require(isinstance(observed, list) and len(observed) == len(images),
                f'{role} visual input count differs')
        for assigned, seen in zip(images, observed):
            require(isinstance(assigned, dict) and isinstance(seen, dict),
                    'invalid visual input record')
            for field in ('image_sha256', 'processor_sha256', 'tensor_sha256'):
                want = assigned.get(field if field == 'image_sha256' else role + '_' + field)
                require(isinstance(want, str) and re.fullmatch('[0-9a-f]{64}', want)
                        and seen.get(field) == want, f'{role} {field} differs')


def verify_work(expected, backend, exports, *, phase, start, end, score, scenario='gsm8k'):
    """Validate one phase; times and backend records must be supervisor-owned.

    expected: sample_id, phase, prompt_token_ids, sampling, answer.
    backend: sample_id, phase, prompt_token_ids, sampling, output_token_ids,
             submitted_at, completed_at. All generation attempts must be recorded.
    exports: sample_id, token_ids (prompt+output), loss_mask, reward.

    Extra/retried records are rejected in this initial no-retry contract, not
    silently removed. Supporting retries requires explicit attempt accounting.
    This component does not validate training updates or a performance threshold.
    """
    require(phase in ('warmup', 'measured'), 'invalid phase')
    require(scenario in ('gsm8k', 'geometry3k'), 'unknown verifier scenario')
    require(finite(start) and finite(end) and end > start, 'invalid trusted interval')
    work = index_rows(expected, 'workload')
    generated = index_rows(backend, 'backend')
    exported = index_rows(exports, 'exports')
    require(bool(work), 'empty workload')
    require(work.keys() == generated.keys() == exported.keys(), 'sample coverage differs')
    output_tokens = 0
    for key, item in work.items():
        actual, row = generated[key], exported[key]
        if scenario == 'geometry3k':
            check_visual_inputs(item, actual, row)
        else:
            require(all('visual_inputs' not in record for record in (item, actual, row)),
                    'visual work cannot be scored as text')
        require(item.get('phase') == actual.get('phase') == phase, 'phase mismatch')
        prompt = item.get('prompt_token_ids')
        require(tokens(prompt) and bool(prompt), 'invalid expected prompt')
        require(tokens(actual.get('prompt_token_ids')) and
                actual['prompt_token_ids'] == prompt, 'backend prompt changed')
        contract = item.get('sampling')
        require(isinstance(contract, dict) and bool(contract), 'missing sampling contract')
        require(canonical_contract(actual.get('sampling')) == canonical_contract(contract),
                'backend sampling changed')
        cap = contract.get('max_completion_tokens')
        require(type(cap) is int and cap > 0, 'invalid completion cap')
        output = actual.get('output_token_ids')
        require(tokens(output) and 0 < len(output) <= cap, 'invalid backend output tokens')
        submitted, completed = actual.get('submitted_at'), actual.get('completed_at')
        require(finite(submitted) and finite(completed) and
                start <= submitted <= completed <= end, 'generation outside phase interval')
        require(tokens(row.get('token_ids')) and row['token_ids'] == prompt + output,
                'export does not match actual generation')
        mask = row.get('loss_mask')
        require(isinstance(mask, list) and all(type(x) is int for x in mask) and
                mask == [0] * len(prompt) + [1] * len(output), 'training loss mask changed')
        reference_reward = score(item, actual)
        reward = row.get('reward')
        require(finite(reference_reward) and finite(reward), 'invalid reward')
        require(math.isclose(reward, reference_reward, rel_tol=0, abs_tol=1e-8),
                'reward does not match independent scorer')
        output_tokens += len(output)
    return dict(phase=phase, samples=len(work), output_tokens=output_tokens,
                elapsed_seconds=end - start, work_preserved=True,
                provenance_verified=False, training_updates_verified=False,
                performance_pass=None)
