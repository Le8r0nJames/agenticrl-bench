"""Offline GSM8K export reconciliation, not independent backend attestation.

For this pinned single-turn eval recipe only: unshuffled first-N test questions,
eight samples, no reward normalization. Decoded text cannot prove original token
IDs or loss-mask positions; re-encoding mismatches are reported separately.
"""
import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path

from audit_samples import audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--summary', type=Path, required=True)
    p.add_argument('--dump-root', type=Path, required=True)
    p.add_argument('--phase', choices=['warmup', 'measured'], required=True)
    p.add_argument('--model-dir', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--score-view', choices=['assistant', 'raw'], default='assistant',
                   help='raw is diagnostic only: MathAgent scores parsed assistant content')
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('refuse to overwrite audit')
    from datasets import load_dataset
    from math_verify import parse, verify
    from transformers import AutoTokenizer
    from sglang.srt.parser.reasoning_parser import ReasoningParser
    dataset = load_dataset(args.data_dir, name='main', split='test')
    if len(dataset) != 1319:
        raise ValueError('expected complete pinned GSM8K test split')
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    phases = [json.loads(line) for line in args.summary.read_text().splitlines()]
    phase, = [item for item in phases if item['phase'] == args.phase]
    mapping = {task: index for index, task in enumerate(phase['task_ids'])}
    rows = []
    for path in sorted(args.dump_root.rglob('*.jsonl')):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['task_id'] in mapping:
                rows.append(row)
    coverage = audit(phase, rows)
    if not coverage['coverage_pass']:
        raise ValueError('sample coverage must pass before content reconciliation')
    expected = {}
    for task, index in mapping.items():
        item = dataset[index]
        messages = [dict(role='user', content=item['question'] +
                        '\nPlease put your final answer within \\boxed{}.')]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=True)
        expected[task] = (prompt, len(tokenizer.encode(prompt, add_special_tokens=False)),
                          parse(item['answer']))
    errors = Counter()
    examples = []
    reward_sum = reencoded_mismatches = 0
    for row in rows:
        prompt, prompt_len, gold = expected[row['task_id']]
        content = row['completion']
        if args.score_view == 'assistant':
            # The proxy removes trailing stop tokens before split_reasoning;
            # text-only exports cannot recover original token IDs. For this
            # fixed Qwen tokenizer, remove complete EOS/pad strings only.
            stops = {tokenizer.eos_token, tokenizer.pad_token} - {None, ''}
            while any(content.endswith(stop) for stop in stops):
                stop = next(stop for stop in stops if content.endswith(stop))
                content = content[:-len(stop)]
            parser = ReasoningParser(model_type='qwen3', stream_reasoning=False,
                                     force_reasoning=False)
            lead = len(content) - len(content.lstrip('\n'))
            if lead and content[lead:].startswith('<think>'):
                content = content[lead:]
            _, content = parser.parse_non_stream(content)
            content = content or ''
        reward = float(verify(parse(content), gold))
        reward_sum += reward
        tokens = sum(pair[1] for pair in row['version_rle'])
        checks = dict(prompt=row['prompt'] == prompt,
                      prompt_len=row['prompt_len'] == prompt_len,
                      reward=row['reward'] == reward,
                      original_reward=row['original_reward'] == reward,
                      exported_length=row['seqlen'] - row['prompt_len'] == tokens,
                      completion_cap=0 < tokens <= 4096)
        failed = [name for name, ok in checks.items() if not ok]
        errors.update(failed)
        if failed and len(examples) < 20:
            examples.append(dict(task_id=row['task_id'], sample_idx=row['sample_idx'],
                                 failed=failed))
        reencoded_mismatches += len(tokenizer.encode(row['completion'],
                                      add_special_tokens=False)) != tokens
    result = dict(phase=args.phase, samples=len(rows), coverage=coverage,
                  mismatch_counts=dict(errors), mismatch_examples=examples,
                  recomputed_reward_mean=reward_sum / len(rows),
                  completion_reencoding_mismatches=reencoded_mismatches,
                  export_semantics_pass=not errors,
                  math_verify_version=importlib.metadata.version('math-verify'),
                  score_view=args.score_view,
                  reasoning_parser='qwen3' if args.score_view == 'assistant' else None,
                  backend_identity_verified=False, loss_mask_positions_verified=False,
                  scope='Pinned single-turn export text and length consistency; no trusted backend attestation')
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(json.dumps(result, allow_nan=False))
    raise SystemExit(0 if not errors else 1)


if __name__ == '__main__':
    main()
