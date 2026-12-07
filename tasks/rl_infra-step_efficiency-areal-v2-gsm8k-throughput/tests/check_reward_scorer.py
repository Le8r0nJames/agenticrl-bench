"""CPU-only real-library scorer check, run at image build and acceptance."""
import argparse
import json

from reward_scorer import make_scorer

TOKENIZER_SHA256 = 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'


def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument('--tokenizer', default='/opt/verifier/tokenizer.json')
    args = parser.parse_args()
    scorer = make_scorer(args.tokenizer, expected_sha256=TOKENIZER_SHA256)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    results = []
    for completion, answer, expected in [(r'Answer: \boxed{42}.', '42', 1.),
                                        (r'Answer: \boxed{41}.', '42', 0.),
                                        ('No answer', '42', 0.),
                                        (r'<think>\boxed{42}</think>Final answer truncated', '42', 0.),
                                        (r'<think>\boxed{41}</think>\boxed{42}', '42', 1.),
                                        (r'<think>\boxed{42}', '42', 0.)]:
        actual = scorer({'answer': answer}, {'output_token_ids': tokenizer.encode(
            completion, add_special_tokens=False).ids})
        if actual != expected:
            raise ValueError('independent reward fixture differs')
        results.append(actual)
    print(json.dumps(dict(rewards=results, tokenizer_sha256=TOKENIZER_SHA256,
                          gpu_used=False, actual_trajectory_parity_verified=False)))


if __name__ == '__main__':
    main()
