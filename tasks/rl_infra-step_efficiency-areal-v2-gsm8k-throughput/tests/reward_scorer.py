"""Verifier-owned GSM8K scorer; does not import the candidate AReaL checkout.

Matches fixed base MathAgent's parse(completion), parse(answer), verify order.
Caller supplies the pinned tokenizer hash from trusted asset metadata, not the
submitted evidence. Raw backend output IDs, not candidate text, are decoded.
"""
import hashlib
from importlib.metadata import version
from pathlib import Path


def visible_qwen3_content(text):
    """Pinned SGLang 0.5.10.post1 non-stream Qwen3 semantics, tools absent.

    This workload has force_reasoning=False, no previous assistant content and
    default qwen parser. A different protocol requires a separately tested scorer.
    Do not award credit for boxed answers present only inside reasoning.
    """
    if '<think>' not in text:
        return text
    processed = text.replace('<think>', '').strip()
    if '</think>' not in processed:
        return ''
    return processed.split('</think>', 1)[1].strip()


def make_scorer(tokenizer_file, *, expected_sha256):
    if version('math-verify') != '0.8.0' or version('tokenizers') != '0.22.2':
        raise ValueError('verifier scorer dependency versions differ')
    raw = Path(tokenizer_file).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('tokenizer asset identity differs')
    from tokenizers import Tokenizer
    from math_verify import parse, verify
    tokenizer = Tokenizer.from_str(raw.decode())

    def score(expected, actual):
        ids = actual['output_token_ids']
        if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError('invalid backend output IDs')
        # Unknown IDs must not silently disappear in decoding.
        if any(tokenizer.id_to_token(x) is None for x in ids):
            raise ValueError('output token outside fixed vocabulary')
        completion = visible_qwen3_content(tokenizer.decode(ids, skip_special_tokens=True))
        return float(verify(parse(completion), parse(expected['answer'])))

    return score
