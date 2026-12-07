"""Build-time pinned public tokenizer only; no model weights or credentials."""
import hashlib
from pathlib import Path
import urllib.request

URL = ('https://huggingface.co/Qwen/Qwen3-0.6B/resolve/'
       'c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json')
SHA256 = 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'


def main():
    target = Path('/opt/verifier/tokenizer.json')
    with urllib.request.urlopen(URL, timeout=120) as response:
        raw = response.read(32 * 1024**2 + 1)
    if len(raw) > 32 * 1024**2 or hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError('public tokenizer hash/size differs')
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as stream:
        stream.write(raw)
    target.chmod(0o444)


if __name__ == '__main__':
    main()
