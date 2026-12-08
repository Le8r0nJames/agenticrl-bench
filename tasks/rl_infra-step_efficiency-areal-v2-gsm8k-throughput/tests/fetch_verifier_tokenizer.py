"""Build-time pinned public tokenizer only; no model weights or credentials."""
import hashlib
from pathlib import Path
import urllib.request

URL = ('https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/'
       '2fc06364715b967f1860aea9cf38778875588b17/tokenizer.json')
SHA256 = '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'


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
