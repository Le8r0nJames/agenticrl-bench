"""Copy an explicitly selected, hash-pinned resolved full-GRPO recipe.

No workload defaults, backend substitution, asset replacement or GPU work.
This validates declarations, NOT actual placement or runtime compatibility.
"""
import argparse
import hashlib
from pathlib import Path
import yaml
from validate_training_config import validate_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--approved-recipe', required=True, type=Path)
    p.add_argument('--recipe-sha256', required=True)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    raw = args.approved_recipe.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.recipe_sha256:
        p.error('recipe hash mismatch')
    validate_config(yaml.safe_load(raw))
    # Preserve EVERY field; changing even paths requires a new reviewed recipe.
    with args.output.open('xb') as stream:
        stream.write(raw)
    print('Resolved configuration scope checked; GPU compatibility not validated.')


if __name__ == '__main__':
    main()
