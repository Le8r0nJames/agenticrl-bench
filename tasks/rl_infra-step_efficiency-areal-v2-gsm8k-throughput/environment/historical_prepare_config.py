"""Auxiliary FSDP separation recipe. NOT the colocated task configuration."""
"""Generate identical candidate configs from the fixed public base recipe.

Requires PyYAML. Does not fetch code, install dependencies or submit GPU jobs.
MODEL_DIR/DATA_DIR must contain the pinned public snapshots in provenance.json.
"""
import argparse
import hashlib
import pathlib

import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', help='Compatibility argument; recipe never read from candidate checkout')
    p.add_argument('--model-dir', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--output-root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--mode', choices=['train', 'eval'], default='train')
    args = p.parse_args()
    for value in (args.model_dir, args.data_dir, args.output_root):
        if not pathlib.Path(value).is_absolute():
            p.error('asset and output paths must be absolute')
    # Frozen from e52cf9d1:examples/math/gsm8k_grpo.yaml. Never invoke Git on an
    # agent-controlled checkout (config/hooks/filters are not trusted inputs).
    # This also permits executing a measured source snapshot without .git.
    raw = pathlib.Path(__file__).with_name('base-gsm8k-grpo.yaml').read_bytes()
    if hashlib.sha256(raw).hexdigest() != 'b4f13b0307f4dea393fd5400a810e7fa4c6941507b54539eea0c75a27b6cc66a':
        raise ValueError('fixed benchmark recipe identity differs')
    cfg = yaml.safe_load(raw)
    cfg.update(experiment_name='gsm8k-throughput-2b300', trial_name='fresh',
               total_train_steps=3, allocation_mode='fsdp[actor]:d1p1t1|sglang[rollout]:d1p1t1')
    cfg['cluster'].update(n_nodes=1, n_gpus_per_node=2, fileroot=args.output_root)
    cfg['cluster']['name_resolve']['nfs_record_root'] = args.output_root + '/names'
    cfg['scheduler']['type'] = 'ray'
    # Public base implements packed SDPA with per-sequence boundaries. Use the
    # built-in backend equally in both arms rather than fetching unpinned FA2
    # kernels at runtime. This is a new calibration recipe, not historical parity.
    cfg['actor'].update(_version='v2', backend='fsdp:d1p1t1', path=args.model_dir,
                        attn_impl='sdpa', workers_ready_timeout=300.0)
    cfg['rollout'].update(_version='v2', backend='sglang:d1p1t1',
                          max_concurrent_rollouts=1024, dump_to_file=True,
                          max_head_offpolicyness=1, workers_ready_timeout=300.0)
    # r17 eval worker became ready ~32.5s after launch, past the default 30s.
    # Startup is outside phase timing. Apply the same allowance to both arms.
    # The inherited FA3 backend supports SM80-90, not B300 SM103.
    # Apply the same hardware adaptation to base and head.
    cfg['sglang']['attention_backend'] = 'flashinfer'
    cfg['sglang']['enable_metrics'] = True
    cfg['gconfig'].update(n_samples=8, max_new_tokens=4096, max_tokens=8192,
                          top_p=1.0, temperature=1.0)
    cfg['train_dataset'].update(path=args.data_dir, batch_size=128, num_workers=0)
    cfg['valid_dataset'].update(path=args.data_dir, batch_size=128, num_workers=0)
    cfg['valid_dataset'].update(shuffle=False, drop_last=False)
    cfg['eval_gconfig'] = dict(cfg['gconfig'])
    cfg['eval_gconfig']['reward_normalization'] = False
    cfg['evaluator'].update(eval_before_train=args.mode == 'eval', freq_epochs=None,
                            freq_steps=None, freq_secs=None)
    cfg['ref'] = None
    # Pool count deliberately absent: base has no such field; head defaults to 8.
    with open(args.output, 'x') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


if __name__ == '__main__':
    main()
