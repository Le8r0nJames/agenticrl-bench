"""One fresh base/head arm; orchestrator runs A,B,B,A sequentially.

No AReaL source patch or historical gsm_pool_probe hooks. GPU validation pending.
The measured interval includes result collection/RTensor release, not startup,
explicit warmup or teardown. Group coverage is NOT sample coverage.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener


def snapshot_backend_metrics(server_infos, directory, label):
    """Raw server counters outside timing; not trusted request-level evidence.

    Counters may be exporter-lagged. Preserve the exposition rather than claiming
    that its difference proves exact sample or backend-token coverage.
    """
    opener = build_opener(ProxyHandler({}))
    paths = []
    for index, info in enumerate(server_infos):
        host = f'[{info.host}]' if ':' in info.host else info.host
        url = f'http://{host}:{info.port}/metrics'
        with opener.open(url, timeout=10) as response:
            raw = response.read().decode('utf-8')
        path = directory / f'{label}-backend-{index}.prom'
        with path.open('x') as output:
            output.write(raw)
        paths.append(path.name)
    if not paths:
        raise RuntimeError('No backend metrics endpoint: cannot retain calibration evidence')
    return paths


def drain_window(controller, actor, items, workflow, kwargs, samples, window, drain):
    if window < 1 or drain < 1 or samples < 1:
        raise ValueError('positive window, drain and samples required')
    submitted = completed = rejected = 0
    pending = []
    task_ids = []
    digest = hashlib.sha256()
    start = time.perf_counter()
    while completed < len(items):
        while submitted < len(items) and len(pending) < window:
            item = items[submitted]
            digest.update(json.dumps(item, sort_keys=True, default=str).encode() + b'\n')
            task = controller.submit(item, workflow, kwargs, group_size=samples,
                                     is_eval=True, reward_normalization=False,
                                     drop_incomplete_group=False)
            pending.append(task)
            task_ids.append(task)
            submitted += 1
        # Match result to submitted task, not to completion position. This FIFO
        # draining policy is fixed in both arms, and its cost stays inside timing.
        for task in pending[:drain]:
            result = controller.wait_for_task(task, timeout=600)
            rejected += result is None
            actor.clear_batches([result])
            completed += 1
        del pending[:drain]
    return dict(groups_expected=len(items), groups_submitted=submitted,
                groups_completed=completed, groups_rejected=rejected,
                samples_expected=len(items) * samples,
                seconds=time.perf_counter() - start, input_sha256=digest.hexdigest(),
                task_ids=task_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--groups', type=int, default=1319)
    parser.add_argument('--warmup-groups', type=int, default=128)
    parser.add_argument('--window', type=int, default=128)
    parser.add_argument('--drain', type=int, default=16)
    args = parser.parse_args()
    if args.groups < 1 or args.warmup_groups < 1:
        parser.error('measured and warmup groups must be positive')
    from areal import PPOTrainer
    from areal.api.cli_args import GRPOConfig, load_expr_config
    from areal.dataset import get_custom_dataset
    from areal.utils.hf_utils import load_hf_tokenizer

    cfg, _ = load_expr_config(['--config', args.config], GRPOConfig)
    tok = load_hf_tokenizer(cfg.tokenizer_path)
    train = get_custom_dataset(split='train', dataset_config=cfg.train_dataset, tokenizer=tok)
    valid = get_custom_dataset(split='test', dataset_config=cfg.valid_dataset, tokenizer=tok)
    with Path(args.output).open('x', buffering=1) as output:
        with PPOTrainer(cfg, train_dataset=train, valid_dataset=valid) as trainer:
            wf = 'areal.workflow.openai.math_agent.MathAgent'
            kwargs = dict(temperature=0.6, top_p=cfg.gconfig.top_p,
                          max_tokens=cfg.gconfig.max_tokens,
                          max_completion_tokens=cfg.gconfig.max_new_tokens)
            if trainer._requires_proxy_workflow(wf):
                trainer._ensure_proxy_started()
            kwargs = trainer._maybe_inject_r3_workflow_kwargs(wf, kwargs)

            def collect(workflow, workflow_kwargs):
                items = [item for batch in trainer.valid_dataloader for item in batch]
                if len(items) < max(args.groups, args.warmup_groups):
                    raise ValueError('dataset shorter than requested workload')
                for phase, count in [('warmup', args.warmup_groups), ('measured', args.groups)]:
                    before = snapshot_backend_metrics(
                        trainer.eval_rollout.server_infos, Path(args.output).parent,
                        phase + '-before')
                    result = drain_window(trainer.eval_rollout, trainer.actor,
                                          items[:count], workflow, workflow_kwargs,
                                          cfg.eval_gconfig.n_samples, args.window, args.drain)
                    after = snapshot_backend_metrics(
                        trainer.eval_rollout.server_infos, Path(args.output).parent,
                        phase + '-after')
                    result.update(phase=phase, optimizer_updates=0,
                                  sample_audit_complete=False,
                                  backend_metrics_before=before,
                                  backend_metrics_after=after,
                                  backend_metrics_excluded_from_timer=True)
                    output.write(json.dumps(result) + '\n')
                    if result['groups_rejected']:
                        raise RuntimeError('rejected groups invalidate the arm')

            trainer._collect_eval_results = collect
            if not trainer._evaluate_before_train(wf, kwargs):
                raise RuntimeError('evaluation skipped')


if __name__ == '__main__':
    main()
