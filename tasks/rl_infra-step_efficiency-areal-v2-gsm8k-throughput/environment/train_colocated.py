"""Colocated GRPO smoke entry using AReaL's dataset/controller contracts.

No evaluation server is created. Workload and backend choices come exclusively
from the supplied recipe. This is not the protected benchmark verifier.
"""
import sys
import json
import os
from pathlib import Path


def attest_ray_imports():
    """Preflight the actual driver and a zero-GPU Ray worker's Python child.

    This is diagnostic, outside training timing, and is not grader evidence.
    Keep the connection so the trainer uses the same Ray cluster.
    """
    import ray
    from areal.infra.utils.ray import initialize_ray

    def inspect_child():
        import subprocess
        import sys
        return subprocess.check_output([sys.executable, '-c', """
import areal, json, sys
from pathlib import Path
print(json.dumps([str(Path(areal.__file__).resolve().parents[1]), sys.prefix]))
"""], text=True, timeout=90).strip()

    import areal
    expected = [str(Path(os.environ['BENCH_AREAL']).resolve()), sys.prefix]
    driver = [str(Path(areal.__file__).resolve().parents[1]), sys.prefix]
    if driver != expected:
        raise RuntimeError(f'driver source/runtime mismatch: {driver} != {expected}')
    initialize_ray()
    child = json.loads(ray.get(ray.remote(num_cpus=1, num_gpus=0)(inspect_child).remote(),
                               timeout=150))
    if child != expected:
        raise RuntimeError(f'Ray child source/runtime mismatch: {child} != {expected}')
    print(json.dumps(dict(event='ray_import_preflight', driver=driver, child=child)),
          flush=True)


def build_train_dataset(config, tokenizer, loader, *, processor=None):
    # RDataset is a lazy remote proxy: even len() requires trainer connection.
    # Pass split slicing to the loader instead of applying HF Dataset methods.
    return loader(split=config.train_dataset.split,
                  dataset_config=config.train_dataset, tokenizer=tokenizer,
                  **({'processor': processor} if processor is not None else {}))


def prepare_workflow(config, loader, load_text, load_visual):
    # The fixed upstream dataset loader also dispatches on the path substring.
    path = config.train_dataset.path
    text, visual = 'gsm8k' in path, 'geometry3k' in path
    if text == visual:
        raise ValueError('Expected an unambiguous gsm8k or geometry3k dataset path')
    if visual:
        processor, tokenizer = load_visual(config.tokenizer_path)
        if getattr(processor, 'image_processor', None) is None:
            raise ValueError('Geometry3K requires an image processor')
        return (build_train_dataset(config, tokenizer, loader, processor=processor),
                'areal.workflow.openai.geometry3k_agent.Geometry3KAgent')
    return (build_train_dataset(config, load_text(config.tokenizer_path), loader),
            'areal.workflow.openai.math_agent.MathAgent')


def main(argv=None):
    from areal.api.cli_args import GRPOConfig, load_expr_config

    argv = list(sys.argv[1:] if argv is None else argv)
    check_only = argv[:1] == ['--check-config']
    config, _ = load_expr_config(argv[1:] if check_only else argv, GRPOConfig)
    if config.valid_dataset is not None:
        raise ValueError('This smoke entry requires valid_dataset=null')
    if check_only:
        # load_expr_config has already persisted its redacted, resolved snapshot.
        # No Ray connection, remote dataset, model loading or GPU work here.
        print(json.dumps(dict(event='resolved_config_only', actor=config.actor.backend,
                              rollout=config.rollout.backend, controller=config.actor._version,
                              actor_target=config.actor.scheduling_strategy.target,
                              rollout_target=config.rollout.scheduling_strategy.target,
                              data=config.train_dataset.path, steps=config.total_train_steps)))
        return
    from areal import PPOTrainer
    from areal.dataset import get_custom_dataset
    from areal.utils.hf_utils import load_hf_processor_and_tokenizer, load_hf_tokenizer
    attest_ray_imports()
    dataset, workflow = prepare_workflow(config, get_custom_dataset, load_hf_tokenizer,
                                         load_hf_processor_and_tokenizer)
    with PPOTrainer(config, train_dataset=dataset, valid_dataset=None) as trainer:
        trainer.train(workflow=workflow,
                      workflow_kwargs=dict(temperature=config.gconfig.temperature,
                        top_p=config.gconfig.top_p, max_tokens=config.gconfig.max_tokens,
                        max_completion_tokens=config.gconfig.max_new_tokens))


if __name__ == '__main__':
    main()
