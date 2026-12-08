"""Colocated GRPO smoke entry using AReaL's dataset/controller contracts.

No evaluation server is created. Workload and backend choices come exclusively
from the supplied recipe. This is not the protected benchmark verifier.
"""
import sys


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
    from areal import PPOTrainer
    from areal.api.cli_args import GRPOConfig, load_expr_config
    from areal.dataset import get_custom_dataset
    from areal.utils.hf_utils import load_hf_processor_and_tokenizer, load_hf_tokenizer

    config, _ = load_expr_config(sys.argv[1:] if argv is None else argv, GRPOConfig)
    if config.valid_dataset is not None:
        raise ValueError('This smoke entry requires valid_dataset=null')
    dataset, workflow = prepare_workflow(config, get_custom_dataset, load_hf_tokenizer,
                                         load_hf_processor_and_tokenizer)
    with PPOTrainer(config, train_dataset=dataset, valid_dataset=None) as trainer:
        trainer.train(workflow=workflow,
                      workflow_kwargs=dict(temperature=config.gconfig.temperature,
                        top_p=config.gconfig.top_p, max_tokens=config.gconfig.max_tokens,
                        max_completion_tokens=config.gconfig.max_new_tokens))


if __name__ == '__main__':
    main()
