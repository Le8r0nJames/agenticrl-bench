"""Complete text GRPO smoke entry using AReaL's dataset/controller contracts.

No evaluation server is created. Workload and backend choices come exclusively
from the supplied recipe. This is not the protected benchmark verifier.
"""
import sys


def build_train_dataset(config, tokenizer, loader):
    # RDataset is a lazy remote proxy: even len() requires trainer connection.
    # Pass split slicing to the loader instead of applying HF Dataset methods.
    return loader(split=config.train_dataset.split,
                  dataset_config=config.train_dataset, tokenizer=tokenizer)


def main(argv=None):
    from areal import PPOTrainer
    from areal.api.cli_args import GRPOConfig, load_expr_config
    from areal.dataset import get_custom_dataset
    from areal.utils.hf_utils import load_hf_tokenizer

    config, _ = load_expr_config(sys.argv[1:] if argv is None else argv, GRPOConfig)
    if config.valid_dataset is not None:
        raise ValueError('This smoke entry requires valid_dataset=null')
    tokenizer = load_hf_tokenizer(config.tokenizer_path)
    dataset = build_train_dataset(config, tokenizer, get_custom_dataset)
    with PPOTrainer(config, train_dataset=dataset, valid_dataset=None) as trainer:
        trainer.train(workflow='areal.workflow.openai.math_agent.MathAgent',
                      workflow_kwargs=dict(temperature=config.gconfig.temperature,
                        top_p=config.gconfig.top_p, max_tokens=config.gconfig.max_tokens,
                        max_completion_tokens=config.gconfig.max_new_tokens))


if __name__ == '__main__':
    main()
