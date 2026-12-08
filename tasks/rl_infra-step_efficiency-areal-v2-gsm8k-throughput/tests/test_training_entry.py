import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

path = Path(__file__).resolve().parents[1] / 'environment/train_colocated.py'
spec = importlib.util.spec_from_file_location('colocated_entry', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RemoteProxy:
    def __len__(self):
        raise AssertionError('unconnected RDataset cannot be sized')

    def select(self, indices):
        raise AssertionError('RDataset does not implement HF select')


class TrainingEntryTests(unittest.TestCase):
    def test_visual_uses_processor_and_native_workflow(self):
        cfg = SimpleNamespace(tokenizer_path='model', train_dataset=SimpleNamespace(
            path='data/geometry3k', split='train[:32]'))
        processor, tokenizer = SimpleNamespace(image_processor=object()), object()
        loader, load_text = Mock(return_value=RemoteProxy()), Mock()
        dataset, workflow = module.prepare_workflow(cfg, loader, load_text,
            Mock(return_value=(processor, tokenizer)))
        self.assertIs(dataset, loader.return_value)
        self.assertEqual(workflow, 'areal.workflow.openai.geometry3k_agent.Geometry3KAgent')
        loader.assert_called_once_with(split='train[:32]', dataset_config=cfg.train_dataset,
                                       tokenizer=tokenizer, processor=processor)
        load_text.assert_not_called()

    def test_visual_cannot_fall_back_to_text(self):
        cfg = SimpleNamespace(tokenizer_path='model', train_dataset=SimpleNamespace(
            path='geometry3k', split='train'))
        with self.assertRaisesRegex(ValueError, 'image processor'):
            module.prepare_workflow(cfg, Mock(), Mock(), Mock(return_value=(None, object())))

    def test_remote_proxy_passed_unchanged(self):
        config = SimpleNamespace(train_dataset=SimpleNamespace(split='train[:32]'))
        tokenizer, remote = object(), RemoteProxy()
        loader = Mock(return_value=remote)
        result = module.build_train_dataset(config, tokenizer, loader)
        self.assertIs(result, remote)
        loader.assert_called_once_with(split='train[:32]',
            dataset_config=config.train_dataset, tokenizer=tokenizer)

    def test_full_split_is_not_silently_truncated(self):
        config = SimpleNamespace(train_dataset=SimpleNamespace(split='train'))
        dataset = [1, 2, 3]
        loader = Mock(return_value=dataset)
        self.assertIs(module.build_train_dataset(config, None, loader), dataset)
        self.assertEqual(loader.call_args.kwargs['split'], 'train')
