import importlib.util
import io
import json
import logging
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    'connection_diagnostic', Path(__file__).parents[1] / 'environment/diagnose_connections.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class DiagnosticTests(unittest.TestCase):
    def test_chain_retained_without_sensitive_exception_messages(self):
        output = io.StringIO()
        observer = module.ErrorObserver(output)
        try:
            try:
                raise OSError('private-header-secret')
            except OSError as exc:
                raise RuntimeError('private-prompt-secret') from exc
        except RuntimeError:
            record = logging.LogRecord('test', logging.WARNING, 'test', 1,
                                       'Agent task failed (%s)', ('private-argument',), None)
            self.assertTrue(observer.filter(record))
        raw = output.getvalue()
        self.assertNotIn('private-', raw)
        self.assertEqual([e['type'] for e in json.loads(raw)['exceptions']],
                         ['RuntimeError', 'OSError'])

    def test_unrelated_logs_ignored(self):
        output = io.StringIO()
        module.ErrorObserver(output).filter(
            logging.LogRecord('test', 20, 'test', 1, 'normal progress', (), None))
        self.assertEqual(output.getvalue(), '')

    def test_exception_cycle_is_bounded(self):
        exc = RuntimeError()
        exc.__cause__ = exc
        self.assertEqual(len(module.exception_chain(exc)), 1)


if __name__ == '__main__':
    unittest.main()
