"""Exercise actual shell entrypoints with CPU-only command doubles."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class LauncherCwdTests(unittest.TestCase):
    def test_shell_entrypoints_start_ray_and_attest_from_selected_checkout(self):
        scripts = Path(__file__).parents[1] / 'environment'
        for name, reject in ((name, reject)
                             for name in ('run_candidate_eval.sh', 'run_training.sh')
                             for reject in (False, True)):
            with self.subTest(script=name, reject=reject), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                repo, binaries = root / 'chosen', root / 'bin'
                repo.mkdir()
                binaries.mkdir()
                log = root / 'calls.jsonl'
                # Doubles do no training, CUDA initialization, or Ray creation.
                program = f'''#!{sys.executable}
import json,os,sys
from pathlib import Path
with open(os.environ['CALL_LOG'],'a') as f:
    f.write(json.dumps(dict(tool=Path(sys.argv[0]).name,args=sys.argv[1:],cwd=os.getcwd()))+'\\n')
if Path(sys.argv[0]).name == 'git' and 'rev-parse' in sys.argv:
    print('expected-sha')
if os.environ.get('REJECT_ATTESTATION') == '1' and any(a.endswith('attest_worker_source.py') for a in sys.argv):
    sys.exit(9)
'''
                for command in ('python', 'ray', 'git'):
                    path = binaries / command
                    path.write_text(program)
                    path.chmod(0o755)
                config = root / 'train.yaml'
                config.write_text('{}\n')
                args = ([str(repo), str(root / 'output')]
                        if name == 'run_candidate_eval.sh'
                        else [str(repo), str(config), 'expected-sha'])
                env = dict(os.environ, PATH=str(binaries) + ':' + os.environ['PATH'],
                           CALL_LOG=str(log), REJECT_ATTESTATION=str(int(reject)))
                result = subprocess.run(['bash', str(scripts / name), *args],
                                        cwd=root, env=env, capture_output=True)
                if name in ('run_candidate_eval.sh', 'run_training.sh'):
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(b'BLOCKED:', result.stderr)
                    self.assertFalse(log.exists(), 'Disabled eval must not invoke Ray or Python')
                    continue
                calls = [json.loads(line) for line in log.read_text().splitlines()]
                start = next(i for i, c in enumerate(calls)
                             if c['tool'] == 'ray' and c['args'][0] == 'start')
                attest = next(i for i, c in enumerate(calls)
                              if c['tool'] == 'python' and c['args'][0].endswith('attest_worker_source.py'))
                launches = [i for i, c in enumerate(calls)
                            if c['tool'] == 'python' and
                            (c['args'][0].endswith('eval_arm.py') or c['args'][0] == '-m')]
                self.assertLess(start, attest)
                if reject:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(launches, [])
                else:
                    self.assertEqual(result.returncode, 0)
                    self.assertEqual(len(launches), 1)
                    self.assertLess(attest, launches[0])
                for index in [start, attest, *launches]:
                    self.assertEqual(calls[index]['cwd'], str(repo))
                self.assertEqual(calls[-1]['tool'], 'ray')
                self.assertEqual(calls[-1]['args'][0], 'stop')


if __name__ == '__main__':
    unittest.main()
