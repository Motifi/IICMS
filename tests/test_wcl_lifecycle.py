"""Exercise the registration and resume machinery on tiny development-only traces."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.peer_control import digest,write
from scripts.wcl_confirm import PANELS,register,run,verify_lock
from scripts.wcl_eval import configuration,execute
from scripts.wcl_policy import read
from scripts.wcl_stats import load_rows


class Lifecycle(unittest.TestCase):
    def test_preflight_resume_and_tamper_detection(self):
        with TemporaryDirectory() as folder:
            d = Path(folder)
            recipes = [dict(name=s,start=s) for s in ('NC','greedy','JT_L2','CB_L2')]
            controls = ['NC','JT_L2','CB_L2']
            design = dict(selected='greedy',primary=controls,
                          stress=dict(contrasts=controls),offset=dict(contrasts=controls))
            write(d/'example.json',design)
            write(d/'completed.json',dict(test=True))
            def matrix(_,which):
                return configuration('development',recipes,[31510881+PANELS.index(which)],
                                     [3,15],[827],10,'main')
            root = d/'locked'
            # No trained checkpoints or unseen layouts in this test. The actual
            # evaluator, source fingerprinting, trace verifier and statistics run.
            with patch('scripts.wcl_confirm.gate',return_value=dict(passed=True)), \
                 patch('scripts.wcl_confirm.matrix',side_effect=matrix), \
                 patch('scripts.wcl_confirm.audit',return_value={}), \
                 patch('scripts.wcl_confirm.print'), \
                 patch('scripts.wcl_eval.ProcessPoolExecutor',ThreadPoolExecutor):
                signature = register(root,d/'example.json',d)
                with self.assertRaises(ValueError):
                    register(root,d/'example.json',d)
                with self.assertRaises(ValueError):
                    verify_lock(root,'0'*64)
                run(root,signature,1,None)
                self.assertEqual(read(root/'completed.json')['signature'],signature)
                for key in PANELS:
                    analysis = read(root/f'{key}-analysis/analysis.json')
                    self.assertEqual(analysis['traces'],8)
                    self.assertEqual(analysis['checks'],80)
                    self.assertEqual(analysis['stage'],'development')
                    self.assertEqual(analysis['selected'],'greedy')
                with patch('scripts.wcl_confirm.execute',side_effect=AssertionError('unnecessary rerun')):
                    run(root,signature,1,None)
                trial = root/'stress'
                csv_path = trial/'results.csv'
                sha = digest(csv_path)
                with self.assertRaises(ValueError):
                    execute(trial,matrix(None,'stress'),1)
                self.assertEqual(sha,digest(csv_path))
                trace = next((trial/'traces').rglob('*.npz'))
                with trace.open('ab') as f:
                    f.write(b'x')
                with self.assertRaises(ValueError):
                    load_rows(trial)
                write(root/'offset.json',{})
                with self.assertRaises(ValueError):
                    verify_lock(root,signature)
