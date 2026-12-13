"""Negative controls for the independent physical panel. Never evaluate a held-out scene."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import peer_confirm as confirm
from scripts import peer_control as control


class ConfirmationTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = confirm.read(confirm.SPEC)

    def test_registry_blocks_substitutions(self):
        confirm.check_protocol(self.cfg)
        self.assertEqual(confirm.FIXED, ('greedy', 'rssi-dc'))
        self.assertEqual(self.cfg['primary'], [['attention','light'], ['light','greedy'],
                                              ['greedy','rssi-dc']])
        old_pairs = self.cfg['primary'] + [['greedy','rssi-sc']]
        for key, value in [('seeds', [74800]*20), ('training',[137,431,827]),
                           ('execution','sampled'),('rssi',[1.,5.]),('checkpoint','init'),
                           ('primary',[]),('primary',old_pairs), ('period',5), ('steps',100)]:
            with self.subTest(key=key,value=value), self.assertRaises(ValueError):
                confirm.check_protocol({**self.cfg,key:value})

    def test_frozen_source_and_config(self):
        folder = self.root/'frozen'
        data = dict(base='here', light_root='there', light='paper_gain', light_epochs=16)
        confirm.freeze(folder,data)
        with patch.object(confirm,'plan',return_value=data):
            self.assertEqual(data,confirm.reload_plan(folder))
            with patch.object(confirm,'sources',return_value={}):
                with self.assertRaisesRegex(ValueError,'source changed'):
                    confirm.reload_plan(folder)
        with self.assertRaises(FileExistsError):
            confirm.freeze(folder,data)
        control.write(folder/'config.json',{**data,'light':'paper_load'})
        with self.assertRaisesRegex(ValueError,'plan changed'):
            confirm.reload_plan(folder)

    def test_trace_inconsistency_is_not_reused(self):
        cfg = dict(self.cfg,seeds=[74795],steps=6,period=2)
        name,seed = 'greedy',cfg['seeds'][0]
        confirm.evaluate(self.root,cfg,name,seed)
        folder = confirm.folder_for(self.root,cfg,name,seed)
        row = confirm.validate_row(folder,cfg,name,seed)
        for key,value in [('seconds',0.),('seed',777),('p05',-1.),('change_fraction',-1.),
                          ('peaks',dict(row['peaks'],bit_error=1.))]:
            with self.subTest(key=key):
                control.write(folder/'run.json',{**row,key:value})
                with self.assertRaises(ValueError):
                    confirm.validate_row(folder,cfg,name,seed)
        control.write(folder/'run.json',row)
        with np.load(folder/'trace.npz') as z:
            original = dict(z)
        for key in ('actions','window_ue_mbps','loads_mbps'):
            broken = original[key].copy()
            broken[0,0] = 99 if key == 'actions' else np.nan
            np.savez(folder/'trace.npz',**{**original,key:broken})
            with self.assertRaisesRegex(ValueError,'Invalid traces'):
                confirm.validate_row(folder,cfg,name,seed)

    def test_summarize_keeps_training_and_layout_axes(self):
        models = [dict(policy=f'{kind}-{s}') for s in self.cfg['training']
                  for kind in ('paper_gain','dense','attention')]
        cfg = dict(self.cfg,seeds=[74795,74796],light='paper_gain',models=models,
                   bootstrap=dict(repetitions=30,seed=32))
        def good(folder,cfg,n,s):
            return dict(policy=n,period=10,seed=s,scenario=str(s),
                        sum_rate_mbps=float(s+confirm.policies(cfg).index(n)))
        with patch.object(confirm,'validate_row',side_effect=good):
            result = confirm.summarize(self.root,cfg)
        self.assertEqual(result['methods']['paper_gain']['by_seed_mbps'],[74798.5,74801.5,74804.5])
        self.assertEqual(result['methods']['greedy']['by_layout_mbps'],[74795.,74796.])
        self.assertEqual(set(result['methods']), {'attention', 'paper_gain', 'dense',
                                                 'greedy', 'corrected-greedy', 'rssi-dc'})
        self.assertEqual(len(result['comparisons']), 8)
        with (self.root/'paired.csv').open(encoding='utf8', newline='') as stream:
            header = next(csv.reader(stream))
        self.assertEqual(header, ['layout','greedy','rssi-dc','corrected-greedy',
                                  *(m['policy'] for m in models)])
        self.assertFalse(result['primary_means_positive'])
        def bad(folder,cfg,n,s):
            result=good(folder,cfg,n,s)
            if n=='attention-137':
                result['scenario']='wrong'
            return result
        with patch.object(confirm,'validate_row',side_effect=bad):
            with self.assertRaisesRegex(ValueError,'Mismatched propagation'):
                confirm.summarize(self.root,cfg)
