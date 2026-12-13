"""Determinism and negative controls for the held-action evaluator."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import peer_assess as assess
from scripts import peer_control as control
from scripts.peer_models import make_actor


class PeerAssessTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def checkpoint(self, folder, kind, panel='main'):
        path = self.root/folder/kind/'init.pt'
        path.parent.mkdir(parents=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(827)
            torch.save(dict(kind=kind, seed=827, panel=panel, period=2,
                            actor=make_actor(kind).state_dict()), path)
        return path

    def test_collision_safe_names_period_override_and_checkpoint_hash(self):
        paths = [self.checkpoint(f'{label}/1', 'paper') for label in ('a', 'b')]
        specs = assess.describe_models(paths, 1, 3)
        self.assertNotEqual(specs[0]['policy'], specs[1]['policy'])
        self.assertEqual((specs[0]['training_period'], specs[0]['period']), (2,1))
        with self.assertRaisesRegex(ValueError, 'capacity panel'):
            assess.describe_models(paths+[self.checkpoint('c','dense','stress')], None, 2)
        with self.assertRaisesRegex(ValueError, 'complete windows'):
            assess.describe_models(paths, None, 3)
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            assess.describe_models(paths+paths, None, 2)
        paths[0].write_bytes(b'checkpoint changed')
        with self.assertRaisesRegex(ValueError, 'Checkpoint changed'):
            assess.run((self.root, specs[0], 74799, 2))

    def test_reference_identity_and_trace_validation(self):
        seeds = (74799,)
        with patch.dict(control.PANELS, unit=seeds):
            cfg = dict(panel='main', split='unit', steps=2, execution='deterministic',
                       protocol=control.PROTOCOL, seeds=seeds, policies=[['rssi-dc','1']])
            control.write(self.root/'config.json',cfg)
            control.write(self.root/'source_sha256.json',control.sources())
            ref = control.reference_task((self.root,'main',seeds[0],'rssi-dc',1,2,(1.,20.)))
            control.write(self.root/'summary.json',control.summarize([ref],seeds))
            rows = assess.reference_rows(self.root, 'main', 'unit', 2)
            self.assertEqual(rows, [ref])
            control.write(self.root/'config.json',dict(cfg, policies=[['rssi-sc','1']]))
            with self.assertRaisesRegex(ValueError, 'reference policy'):
                assess.reference_rows(self.root, 'main', 'unit', 2)
            control.write(self.root/'config.json',cfg)
            with self.assertRaisesRegex(ValueError, 'Different reference'):
                assess.reference_rows(self.root, 'stress', 'unit', 2)
            with self.assertRaisesRegex(ValueError, 'Different reference'):
                assess.reference_rows(self.root, 'main', 'unit', 4)
            np.savez(self.root/'rssi-dc-1'/str(seeds[0])/'trace.npz',window_ue_mbps=np.ones((2,30)))
            with self.assertRaisesRegex(ValueError, 'reference rate trace'):
                assess.reference_rows(self.root, 'main', 'unit', 2)

    def test_all_three_actors_replay_deterministically_and_match_dynamic_reference(self):
        paths = [self.checkpoint('training', kind) for kind in ('paper','attention','dense')]
        specs = assess.describe_models(paths, None, 4)
        seed = 74799
        ref = control.reference_task((self.root,'main',seed,'rssi-dc',1,4,(1.,20.)))
        rows = []
        for spec in specs:
            a, b = [assess.run((self.root/tag,spec,seed,4)) for tag in ('a','b')]
            self.assertEqual(a, b)
            self.assertEqual(a['scenario'],ref['scenario'])
            rows.append(a)
        summary = assess.compare(rows,[ref],[seed])
        self.assertEqual(len(summary), 4)
        for row in rows:
            delta = row['sum_rate_mbps'] - ref['sum_rate_mbps']
            paired = summary[row['policy']+'-2']['vs']['rssi-dc-1']
            self.assertEqual(paired['mean_delta_mbps'],delta)
            self.assertEqual(paired['wins'],int(delta>0))
        with self.assertRaisesRegex(ValueError, 'Mismatched propagation'):
            assess.compare(rows,[ref | {'scenario':'different'}],[seed])
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            assess.compare(rows,[ref],[seed,seed+1])


if __name__ == '__main__':
    unittest.main()
