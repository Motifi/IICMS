import argparse
from copy import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import motion_latency as latency


class TestMotionLatency(unittest.TestCase):
    def test_split_roots_route_only_temporal_controls_and_check_training(self):
        with TemporaryDirectory() as tmp:
            main, other = Path(tmp)/'main', Path(tmp)/'temporal'
            for root in (main, other):
                (root/'827').mkdir(parents=True)
                (root/'827/config.json').write_text(json.dumps(
                    dict(args=dict(root=str(root), updates=12), data='same')), encoding='utf8')
            args = argparse.Namespace(random_smoke=False, methods=['st', 'gru', 'current', 'attention'],
                                      models=main, temporal_models=other, seed=827, examples=2)

            def fake_plan(a):
                return dict(actors={k:dict(kind=k, root=a.models) for k in a.methods})

            with patch.object(latency.motion_eval, 'plan', side_effect=fake_plan):
                specs = latency.checkpoint_plan(args)
                self.assertEqual({k:v['root'] for k, v in specs.items()},
                                 dict(st=main, attention=main, gru=other, current=other))
                (other/'827/config.json').write_text(json.dumps(
                    dict(args=dict(updates=99), data='same')), encoding='utf8')
                with self.assertRaisesRegex(ValueError, 'Mismatched training'):
                    latency.checkpoint_plan(args)
                args.temporal_models = None
                self.assertEqual(latency.checkpoint_plan(args)['current']['root'], main)

    def test_dense_and_attention_operation_counts(self):
        spatial = 5*(4*32*32 + 2*32*64) + 2*5*5*32
        temporal = 4*(4*32*32 + 2*32*64) + 2*4*4*32
        head = 160*64 + 64*9
        st = 20*36*32 + 5*temporal + spatial + head
        expected = dict(st=st, current=st, blind_speed=st,
                        gru=20*36*32 + 20*3*(32+32)*32 + spatial + head,
                        mlp=5*4*36*32 + 160*107 + 107*64 + 64*9,
                        dense=5*26*144 + 144*64 + 64*9,
                        attention=5*26*32 + 2*spatial + head,
                        paper_gain=16*32 + 32*32 + 32*9)
        for kind, macs in expected.items():
            with self.subTest(kind=kind):
                actor = latency.actor_for(kind, None)
                record = latency.complexity(kind, actor)
                self.assertEqual(record['principal_macs'], 30*macs)
                self.assertEqual(record['parameters'], sum(p.numel() for p in actor.parameters()))

    def test_cpu_replay_preserves_real_history_and_times_all_stages(self):
        examples, cfg = latency.examples(2)
        self.assertGreater(cfg['measured_at'][1], cfg['measured_at'][0])
        c, memory = examples[0]
        prior = latency.prepare('st', c, copy(memory))
        self.assertEqual(tuple(prior.shape), (30, 4, 5, 36))
        self.assertTrue((prior[..., -1].sum((0, 2)) > 0).all())
        for kind in ('st', 'paper_gain'):
            actor = latency.actor_for(kind, None)
            row, raw, commands = latency.measure(kind, actor, 'cpu', examples, 1, 2)
            self.assertEqual(commands.shape, (2, 30))
            self.assertTrue((commands >= 0).all() and (commands < 9).all())
            self.assertEqual(set(raw), {'prepare', 'forward', 'command', 'total'})
            for stage, samples in raw.items():
                self.assertEqual(len(samples), 2)
                self.assertGreater(min(samples), 0)
                self.assertEqual(row[f'{stage}_median_ms'], np.median(samples))
                self.assertEqual(row[f'{stage}_p95_ms'], np.percentile(samples, 95))
        self.assertTrue(torch.equal(prior, latency.prepare('st', c, copy(memory))))

    def test_cuda_timing_waits_before_and_after_and_discards_warmup(self):
        calls = []
        with patch('torch.cuda.synchronize', side_effect=lambda: calls.append('sync')):
            result = latency.timing(lambda *args: calls.append('run'), 'cuda', 2, 3, [(None, None)])
        self.assertEqual(calls, ['sync', 'run', 'sync'] * 5)
        self.assertEqual(len(result), 3)

    def test_bad_actions_and_model_digest(self):
        for x in (torch.zeros(29, 9), torch.full((1, 30, 9), float('nan'))):
            with self.assertRaises(ValueError):
                latency.commands(x)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'final.pt'
            path.write_bytes(b'corrupt')
            for kind in ('st', 'paper_gain'):
                with self.assertRaises(ValueError):
                    latency.actor_for(kind, dict(path=str(path), sha256='wrong'))


if __name__ == '__main__':
    unittest.main()
