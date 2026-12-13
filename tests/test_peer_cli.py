from argparse import ArgumentParser, Namespace
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
import unittest

from config import PEER_DEFAULTS, get_config
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from evaluate_iicms import add_peer_overrides, apply_peer_overrides, canonical_env_config, protocol_id
from train_main import parse_args
from utils.training_state import validate_resume_config


class PeerCliTest(unittest.TestCase):
    def test_cli_forwards_to_environment(self):
        args = get_config().parse_args([
            '--radio_model', 'physical', '--peer_csi', 'matrix', '--peer_prefetch_ms', '20',
            '--peer_equal_power', '1', '--peer_max_protections', '3',
        ])
        env = IICMSMobileDiscreteActionEnv()
        self.addCleanup(env.close)
        env.configure(args)
        params = env.env.physical_parameters
        self.assertEqual((params.peer_csi, params.peer_prefetch_ms, params.peer_equal_power,
                          params.peer_max_protections), ('matrix', 20.0, 1, 3))

    def test_training_rejects_peer_options_when_radio_cannot_apply_them(self):
        for args in (['--radio_model', 'paper'], ['--radio_model', 'legacy'],
                     ['--action_space', 'continuous']):
            with self.subTest(args=args):
                parse_args(args, get_config())
                with self.assertRaisesRegex(ValueError, 'physical'):
                    parse_args(args + ['--peer_csi', 'matrix'], get_config())
        self.assertEqual(parse_args(['--peer_csi', 'pilot'], get_config()).peer_csi, 'pilot')

    def test_invalid_mode_and_power_rejected(self):
        parser = get_config()
        for key, value in [('peer_csi', 'other'), ('peer_equal_power', '2')]:
            with self.subTest(key=key), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parser.parse_args([f'--{key}', value])

    def test_override_recorded_in_evaluation_protocol(self):
        parser = ArgumentParser()
        add_peer_overrides(parser)
        legacy = {'radio_model': 'physical'}
        self.assertEqual(canonical_env_config(legacy), canonical_env_config(legacy | PEER_DEFAULTS))
        config = legacy | {'peer_csi': 'matrix', 'peer_equal_power': 1}
        apply_peer_overrides(config, parser.parse_args([]))
        self.assertEqual(config['peer_csi'], 'matrix')
        before = protocol_id(config, [88420], 2, 'diagnostic', ['scene'])
        apply_peer_overrides(config, parser.parse_args([
            '--peer_csi_override', 'pilot', '--peer_prefetch_ms_override', '20',
            '--peer_max_protections_override', '3', '--peer_equal_power_override', '0',
        ]))
        self.assertEqual(canonical_env_config(config), {
            'radio_model': 'physical', 'peer_csi': 'pilot', 'peer_prefetch_ms': 20.,
            'peer_equal_power': 0, 'peer_max_protections': 3,
        })
        self.assertNotEqual(before, protocol_id(config, [88420], 2, 'diagnostic', ['scene']))
        with self.assertRaisesRegex(ValueError, 'physical'):
            apply_peer_overrides({'radio_model': 'paper'}, parser.parse_args(['--peer_csi_override', 'matrix']))

    def test_old_snapshot_accepts_only_peer_defaults(self):
        legacy = {'radio_model': 'physical'}
        runner = SimpleNamespace(all_args=Namespace(**(legacy | PEER_DEFAULTS)), use_linear_lr_decay=False)
        validate_resume_config(runner, legacy)
        for key, value in [('peer_csi', 'matrix'), ('peer_prefetch_ms', 20.), ('peer_equal_power', 1),
                           ('peer_max_protections', 3)]:
            with self.subTest(key=key):
                current = legacy | PEER_DEFAULTS | {key: value}
                runner.all_args = Namespace(**current)
                with self.assertRaisesRegex(ValueError, key):
                    validate_resume_config(runner, legacy)
                validate_resume_config(runner, current)
