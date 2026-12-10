from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scripts import eval_qos_candidates as replay


class CandidateReplayCacheTests(unittest.TestCase):
    def test_fixed_round_trip_and_stale_configuration(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            config=root/'env.json'
            config.write_bytes(replay.CONFIG.read_bytes())
            task=('dev',30,0,'NC',None,817008,'test')
            with patch.object(replay,'DEST',root),patch.object(replay,'CONFIG',config):
                path=Path(replay.collect(task))
                before=path.read_bytes()
                self.assertEqual(path,Path(replay.collect(task)))
                replay.summarize([30],'test',1,817008)
                config.write_bytes(config.read_bytes()+b'\n')
                with self.assertRaisesRegex(ValueError,'stale replay'): replay.collect(task)
                with self.assertRaisesRegex(ValueError,'stale replay'): replay.summarize([30],'test',1,817008)
                self.assertEqual(before,path.read_bytes())

    def test_changed_checkpoint_is_rejected(self):
        with TemporaryDirectory() as tmp,patch.object(replay,'OUT',Path(tmp)):
            models=Path(tmp)/'physics';models.mkdir()
            for f in ('cuts.json','physics_current_u.pt','physics_current_a.pt'):
                (models/f).write_bytes(b'old')
            old,_=replay.replay_identity('physics_current',30,800000,0,None)
            (models/'physics_current_u.pt').write_bytes(b'new')
            new,_=replay.replay_identity('physics_current',30,800000,0,None)
            self.assertNotEqual(old,new)
            with self.assertRaisesRegex(ValueError,'stale replay'): replay.check_identity({'identity':old},new,'cell')
            with self.assertRaisesRegex(ValueError,'unverified'): replay.check_identity({},new,'legacy')

    def test_summary_rejects_wrong_seed_panel(self):
        with TemporaryDirectory() as tmp,patch.object(replay,'DEST',Path(tmp)):
            path=Path(tmp)/'test/ap30/NC';path.mkdir(parents=True)
            np.savez(path/'s800001.npz',metrics=np.zeros((200,5)))
            with self.assertRaisesRegex(ValueError,'Unexpected scenario'):
                replay.summarize([30],'test',1,800000)

if __name__=='__main__':unittest.main()
