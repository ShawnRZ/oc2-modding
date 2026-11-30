import tempfile
from pathlib import Path
import unittest
import torch
from .ppo import save
from .reward_checkpoint import initialize
from reward_shadow.contract import Contract

class RewardCheckpoint(unittest.TestCase):
    def test_resume_and_finetune(self):
        def config(mode):
            c=Contract.load(mode)
            return dict(embedding_type="compositional",reward_hash=c.digest,reward_config=c.config)
        original=config("score_delta")
        changed=config("stage_shaping_v1")
        m=torch.nn.Linear(2,1)
        opt=torch.optim.Adam(m.parameters())
        m(torch.ones(1,2)).sum().backward()
        opt.step()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"model.pt"
            save(p,m,opt,original,2048,1)
            new=torch.nn.Linear(2,1)
            fresh=torch.optim.Adam(new.parameters())
            with self.assertRaisesRegex(ValueError,"Resume configuration mismatch"):
                initialize(new,fresh,changed,resume=p)
            self.assertFalse(fresh.state)
            self.assertEqual(initialize(new,fresh,changed,fine_tune=p),(0,0))
            torch.testing.assert_close(new.weight,m.weight)
            self.assertFalse(fresh.state)
            self.assertEqual(initialize(new,fresh,original,resume=p),(2048,1))
            self.assertTrue(fresh.state)
