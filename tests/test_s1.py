"""Local regression tests. No production weights are saved and no game is started."""
import unittest
import sys
from unittest.mock import patch
from collections import Counter
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import s1_io as io
import s1_train as learn
import s1_arena as arena
from s1_report import score_ci
from s1_play import categorical


class S1(unittest.TestCase):
    @unittest.skipUnless((io.ROOT / "league-pin.json").is_file(), "needs archived S1 league")
    def test_schedule(self):
        spec,_=io.verify("league")
        self.assertEqual(spec,io.prepare())
        self.assertEqual(Counter(j["rival"] for j in spec["league"]),dict(k=96,s0=128,foul=128,local=32))
        teams={t for j in spec["league"] for t in j["teams"]}
        groups={}
        for j in spec["eval"]:
            self.assertTrue(teams.isdisjoint(j["teams"]))
            key=(j["group"],j["rival"],j["spec"]["seat"])
            groups.setdefault(key,{})[j["arm"]]=j["spec"]
        self.assertEqual(len(groups),64)
        for row in groups.values():
            self.assertEqual(set(row),set(io.MODES))
            self.assertTrue(all(v==row["frozen"] for v in row.values()))

    def test_pair_coverage(self):
        result=score_ci([[1.,-1.],[.5,None],[.5,.5]])
        self.assertEqual(result["n"],2)
        self.assertEqual(result["mean"],.25)
        self.assertAlmostEqual(result["bounds"][0],.25/3)
        self.assertAlmostEqual(result["bounds"][1],1.25/3)

    @patch.object(learn,"tick")
    @patch.object(learn,"check")
    def test_four_arms_without_writes(self,*mocks):
        torch.set_num_threads(1)
        torch.manual_seed(21)
        n=52
        z=torch.randn(n,13,128)
        mask=torch.arange(13).expand(n,-1)<6
        old=torch.randn(n,13).masked_fill(~mask,-1.e4)
        prob=old.softmax(1)
        action=prob.multinomial(1).squeeze(1)
        x=dict(z=z,mask=mask,old=old,action=action,prob=prob,weight=torch.ones(n),adv=torch.linspace(-.8,.7,n))
        ids=old[:8].argsort(1,descending=True)
        p={k:x[k][:8] for k in ("z","old","mask","prob")}
        p.update(top=ids[:,0],alt=ids[:,1],delta=torch.linspace(-.5,.5,8))
        self.assertTrue(np.allclose(categorical(old[0].numpy(),mask[0].numpy()),prob[0].numpy()))
        for arm in io.MODES:
            model,trace=learn.fit(arm,x,p,torch.device("cpu"))
            self.assertLessEqual(trace[-1]["kl"],learn.KL_CAP+1e-6)
            sel=arena.select(model,"cpu",arm=="frozen")
            q=sel(z[0].numpy(),old[0].numpy(),mask[0].numpy())
            self.assertEqual(np.array_equal(q,old[0].numpy()),arm=="frozen")
            self.assertTrue(mask[0,q.argmax()])


if __name__=="__main__":
    unittest.main()
