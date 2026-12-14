"""No model serving, simulator or clock-dependent decisions. Keep tests off the results path."""
from pathlib import Path
from unittest import TestCase,main,skipUnless
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import s1r_arena as a
import s1r_fit as f
import s1r_report as r


def match(my,other):
    return dict(orders=["team 123456","team 123456"],outcome=dict(batches=1,score=0),
       rows=[dict(batch=0,seat=0,command=my,detail=dict(view="h",votes={"frozen":"u","pair":"v"})),
             dict(batch=0,seat=1,command=other,detail=dict(history="same"))])


class Regression(TestCase):
    def test_shared_reply_including_divergent_turn(self):
        x=match("u","first")
        self.assertIsNone(a.validate_pair(x,x,0))
        self.assertEqual(a.validate_pair(x,match("v","first"),0),0)
        with self.assertRaises(AssertionError):
            a.validate_pair(x,match("v","changed"),0)

    def test_gate_symmetry(self):
        z=np.random.default_rng(8).normal(size=(13,128))
        q=np.full(13,-10000.)
        q[:3]=[1.,.5,.3]
        menu=["move 1","switch 2","move 2"]
        feature=f.contrast(z,q,menu,0,1)
        np.testing.assert_allclose(feature,-f.contrast(z,q,menu,1,0))
        model=dict(coef=feature,rates=[1.,1.,1.])
        self.assertEqual(f.predict(model,z,q,q>-100,menu,"view")[:2],(1,1))
        q[0]=3.
        self.assertEqual(f.predict(model,z,q,q>-100,menu,"view"),(0,0,None))

    @skipUnless((a.RUN / "data-pin.json").is_file(), "needs archived S1R data")
    def test_schedule(self):
        plan,_=a.verify("data-pin")
        groups=a.Counter((g["group"],g["foe"],g["spec"]["seat"]) for g in plan["dev"])
        self.assertEqual(len(groups),128)
        self.assertTrue(all(v==1 for v in groups.values()))
        self.assertTrue(all(set(j["order"])==set(a.ARMS) for j in plan["dev"]))
        self.assertEqual(len(set(t["game"] for t in plan["roots"])),300)
        self.assertTrue(all(t["gap"]<=1.5 for t in plan["roots"]))
        self.assertEqual(a.schedule(a.s1.verify("league")[0]),plan["dev"])

    def test_missing_cluster(self):
        out=r.estimate([[1,0,-1,0],[1,None,0,0],[1,1,0,0]])
        self.assertEqual(out["num"],2)
        self.assertEqual(out["point"],.25)

    def test_collapse_identical_paths(self):
        job=dict(order=list(a.ARMS),spec=dict(seat=0),foe="foul",id="fixture")
        game=match("u","o")
        game.update(replay=dict(commands=2,terminal="official_win",score=0),search={})
        game["outcome"].update(fallbacks=0,terminal_reason="official_win")
        for row in game["rows"]:
            row["legal"]=[row["command"]]
        game["rows"][0]["detail"]["votes"]=dict.fromkeys(a.ARMS,"u")
        with patch.object(a,"signal"),patch.object(a,"check"),patch.object(a,"Policies") as player,patch.object(a.arena,"match",return_value=game) as m:
            player.return_value.free=1
            receipt=a.simulate(job,None,None,None,None)
            self.assertEqual(m.call_count,1)
            self.assertEqual(set(receipt["routes"]),set(a.ARMS))
            self.assertEqual(len(receipt["games"]),1)


if __name__=="__main__":
    main()
