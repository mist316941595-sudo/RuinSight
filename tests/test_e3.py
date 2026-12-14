"""Regression checks for role pairing, frozen models, and missing-score accounting."""
import sys
import unittest
from pathlib import Path
from collections import Counter
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import e3_design as d
import e3_report as report


class WholeGameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if (d.OUT / "registration.json").is_file():
            cls.plan, cls.pin = d.verify()
        else:
            from fixtures import example_slate
            cls.plan = example_slate()
            cls.pin = d.fingerprint(cls.plan)

    def test_exact_paired_seats(self):
        schedule=d.jobs(self.plan)
        ids=set()
        rows=Counter()
        for job,spec in schedule:
            self.assertNotIn(job["id"],ids)
            ids.add(job["id"])
            block=self.plan["blocks"][job["group"]]
            self.assertEqual(spec,dict(block["spec"],seat=job["seat"]))
            rows[job["group"],job["foe"],job["arm"],job["seat"]]+=1
        self.assertEqual(len(ids),488)
        for i in range(32):
            self.assertEqual(rows[i,"K","k",0],1)
            self.assertEqual(rows[i,"K","k",1],0)
            for seat in (0,1):
                for mode in d.K_MODES:
                    self.assertEqual(rows[i,"K",mode,seat],1)
                for mode in d.A_MODES:
                    self.assertEqual(rows[i,"A",mode,seat],int(i<12))

    def test_interval_keeps_pair_together(self):
        x=report.cluster([[1,-1],[1,-1],[None,1]],(-1,1))
        self.assertEqual(x["complete"],2)
        self.assertEqual(x["ci"],[0.,0.])
        self.assertEqual(x["bounds"],[0.,1/3])

    def test_synthetic_role_reversal(self):
        # Pure in-memory fixtures. No result or footprint goes into any match directory.
        schedule=d.jobs(self.plan)
        fixture={}
        for j,s in schedule:
            score=1-s["seat"]
            trace=[dict(seat=seat,batch=0,legal=["move 1"],command="move 1") for seat in (0,1)]
            v=dict(pin=self.pin,job=j,spec=s,rows=trace,orders=["team 123456"]*2,
                outcome=dict(score=score,terminal_reason="official_win",fallbacks=0),
                replay=dict(score=score,terminal="official_win",commands=2),
                summary=dict(commands=1,free=0,changed=0,low_prior=0,unmapped=0),
                choice_seconds={"0":.01,"1":.01},search={"checked":1} if j["foe"]=="A" else {})
            fixture[d.receipt(j)]=v
        with patch.object(report,"read",fixture.__getitem__),patch.object(report,"sha",return_value="mock"):
            result=report.audit(self.plan,self.pin)
        self.assertEqual(result["kk"]["n"],32)
        for key,t in result["score"].items():
            self.assertEqual(t["absolute"]["mean"],.5)
            self.assertEqual(t["vs_k"]["mean"],0)
            if key!="A_k":
                self.assertEqual(t["counts"]["same_trajectory"],t["counts"]["n"])


if __name__=="__main__":
    unittest.main()
