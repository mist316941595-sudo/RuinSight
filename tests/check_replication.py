"""Run separately from original suite: each experiment owns its own lab.RUN."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import e2_batch as b
import e2_metrics as m
import e2_play as p


class Replication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot = m.audit(b.FIRST, True)

    def test_pilot(self):
        c = self.pilot["counts"]
        self.assertEqual((c["returned"],c["official"],c["differ"],c["diff_four"]), (56,56,1,4))
        r = m.metrics(self.pilot["cells"])
        self.assertEqual((r["A"]["net"], r["K"]["net"], r["interaction"]["net"]), (-2,1,-3))
        self.assertEqual(r["A"]["complete_mean"], -2/32)
        self.assertEqual(r["A"]["nonzero_roots"],1)
        self.assertEqual(r["A"]["nonzero_clusters"],1)
        self.assertEqual(self.pilot["disagreements"][0]["attribution"], "仅 W 改招")

    def test_incomplete_cluster(self):
        rows = [r.copy() for r in self.pilot["cells"]]
        for row in rows:
            if row["cid"] == "E2-00-0":
                row["A"] = None
        a = m.arm_stats(rows, "A")
        self.assertEqual((a["complete"],a["missing"]), (3,4))
        self.assertEqual(a["bounds"], [-6/32,2/32])
        for row in rows:
            if row["cid"] == "E2-01-0":
                row["degraded"] = True
        s = m.arm_stats(rows, "A", exclude_fallback=True)
        self.assertEqual((s["complete"],s["missing"],s["n_roots"]), (3,4,7))
        self.assertEqual(s["bounds"], [-6/32,2/32])

    def test_issued_jobs(self):
        # Exercise real receipts to date and mark unfinished roots missing only in memory.
        pin = b.verify("screen")
        ids = [r["id"] for r in b.read(b.ROOT / "registration.json")["rows"]]
        fs = {b.folder("screen",cid):cid for cid in ids}
        rd, sha = b.read,b.sha
        manifest = {cid:(sha(f) if f.is_file() else None) for f,cid in fs.items()}
        def reader(f):
            if f.name=="remaining-summary.json":
                return dict(items=manifest,pin=pin)
            if f in fs and manifest[fs[f]] is None:
                return dict(unavailable=True,pin=pin)
            return rd(f)
        def digest(f):
            if f in fs and manifest[fs[f]] is None:
                return None
            return sha(f)
        with patch.object(b,"read",reader),patch.object(b,"sha",digest):
            plan=p.make_design()
        groups=plan["groups"]
        self.assertEqual(len(plan["missing"])+len(plan["zero"])+len(groups)//4,56)
        self.assertEqual(len({j["key"] for g in groups for j in g["jobs"]}),4*len(groups))
        for g in groups:
            jobs=g["jobs"]
            self.assertEqual({(j["arms"][0],j["tail"]) for j in jobs},
                             {("P","A"),("P","K"),("W","A"),("W","K")})
            self.assertEqual(len({j["action"] for j in jobs}),2)
            self.assertEqual(len({(j["cid"], j["foe"], j["w"]) for j in jobs}),1)
            self.assertTrue(all(j["cid"] not in plan["zero"]+plan["missing"] for j in jobs))

    def test_secondary_replay(self):
        from recheck_branches import replay
        r = replay(b.FIRST)
        self.assertEqual((r["paths"],r["commands"]),(56,2630))

if __name__ == "__main__":
    unittest.main()
