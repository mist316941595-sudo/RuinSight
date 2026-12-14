import sys
from pathlib import Path
import unittest, itertools, tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from screen import menus
from lab import RUN, LAST, read, verify, sha, SRC
from unittest.mock import patch
import bridge


class Design(unittest.TestCase):
    @unittest.skipUnless((RUN / "rosters.json").is_file(), "needs archived rosters.json")
    def test_no_leak(self):
        a = read(RUN / "rosters.json")
        self.assertEqual(len(a["entries"]), 48)
        bank = {t["id"]: t for t in read(LAST / "team-pool.json")["teams"]}
        prior = [
            x["roster"]
            for pair in read(LAST / "registration.json")["rosters"]
            for x in pair
        ]
        taken = [bank[q]["roster"] for case in a["entries"] for q in case["teams"]]
        self.assertEqual(len(taken), 96)
        for i, t in enumerate(taken):
            for u in prior + taken[:i]:
                self.assertLess(len(set(u) & set(t)), 5)
        self.assertEqual(sha(LAST / "team-pool.json"), a["source_sha"])
        self.assertEqual(sha(LAST / "registration.json"), a["excluded_sha"])

    @unittest.skipUnless((RUN / "fixture.json").is_file(), "needs archived fixture.json")
    def test_equal_budget(self):
        x = read(RUN / "fixture.json")["screen"]
        m = menus(x["legal"], x["old"], x["prior"], "fixture")
        self.assertEqual(m, x["menus"])
        self.assertEqual(set(m["W"]), set(c for c in m["F"] if c.startswith("switch ")))
        self.assertEqual(len(m["P"]), len(m["R"]))
        self.assertEqual(len(m["P"]), len(m["W"]))
        self.assertEqual(len(m["W"]), 5)
        self.assertEqual(
            set(x["A_sheets"]) & set(x["propose_sheets"] + x["confirm_sheets"]), set()
        )
        self.assertEqual(len(set(x["propose_sheets"] + x["confirm_sheets"])), 8)
        self.assertEqual(len(x["A_sheets"]), 8)
        self.assertTrue(all(c in x["legal"] for c in x["choices"].values()))

    def test_empty(self):
        a = menus(["move 1", "move 2"], ["move 1"], {"move 2": 0.6}, "no")
        self.assertEqual(a, {"P": [], "W": [], "R": [], "F": ["move 2"]})

    def test_factorial(self):
        import json

        with tempfile.TemporaryDirectory() as d:

            def folder(k, idx):
                return Path(d) / (idx + ".json")

            jobs = []
            for arm, tail in itertools.product(["P", "W"], ["A", "K"]):
                job = dict(
                    cid="x", foe="foul", tail=tail, w=0, arms=[arm], key=arm + tail
                )
                jobs.append(job)
                score = int(arm + tail in ("WA", "PK"))
                r = dict(
                    pin="p",
                    seconds=1,
                    score=score,
                    job=job,
                    proof={"score": score},
                    seed=4,
                    sheet="s",
                    first="move 2",
                )
                folder("", job["key"]).write_text(json.dumps(r))
            with patch.object(bridge, "folder", folder):
                o = bridge.stats(dict(jobs=jobs, skips=[]), "p")
                self.assertEqual(o["paired"][0]["delta_a"], 1)
                self.assertEqual(o["paired"][0]["interaction"], 2)
                self.assertFalse(
                    bridge.stats(dict(jobs=jobs[:-1], skips=[]), "p")["paired"]
                )
                r["first"] = "move 3"
                folder("", job["key"]).write_text(json.dumps(r))
                with self.assertRaises(AssertionError):
                    bridge.stats(dict(jobs=jobs, skips=[]), "p")

    @unittest.skipUnless((RUN / "sources-pin.json").is_file(), "needs archived sources-pin.json")
    def test_seal(self):
        self.assertTrue(verify("sources"))
        if (RUN / "prefixes.json").exists():
            record = read(RUN / "prefixes.json")
            self.assertEqual(len(record["rows"]), 128)
            for r in record["rows"]:
                p = RUN / "prefix" / (r["id"] + ".json.gz")
                self.assertEqual(sha(p), r["sha"])
                v = read(p)
                self.assertNotIn("packs", v)
                self.assertNotIn("played", v["current"])
                self.assertEqual(
                    v["current"]["req"]["side"]["id"], "p" + str(r["seat"] + 1)
                )


if __name__ == "__main__":
    unittest.main()
