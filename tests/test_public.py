"""Offline checks for public entry points."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from e5_audit import read_sample, scan
from run_lock import file_lock
from screen import menus


class Offline(unittest.TestCase):
    def test_candidate_budgets(self):
        legal = ["move 1", "move 2", "move 3", "switch 2", "switch 3"]
        prior = dict(zip(legal, [.36, .29, .21, .08, .06]))
        choices = menus(legal, ["move 1"], prior, "sample")
        self.assertEqual(choices["P"], ["move 2", "move 3"])
        self.assertEqual(choices["W"], ["switch 2", "switch 3"])
        self.assertEqual(len(set(choices["R"])), 2)
        self.assertEqual(set(choices["F"]), set(legal[1:]))
        self.assertTrue(set(choices["R"]) <= set(choices["F"]))
        self.assertEqual(choices, menus(legal[::-1], ["move 1"], prior, "sample"))

    def test_release_after_failure(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "test.lock"
            with self.assertRaises(ValueError):
                with file_lock(path) as acquired:
                    self.assertTrue(acquired)
                    raise ValueError
            with file_lock(path) as acquired:
                self.assertTrue(acquired)
                with file_lock(path) as nested:
                    self.assertFalse(nested)

    def test_repeat_audit(self):
        game = dict(id="example", seat=0, requests=[], commands=[], log=[
            "|switch|p1a: A|UnitA|100/100", "|switch|p2a: B|UnitB|100/100"])
        for turn in (1, 2):
            game["commands"].append(dict(turn=turn, rqid=turn, command="move 1"))
            game["requests"].append(dict(
                rqid=turn, active=[dict(moves=[dict(move="Example")])],
                side=dict(pokemon=[dict(active=True, condition="100/100")])))
            game["log"].extend([f"|turn|{turn}", "|move|p1a: A|Example|p2a: B", "|-immune|p2a: B"])
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "sample.jsonl"
            path.write_text(json.dumps(game), encoding="utf-8")
            rows = list(scan(next(read_sample(path))))
        self.assertEqual([row["repeat_bad"] for row in rows], [False, True])
