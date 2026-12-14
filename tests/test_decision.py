import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lab import ARCH

sys.path.insert(0, str(ARCH / "support"))
from decision import Session, ProtocolError, command_map, resolve
from types import SimpleNamespace as S
import unittest


class History:
    def __init__(self):
        self.executed = []
        self.calls = 0

    def observe(self, frames):
        self.calls += 1
        (p,) = frames
        orders = dict(enumerate(p["legal"]))
        return [
            dict(
                packet=p,
                orders=orders,
                node=S(
                    commands=orders,
                    state={"fallback": False},
                    original_observation_sha="x",
                ),
                prior=[0.7, 0.2, 0.1],
                actor=p["legal"][0],
            )
        ]

    def commit(self, row, cmd, mode):
        self.executed.append(cmd)
        return next(i for i, c in row["orders"].items() if c == cmd)


def request(i):
    return dict(
        id=i,
        seat=0,
        arenaBatch=i,
        req={"side": {"id": "p1", "pokemon": [dict(ident="p1: Test")]}},
        legal=["move 1", "switch 3", "move 1 terastallize"],
        lines=[],
    )


class Protocol(unittest.TestCase):
    def setUp(self):
        self.h = History()
        self.s = Session("one", 0, self.h)

    def test_only_confirmed(self):
        p = request(1)
        self.assertEqual(self.s.fast(p)[0], "move 1")
        self.assertIsNone(self.s.fast(p))
        self.assertEqual(self.h.calls, 1)
        self.assertIsNone(self.s.stage(0, self.s.request, "switch 3", True))
        self.assertEqual(
            self.s.stage(1, self.s.request, "switch 3", True, True), "move 1"
        )
        self.assertEqual(self.s.stage(1, self.s.request, "switch 3", True), "switch 3")
        self.assertFalse(self.h.executed)
        self.s.fast(request(2))
        self.assertEqual(self.h.executed, ["switch 3"])
        self.s.reject()
        self.assertFalse(self.s.accept())
        with self.assertRaises(ProtocolError):
            self.s.fast(request(3))

    def test_changed(self):
        self.s.fast(request(1))
        with self.assertRaises(ProtocolError):
            self.s.fast(dict(request(1), legal=["move 2"]))
        self.assertFalse(self.h.executed)
        self.assertTrue(self.s.blocked)

    def test_seat(self):
        with self.assertRaises(ProtocolError):
            self.s.fast(dict(request(1), seat=1))
        with self.assertRaises(ValueError):
            self.s.fast(dict(request(1), req={"side": {"id": "p2", "pokemon": []}}))
        self.assertEqual(self.h.calls, 0)

    def test_mapping(self):
        self.s.fast(request(1))
        r, c = self.s.pending
        r["orders"][3] = "move 1"
        r["prior"].append(0.05)
        self.assertAlmostEqual(command_map(r)[1]["move 1"], 0.75)
        self.assertEqual(self.s.stage(1, self.s.request, "illegal", True), "move 1")
        self.assertEqual(
            self.s.stage(1, self.s.request, "move 1 terastallize", True),
            "move 1 terastallize",
        )
        self.s.accept()
        self.assertEqual(self.h.executed, ["move 1 terastallize"])

    def test_r164(self):
        self.assertEqual(
            resolve("move 3", "move 1", False, {"move 1", "move 3"}), "move 3"
        )


if __name__ == "__main__":
    unittest.main()
