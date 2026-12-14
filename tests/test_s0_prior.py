"""Regression for legal-only probability mass, soft targets, and slot aliases."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from s0_collect import conditional_prior,ProtocolError


def example(raw,slots):
    return dict(node=SimpleNamespace(state={"fallback":False},commands=slots),
                prior=raw,orders=slots,packet={"legal":sorted(set(slots.values()))})


class LegalPrior(unittest.TestCase):
    def test_forced_switch(self):
        raw=[.001]*13
        raw[6]=.988
        slots={k:"switch "+str(k-2) for k in range(4,9)}
        _,mass,peak,excluded=conditional_prior(example(raw,slots))
        self.assertAlmostEqual(excluded,.008)
        self.assertAlmostEqual(sum(mass.values()),1)
        self.assertEqual(max(peak,key=peak.get),"switch 4")
        self.assertAlmostEqual(mass["switch 4"],.988/.992)

    def test_aliases_preserve_peak(self):
        slots={0:"move 1",1:"move 1",2:"move 2"}
        _,mass,peak,excluded=conditional_prior(example([.26,.26,.47,.01]+[0.]*9,slots))
        self.assertAlmostEqual(excluded,.01)
        self.assertAlmostEqual(mass["move 1"],.52/.99)
        self.assertEqual(max(peak,key=peak.get),"move 2")
        self.assertAlmostEqual(peak["move 2"],.47/.99)

    def test_bad_inputs_do_not_get_repaired(self):
        for prior in [[0.]*13,[float("nan")]*13,[1.,-.01,.01]+[0.]*10,[0.,1.]+[0.]*11,[1.]*13]:
            with self.assertRaises(ProtocolError):
                conditional_prior(example(prior,{0:"move 1"}))

if __name__=="__main__":
    unittest.main()
