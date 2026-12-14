"""Demonstrate alias-aware priors and equal candidate budgets on a synthetic request."""
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from decision import resolve
from s0_collect import conditional_prior
from screen import menus


def main():
    # Two model slots encode the same command. A fifth slot is not executable.
    slots = {0: "move 1", 1: "move 1", 2: "move 2", 3: "switch 3"}
    legal = sorted(set(slots.values()))
    row = dict(
        node=SimpleNamespace(state={"fallback": False}, commands=slots),
        packet={"legal": legal},
        orders=slots,
        prior=[.26, .26, .38, .09, .01] + [0.] * 8,
    )
    writable, mass, peak, excluded = conditional_prior(row)
    reference = max(peak, key=peak.get)
    proposals = menus(legal, [reference], mass, "demo")
    proposal = proposals["P"][0]
    print("Legal command mass:", {k: round(v, 4) for k, v in mass.items()})
    print("Excluded mass:", round(excluded, 4))
    print("Reference:", reference)
    print("Prior proposal:", proposal, "| Switch proposal:", proposals["W"][0])
    for confirmed in (False, True):
        action = resolve(reference, proposal, confirmed, writable)
        print(f"Confirmed={confirmed}: {action}")


if __name__ == "__main__":
    main()
