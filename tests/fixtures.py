"""Synthetic inputs for the original scheduling logic. No playable team data."""
from unittest.mock import patch


def teams():
    # Distinct five-member cores, with enough examples for all E3 and E5 roles.
    roles = ("recover", "tailwind", "spikes", "uturn", "swordsdance")
    styles = ("offense", "balance", "bulky_offense")
    pool = []
    for i in range(150):
        base = [f"unit{i:03d}{k}" for k in range(6)]
        moves = roles[i % len(roles)]
        pack = "]".join(f"{name}||||{moves}" for name in base)
        pool.append(dict(id=f"t{i}", pack=pack, base=base, style=styles[i % 3]))
    return dict(teams=pool, protectedCores=[])


def example_slate():
    import e3_design as d

    registry = dict(intake="fixture", pairs=[], reserve_ids=[])
    inputs = {d.TRAIN / "intake.json.gz": teams(), d.TRAIN / "rosters.json": registry}
    with patch.object(d, "read", inputs.__getitem__), patch.object(d, "sha", return_value="fixture"):
        return d.slate()


def example_schedule():
    import e5_plan as plan

    s = plan.sr.s1
    inputs = {
        s.e3.TRAIN / "intake.json.gz": teams(),
        s.e3.TRAIN / "rosters.json": dict(pairs=[], reserve_ids=[]),
        plan.EXCLUDE: [],
    }
    with (
        patch.object(plan, "read", inputs.__getitem__),
        patch.object(s.e3, "verify", return_value=({"blocks": []}, None)),
        patch.object(s, "verify", return_value=({"eval": []}, None)),
        patch.object(plan.sr, "verify", return_value=({"dev": []}, None)),
    ):
        return plan.schedule()


def example_dex():
    # Only the type interactions exercised by the two memory tests.
    return {
        "chart": {"Flying": {"Ground": 0, "Ice": 2}, "Dragon": {"Ice": 2}},
        "moves": {
            "earthquake": ["Ground", "Physical", 100, 0],
            "icespinner": ["Ice", "Physical", 80, 0],
            "rapidspin": ["Normal", "Physical", 50, 0],
        },
        "species": {"dragonite": ["Flying", "Dragon"], "tinglu": ["Dark", "Ground"]},
    }
