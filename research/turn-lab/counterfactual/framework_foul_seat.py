"""A line-delimited local transport for the November 2025 upstream Foul Play client."""
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import sys


class PreviewTransport:
    def __init__(self, view, rival):
        r = dict(view["req"],rqid=1)
        self.incoming = iter([
            ">battle-gen9ou-external\n|init|battle\n|title|A vs. B",
            f"|player|p{2-view['seat']}|{rival}|",
            "\n".join(view["lines"]),
            "|request|"+json.dumps(r),
        ])
        self.sent = []

    async def receive_message(self):
        return next(self.incoming)

    async def send_message(self, room, messages):
        self.sent.extend(messages)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


async def serve():
    from config import FoulPlayConfig
    from fp.helpers import normalize_name
    from fp.run_battle import start_standard_battle, async_pick_move
    from fp.battle_modifier import async_update_battle
    from fp.search import main as search
    from poke_engine import poke_engine as compiled
    import requests
    import dateutil
    import websockets

    # A process containing the historical player sees only its November-era code and data.
    root = Path(os.environ["FOUL_HISTORIC"]).resolve()
    native = Path(os.environ["FOUL_HISTORIC_ENGINE"]).resolve()
    assert Path(sys.modules["fp.run_battle"].__file__).resolve() == root/"fp/run_battle.py"
    assert native in Path(compiled.__file__).resolve().parents
    versions=dict(requests=requests.__version__,websockets=websockets.__version__,dateutil=dateutil.__version__)
    assert versions==dict(requests="2.32.4",websockets="14.1",dateutil="2.8.0")
    assert "torch" not in sys.modules and "metamon" not in sys.modules
    def deny_network(*args, **kw):
        raise RuntimeError("An archived public input is missing")
    requests.sessions.Session.request = deny_network

    original_selection = search.select_move_from_mcts_results
    current = {}
    def audited_selection(results):
        current["worlds"] = len(results)
        current["visits"] = [r.total_visits for r, _, _ in results]
        current["weights"] = [w for _,w,_ in results]
        assert results and all(v > 0 for v in current["visits"])
        before=random.getstate()
        selected=original_selection(results)
        after=random.getstate()
        random.setstate(before)
        reference=original_selection(results)
        assert reference==selected and random.getstate()==after
        current["selection_parity"]=True
        return selected
    search.select_move_from_mcts_results = audited_selection
    FoulPlayConfig.pokemon_format = "gen9ou"
    FoulPlayConfig.smogon_stats = None
    FoulPlayConfig.log_to_file = False
    FoulPlayConfig.search_time_ms = 500
    FoulPlayConfig.parallelism = 4
    battle = None
    print(json.dumps(dict(ready=True,selection=file_hash(search.__file__),engine=file_hash(compiled.__file__),dependencies=versions,
            search_ms=500,processes=4,engine_path=Path(compiled.__file__).name)),flush=True)
    for raw in sys.stdin:
        item = json.loads(raw)
        if item.get("close"):
            break
        current.clear()
        try:
            view = item["player"]
            if item["op"]=="preview":
                assert set(view)=={"req","lines","own","seat"} and view["req"]["teamPreview"]
                seat=view["seat"]
                own,rival=("A","B") if seat==0 else ("B","A")
                FoulPlayConfig.username=own
                random.seed(item["seed"])
                team=[dict(species=normalize_name(p["species"]),nature=normalize_name(p.get("nature","serious")),
                           evs={k:p.get("evs",{}).get(k,0) for k in ("hp","atk","def","spa","spd","spe")}) for p in view["own"]]
                connection=PreviewTransport(view,rival)
                battle=await start_standard_battle(connection,"gen9ou",team)
                command,=connection.sent
                order=command.split("|")[0].split()[1]
                assert sorted(order)==list("123456")
                turn_one=True
            elif item["op"]=="turn":
                assert set(view)=={"req","lines","id"} and battle and view["req"]["side"]["id"]==f"p{seat+1}"
                req=dict(view["req"],rqid=view["id"]+2)
                lines=view["lines"]
                if turn_one:
                    first=next(i for i,line in enumerate(lines) if line=="|start")
                    lines=lines[first:]
                    turn_one=False
                required=await async_update_battle(battle,"\n".join([*lines,"|request|"+json.dumps(req)]))
                assert required and not battle.wait
                command,rqid=await async_pick_move(battle)
                assert str(req["rqid"])==rqid
            else:
                raise ValueError(item["op"])
            assert current.get("visits")
            print(json.dumps(dict(command=command,**current)),flush=True)
        except Exception as exc:
            import traceback
            print(json.dumps(dict(error=type(exc).__name__,detail=str(exc),trace=traceback.format_exc())),flush=True)
            raise


if __name__=="__main__":
    logging.basicConfig(level=logging.ERROR)
    asyncio.run(serve())
