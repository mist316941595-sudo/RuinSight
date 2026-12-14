"""One isolated historical Foul client, coupled on identical information histories within a case."""
import asyncio
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import sys


def key(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


async def serve(pool):
    import requests,websockets,dateutil
    from fp.search import main as search
    from fp import run_battle as up
    from fp.battle_modifier import async_update_battle
    from fp.helpers import normalize_name
    from config import FoulPlayConfig
    from poke_engine import poke_engine as compiled
    sys.path.append(os.environ["HOLDOUT_FOUL_ADAPTER"])
    from framework_foul_seat import PreviewTransport
    assert Path(up.__file__).resolve()==Path(os.environ["FOUL_HISTORIC"])/"fp"/"run_battle.py"
    assert Path(os.environ["FOUL_HISTORIC_ENGINE"]) in Path(compiled.__file__).resolve().parents
    assert (requests.__version__,websockets.__version__,dateutil.__version__)==("2.32.4","14.1","2.8.0")
    assert "torch" not in sys.modules and "metamon" not in sys.modules
    def offline(*a,**kw):
        raise RuntimeError("Offline historical client")
    requests.sessions.Session.request=offline
    FoulPlayConfig.pokemon_format="gen9ou"
    FoulPlayConfig.smogon_stats=None
    FoulPlayConfig.log_to_file=False
    FoulPlayConfig.search_time_ms=500
    FoulPlayConfig.parallelism=4
    class Borrowed:
        def __init__(self,max_workers):
            assert max_workers==4
        def __enter__(self):
            return pool
        def __exit__(self,*exc):
            return False
    search.ProcessPoolExecutor=Borrowed
    stats={}
    original=search.select_move_from_mcts_results
    def audit(results):
        stats.update(visits=[v.total_visits for v,_,_ in results],worlds=len(results))
        assert results and min(stats["visits"])>0
        before=random.getstate()
        move=original(results)
        after=random.getstate()
        random.setstate(before)
        assert move==original(results) and after==random.getstate()
        return move
    search.select_move_from_mcts_results=audit
    print(json.dumps(dict(ready=True,engine=hashlib.sha256(Path(compiled.__file__).read_bytes()).hexdigest(),
                          search_ms=500,processes=4)),flush=True)
    cache={}
    episode=None
    for raw in sys.stdin:
        msg=json.loads(raw)
        if msg.get("close"):
            break
        try:
            v=msg["player"]
            op=msg["op"]
            v["lines"]=["|t:|0" if x.startswith("|t:|") else x for x in v["lines"]]
            if op=="preview":
                assert set(msg)=={"op","player","seed"} and set(v)=={"seat","own","req","lines"}
                assert v["req"]["teamPreview"]
                seat=v["seat"]
                own,rival=("A","B") if seat==0 else ("B","A")
                FoulPlayConfig.username=own
                history=key(msg)
                if history!=episode:
                    cache.clear()
                    episode=history
            else:
                assert op=="turn" and set(msg)=={"op","player"} and set(v)=={"req","id","lines"}
                assert v["req"]["side"]["id"]==f"p{seat+1}" and episode
                # Normalize the wall clock only. Include the entire preceding observation/action path.
                history=key([history,previous,v])
            if history in cache:
                saved,state,first,ans=cache[history]
                battle=deepcopy(saved)
                random.setstate(state)
                result=dict(ans,cached=True)
            else:
                stats.clear()
                if op=="preview":
                    random.seed(msg["seed"])
                    team=[dict(species=normalize_name(m["species"]),nature=normalize_name(m.get("nature","serious")),
                           evs={k:m.get("evs",{}).get(k,0) for k in ("hp","atk","def","spa","spd","spe")}) for m in v["own"]]
                    transport=PreviewTransport(v,rival)
                    battle=await up.start_standard_battle(transport,"gen9ou",team)
                    command,=transport.sent
                    first=True
                else:
                    lines=v["lines"]
                    if first:
                        lines=lines[lines.index("|start"):]
                        first=False
                    req=dict(v["req"],rqid=v["id"]+2)
                    ok=await async_update_battle(battle,"\n".join([*lines,"|request|"+json.dumps(req)]))
                    assert ok and not battle.wait
                    command,rqid=await up.async_pick_move(battle)
                    assert str(req["rqid"])==rqid
                assert stats.get("worlds",0)>0
                result=dict(stats,command=command,selection_parity=True,cached=False,view=history)
                cache[history]=deepcopy(battle),random.getstate(),first,result
            previous=result["command"]
            print(json.dumps(result),flush=True)
        except Exception:
            import traceback
            print(json.dumps(dict(error=traceback.format_exc())),flush=True)
            return


if __name__=="__main__":
    logging.basicConfig(level=logging.ERROR)
    with ProcessPoolExecutor(max_workers=4) as processes:
        asyncio.run(serve(processes))
