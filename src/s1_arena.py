"""Frozen post-update development comparisons with randomized arm order and independent replay."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import time,traceback
from contextlib import ExitStack
import torch
import numpy as np
from s1_io import *
from s1_play import Engine,match,known_error
from s1_train import Adapter,LIMIT


def load_arms(device):
    _,pin=verify("study")
    trained=read(ROOT/"trained.json")
    assert trained["provenance"]["study"]==pin
    arms={}
    for mode in MODES:
        path=ROOT/"models"/(mode+".pt")
        assert sha(path)==trained["models"][mode]
        r=torch.load(path,map_location="cpu",weights_only=True)
        assert r["pin"]==pin and r["source"]==sha(BASELINE) and r["arm"]==mode
        model=Adapter()
        model.load_state_dict(r["state"],strict=True)
        arms[mode]=model.to(device).eval()
    return arms,sha(ROOT/"trained.json")


def select(model,device,frozen):
    @torch.inference_mode()
    def adapt(z,log,mask):
        q=model(*[torch.as_tensor(t,device=device) for t in (z,log,mask)]).cpu().numpy()
        assert (np.abs(q-log)<=LIMIT+1.e-4).all() and mask[q.argmax()]
        if frozen:
            assert np.array_equal(q,log)
        return q
    return adapt


def evaluate(tag):
    plan,base_pin=verify("league")
    with lock(tag) as acquired, ExitStack() as stack:
        if not acquired:
            return 42
        tick(tag,"载入四组冻结权重")
        eng=Engine(stack)
        arms,trained=load_arms(eng.device)
        pool={}
        bad=0
        for job in plan["eval"]:
            check()
            key=job["id"]
            f=dst("eval",key)
            if f.exists():
                r=read(f)
                assert r["job"]==job and r["trained"]==trained and r["pin"]==base_pin
                continue
            tick(tag,"新阵容整局检验",game=key,foe=job["rival"])
            t=time.monotonic()
            mode=job["arm"]
            try:
                _,g=match(eng,job,pool,stack,select(arms[mode],eng.device,mode=="frozen"))
                if mode=="frozen":
                    assert g["changes"]==0
                bad=0
            except Exception as exc:
                if isinstance(exc,lab.Pause):
                    raise
                traceback.print_exc()
                if not known_error(exc):
                    raise
                g=dict(technical=True,error=str(exc)[:440])
                bad+=1
            write(f,dict(g,job=job,trained=trained,pin=base_pin,at=now(),wall=time.monotonic()-t))
            print(now(),key,g.get("changes"),g.get("outcome",{}).get("score"),g.get("error","ok"),flush=True)
            if bad>=3:
                raise RuntimeError("consecutive invalid evaluations")
        tick(tag,"整局对照完成")
    return 0


if __name__=="__main__":
    try:
        with own_run():
            sys.exit(evaluate("eval"))
    except lab.Pause:
        sys.exit(75)
