"""Reproduce the failed first game without submitting a receipt or keeping training tensors."""
import sys, subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from s0_io import *

def probe():
    import s0_collect as c
    from player import Preview
    from contextlib import ExitStack
    from unittest.mock import patch
    from tempfile import TemporaryDirectory
    import numpy as np
    data=[]
    original=c.command_map
    def checked(row):
        reverse,weight=original(row)
        raw=np.asarray(row["prior"],dtype=float)
        total=sum(weight.values())
        assert np.isfinite(raw).all() and np.min(raw)>=0 and total>0
        valid=set(row["orders"])
        item=dict(key=list(row["key"]),legal=row["packet"]["legal"],slots=sorted(valid),
                  raw=[float(v) for v in raw],sum=float(raw.sum()),legal_sum=total,
                  other=sum(float(x) for i,x in enumerate(raw) if i not in valid),
                  uncovered=[a for a,idx in reverse.items() if not idx],
                  absent_mass=sum(w for a,w in weight.items() if not reverse[a]))
        data.append(item)
        if len(data)<3 or abs(total-1)>=.005 or item["absent_mass"]>.001:
            print(item,flush=True)
        # Only the original failed implementation needed an instrumented denominator.
        if hasattr(c,"conditional_prior"):
            return reverse,weight
        return reverse,{a:v/total for a,v in weight.items()}
    spec=read(MANIFEST)["pairs"][0]
    with here(),ExitStack() as stack, TemporaryDirectory() as test:
        P=c.setup_model(stack)
        P.actor.head=None
        preview=Preview()
        stream=[]
        def capture(module,args,output):
            stream.append(output[0,0].detach().float().cpu().numpy().copy())
        hook=P.actor.net.register_forward_hook(capture)
        stack.callback(hook.remove)
        try:
            with patch.object(c,'command_map',checked),patch.object(c,'features',lambda _:Path(test)/"test.npz"):
                g=c.game(spec,P,preview,stream)
                print("replay",g["outcome"]["terminal_reason"],g["decisions"],flush=True)
        finally:
            write(ROOT/"diagnostic"/"prior-000-recheck.json",dict(at=now(),rows=data))

if __name__=="__main__":
    if len(sys.argv)==1:
        p=ROOT/"diagnostic";p.mkdir(exist_ok=True)
        with (p/"probe-recheck.log").open("wb",buffering=0) as out:
            a=subprocess.run([sys.executable,"-B","-X","utf8","-u",str(Path(__file__).resolve()),"run"],
                env=worker_env("diag"),cwd=RELEASE,stdout=out,stderr=out,creationflags=subprocess.CREATE_NO_WINDOW)
        sys.exit(a.returncode)
    else:
        probe()
