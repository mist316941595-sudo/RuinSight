"""Only synthetic rows. No experimental observations, no GPU, no production checkpoints."""
from pathlib import Path
import os,sys,tempfile
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import torch
import s0_train as tr
from s0_features import Public
from s0_network import Student,objective
from unittest.mock import patch


def example():
    mon=[dict(details="Spec"+str(i),active=(i==0),condition="72/100",stats=dict(atk=100+i),
              ability="ability"+str(i),moves=["test","fire"]) for i in range(6)]
    packet=dict(req=dict(active=[dict(moves=[dict(id="test",pp=4,maxpp=10)],canTerastallize="Fire")],
                         side=dict(id="p1",pokemon=mon)),legal=["move 1","move 1 terastallize","switch 2","switch 3"],
                lines=["|poke|p2|Foe"+str(i)+"|" for i in range(6)]+
                ["|switch|p2a: Foe0|Foe0|53/100 brn","|turn|3","|move|p2a: Foe0|Test|p1a: Spec0"])
    m=dict(zip(packet["legal"],[.5,.22,.17,.11]))
    x=Public(0).encode(packet,np.arange(900,dtype=np.float32),m,m,set(m))
    assert x["unresolved"]==0 and x["mons"][6,1]==1 and x["mons"][7,3]==0
    assert x["act"][1,2] and x["move"][0]==x["move"][1]
    x.update(label=np.int64(0),wdl=np.int64(2),policy_weight=np.float32(1.),value_weight=np.float32(1.))
    return {k:torch.as_tensor(np.stack([v]*6)) for k,v in x.items()}


def run():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    x=example()
    x["wdl"][0]=-1
    x["mask"][1,1:]=False
    x["soft"][1]=0.
    x["soft"][1,0]=1.
    x["policy_weight"][1]=0.
    x["value_weight"][0]=0.
    x["label"][2]=2
    y={k:v.clone() for k,v in x.items()}
    for k in ("ids","mons"):
        y[k][:,[1,2]]=x[k][:,[2,1]]
    y["target"][:,2:4]=x["target"][:,[3,2]]
    with tempfile.TemporaryDirectory() as work:
        with patch.object(tr,"ROOT",Path(work)),patch.object(tr,"EPOCHS",1),patch.object(tr,"BATCH",4),patch.object(tr,"state"),patch.object(tr,"check"):
            for arm in tr.ARMS:
                model=Student(arm).eval()
                z,_=model(x)
                assert (z[~x["mask"]]==-1e4).all()
                torch.testing.assert_close(z,model(y)[0],atol=5e-5,rtol=1e-5)
                obj=objective(model,x,torch.ones(6,1,1))[0]
                obj.backward()
                assert torch.isfinite(obj)
                assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
                best=tr.run_arm(arm,x,y,"test",torch.device("cpu"))
                again=tr.run_arm(arm,x,y,"test",torch.device("cpu"))
                assert best["best"]==again["best"]
                print(arm,best["parameters"],"OK")
    print("synthetic CPU checks passed")


if __name__=="__main__":
    run()
