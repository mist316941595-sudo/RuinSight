"""Smoke the live single-seat transport with a mock actor. No features leave D: temp."""
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from s0_io import RELEASE,SRC,MANIFEST,read,worker_env
import subprocess


def smoke():
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    import s0_collect as c
    stream=[]
    class MockHistory:
        def observe(self,packets):
            packet,=packets
            orders=dict(enumerate(packet["legal"]))
            assert 0<len(orders)<=13
            value=np.zeros(913,np.float32)
            value[0]=1.
            stream.append(value)
            node=SimpleNamespace(state={"fallback":False},commands=orders,original_observation_sha="fixture")
            return [dict(packet=packet,node=node,prior=value[:13],orders=orders,actor=orders[0])]
        def commit(self,row,cmd,forced):
            assert row["actor"]==cmd
            return 0
    P=SimpleNamespace(h=MockHistory(),policies=None,native=None,ref=None,reset=lambda *x:None)
    preview=SimpleNamespace(order=lambda *x:"team 123456")
    spec=dict(read(MANIFEST)["pairs"][0],id="mock-only",seed=[19,21,17,12])
    with tempfile.TemporaryDirectory() as work:
        temp=Path(work)/"sample.npz"
        with patch.object(c,"features",lambda spec:temp):
            g=c.game(spec,P,preview,stream)
            with np.load(temp) as data:
                assert data["hist"].shape==(g["decisions"],900)
                assert data["target"].shape==(g["decisions"],13)
                assert set(data["seat"])=={0,1}
                print(g["decisions"],g["outcome"]["terminal_reason"],g["incomplete_public"],"transport OK",flush=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        p=subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),"fixture"],
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=RELEASE,
                    env=worker_env("S0-mock"),creationflags=subprocess.CREATE_NO_WINDOW)
        print(p.stdout.decode("utf-8",errors="replace")[-1800:])
        assert p.returncode==0 and b"transport OK" in p.stdout
    else:
        smoke()
