"""Common local paths and transactional S0 receipts."""
from contextlib import contextmanager
from pathlib import Path
import os
import lab
from lab import BASE, SRC, RELEASE, read, write, sha, now, save_text, fingerprint

ROOT=BASE/"runs"/"S0-20261212"
E2=ROOT.parent/"20261212-02"
STOP=ROOT/"PAUSE"
MANIFEST=ROOT/"rosters.json"
EPOCHS=10
BATCH=192
SEED=1212314
ARMS=("linear","local","full")

class Paused(Exception):
    pass

def check():
    if STOP.exists():
        raise Paused()

@contextmanager
def here():
    old=lab.RUN
    lab.RUN=ROOT
    try:
        yield
    finally:
        lab.RUN=old

@contextmanager
def guard(name):
    with here():
        lock=lab.guard(name)
        acquired=lock.__enter__()
    try:
        yield acquired
    finally:
        lock.__exit__(None,None,None)

def busy(name="manager"):
    with guard(name) as free:
        return not free

def worker_env(name):
    with here():
        env=lab.environment(name)
    env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONIOENCODING="utf-8",PYTHONUTF8="1",
               PYTHONHASHSEED=str(SEED),CUBLAS_WORKSPACE_CONFIG=":4096:8")
    return env

def state(phase, **extra):
    write(ROOT/"worker.json",dict(at=now(),pid=os.getpid(),phase=phase,**extra))

def verify_gate():
    gate=read(ROOT/"gate.json")
    assert read(E2/"complete.json")["results"]==gate["receipt"]==sha(E2/"E2-续批验收.json")
    assert gate["manifest"]==sha(MANIFEST)
    for path,digest in gate["files"].items():
        assert sha(path)==digest, path
    return fingerprint(gate)

def receipt(spec):
    return ROOT/"games"/spec["stage"]/(spec["id"]+".json.gz")

def features(spec):
    return ROOT/"observations"/spec["stage"]/(spec["id"]+".npz")
