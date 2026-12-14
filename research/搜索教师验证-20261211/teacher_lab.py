"""Study-local paths and process environment. Only the source reader opens complete team sheets."""
from pathlib import Path
import time, os, sys, json, subprocess, hashlib, gzip
from run_lock import file_lock
from contextlib import contextmanager

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/"应招价值四组对照-20261209"
sys.path.append(str(OLD))
from factor_common import read, write, sha, now, arena, RELEASE, LEGACY, BLIND, runtime_env
REG=ROOT/"registration.json"
STOP=ROOT/"STOP"
PIN=ROOT/"freeze.json"
TERMINAL=LEGACY/"terminal"
FOULPY=arena.CACHE/"foul-venv/Scripts/python.exe"
FOULPIN=arena.CACHE/"turn/a-nextdesign-20261203/paired-linux-style/bundle/pinned"
def env(name):
    r=runtime_env(ROOT/"runtime"/name)
    r.update(CF4_PINNED=str(FOULPIN),PAIR_HIST_PYTHON=str(FOULPY),PYTHONWARNINGS="ignore",
        PYTHONPATH=os.pathsep.join([r["PYTHONPATH"],str(OLD),str(ROOT)]))
    return r

def proc(script,lane,*args,detached=False):
    (ROOT/"logs").mkdir(exist_ok=True)
    flags=subprocess.CREATE_NO_WINDOW
    if detached:flags|=subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_BREAKAWAY_FROM_JOB if os.environ.get("RS_BREAK") else subprocess.CREATE_NEW_PROCESS_GROUP
    with (ROOT/"logs"/(lane+".log")).open("ab") as out:
        return subprocess.Popen([sys.executable,"-B","-X","utf8","-u",str(ROOT/script),*map(str,args)],cwd=RELEASE,
            env=env(lane),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,creationflags=flags)

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=True,separators=(",",":")).encode()).hexdigest()

def status(lane,phase,**values):
    write(ROOT/"state"/(lane+".json"),dict(pid=os.getpid(),time=now(),stamp=time.time(),phase=phase,**values))

@contextmanager
def lock(key):
    with file_lock(ROOT / "locks" / (key + ".lock")) as acquired:
        yield acquired

class Paused(Exception):pass
def check():
    if STOP.exists():raise Paused()

def verify_pins():
    pins=read(PIN)
    assert pins["registration"]==sha(REG)
    for path,expected in pins["files"].items():
        assert sha(Path(path))==expected,path
    return sha(PIN)

def path_for(part,cid):
    return ROOT/part/(cid+".json.gz")
