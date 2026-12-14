"""Paths and immutable enrollment for the local four-arm exercise."""
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "跨队强化-20261209"
DEEP = HERE.parent / "新八队深测-20261207"
BLIND = HERE.parent / "泛化盲测-20261205"
sys.path[:0] = [str(PREVIOUS), str(DEEP), str(BLIND)]
import arena

RELEASE = arena.RELEASE
OLD = arena.CACHE / "turn"
LEGACY = OLD / "public-game-four-20261203"
NODES = OLD / "node-response-20261204"
GATE = OLD / "gate-audit-20261204"
HIST = arena.HIST
ARMS = {"frozen": (False, False), "response": (True, False), "value": (False, True), "both": (True, True)}
RIVALS = ("historical_foul", "released_kakuna", "native_fusion", "laplace")
ARM_LABELS = dict(frozen="冻结版", response="只换应招", value="只换价值", both="两项都换")
REG = HERE / "registration.json"
VALUE = HERE / "models" / "paired-value.json"
STOP = HERE / "STOP"
MODEL = PREVIOUS / "models" / "response" / "exp-016" / "best.pt"
PIN = "2c4fa8117352aa6c8659439850ea2b30147b7083734cc8ec381b023e9e29f910"
REFEREE = LEGACY / "terminal" / "particle.cjs"


def read(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    path = Path(path)
    data = (json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0, compresslevel=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.partial")
    tmp.write_bytes(data)
    for attempt in range(20):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(.025 * (attempt + 1))
    tmp.replace(path)


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def status(name, **obj):
    write(HERE / "state" / (name + ".json"), dict(time=now(), stamp=time.time(), pid=os.getpid(), **obj))


def stop_requested():
    return STOP.exists()


def runtime_env(directory, device="cuda"):
    env = arena.configure(directory, device)
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               CUDA_CACHE_PATH=str(arena.CACHE / "cuda"), TORCHINDUCTOR_CACHE_DIR=str(arena.CACHE / "inductor"),
               PAIR_HIST_SOURCE=str(HIST / ("foul-play-" + arena.FOUL_COMMIT)),
               PAIR_HIST_ENGINE=str(HIST / "engine046"))
    return env


def spawn(script, name, *args):
    log = HERE / "logs" / (name + ".log")
    log.parent.mkdir(exist_ok=True)
    with log.open("ab") as f:
        return subprocess.Popen([sys.executable, "-B", "-X", "utf8", "-u", str(HERE / script), *map(str, args)],
                                cwd=RELEASE, env=runtime_env(HERE / "state" / name), stdin=subprocess.DEVNULL,
                                stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)


def team_from_pack(pack):
    return tuple(sorted("".join(c.lower() for c in (s.split("|")[1] or s.split("|")[0]) if c.isalnum())
                        for s in pack.split("]")))


def preview_teams(player):
    a = [[], []]
    packet = (player["history"][0]["packet"] if player["history"] else player["current"])
    for line in packet["lines"]:
        if not line.startswith("|poke|"):
            continue
        _, _, side, details, *_ = line.split("|")
        a[int(side[1]) - 1].append("".join(c.lower() for c in details.split(",")[0] if c.isalnum()))
    return tuple(tuple(sorted(t)) for t in a)


def root_input(entry, kind):
    path = Path(entry[kind]["path"])
    assert sha(path) == entry[kind]["sha256"]
    return read(path)
