"""Read archived dependencies in place. All new writes belong under RUN."""

from pathlib import Path
import os, sys, time, hashlib, json, contextlib
from run_lock import file_lock

SRC = Path(__file__).resolve().parent
BASE = SRC.parent
ARCH = BASE / "research"
PHASE1 = ARCH / "搜索教师验证-20261211"
LAST = ARCH / "候选扩展整局盲测-20261212"
PLAN = ARCH / "RuinSight-2.0-最终方案-20261212" / "RuinSight-2.0-最终方案.md"
RUN = BASE / "runs" / "20261212-01"
sys.path.append(str(PHASE1))
sys.path.append(str(ARCH / "support"))
from teacher_lab import (
    read,
    write,
    sha,
    now,
    arena,
    RELEASE,
    OLD,
    BLIND,
    FOULPY,
    FOULPIN,
    TERMINAL,
    runtime_env,
    fingerprint,
)


def environment(name):
    e = runtime_env(RUN / "runtime" / name)
    e.update(
        CF4_PINNED=str(FOULPIN),
        PAIR_HIST_PYTHON=str(FOULPY),
        PYTHONWARNINGS="ignore",
        PYTHONPATH=os.pathsep.join([e["PYTHONPATH"], str(OLD), str(PHASE1), str(SRC)]),
        PYTHONUNBUFFERED="1",
    )
    return e


def folder(kind, idx):
    return RUN / kind / (idx + ".json.gz")


def save_text(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial-" + str(os.getpid()))
    tmp.write_text(body, encoding="utf-8-sig")
    for t in range(20):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(0.08)
    tmp.replace(path)


def report(stage, phase, **info):
    write(
        RUN / "state" / f"{stage}.json",
        dict(time=now(), pid=os.getpid(), stage=stage, phase=phase, **info),
    )


class Pause(Exception):
    pass


def check():
    if (RUN / "PAUSE").exists():
        raise Pause()


@contextlib.contextmanager
def guard(name):
    with file_lock(RUN / (name + ".lock")) as acquired:
        yield acquired


def verify(stage):
    seal = read(RUN / (stage + "-pin.json"))
    for k, v in seal["files"].items():
        if not Path(k).is_file() or sha(k) != v:
            raise RuntimeError("file changed: " + str(k))
    return fingerprint(seal)


def pin(stage, files, protocol):
    dest = RUN / (stage + "-pin.json")
    with guard("seal-" + stage) as ok:
        if not ok:
            raise RuntimeError("busy")
        if not dest.exists():
            write(
                dest,
                dict(
                    created=now(),
                    protocol=protocol,
                    files={str(k): sha(k) for k in files},
                ),
            )
        else:
            assert read(dest)["protocol"] == protocol
    return verify(stage)
