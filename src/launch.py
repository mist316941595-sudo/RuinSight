import sys, subprocess
from lab import RUN, SRC, RELEASE, guard, environment


def run(name):
    with guard(name) as ok:
        if not ok:
            raise RuntimeError("stage already running")
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-u", str(SRC / (name + ".py"))],
            env=environment(name),
            cwd=RELEASE,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ).returncode


if __name__ == "__main__":
    sys.exit(run(sys.argv[1]))
