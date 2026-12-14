"""Start the sealed workers without running a batch bootstrap inside spawned native children."""

from pathlib import Path
import sys
from functools import wraps

sys.path.insert(0, str(Path(__file__).resolve().parent))


def retain_mask_failure(func):
    """A reset assertion can hide the specific original failure. It never supplies an action."""

    @wraps(func)
    def call(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except AssertionError as exc:
            cause = exc.__context__
            if not isinstance(cause, ValueError) or not str(cause).startswith(
                "Released action mask omits legal commands in public state "
            ):
                raise
            import traceback

            frames = traceback.extract_tb(exc.__traceback__)
            if not any(
                "ref.call" in (f.line or "") and "discarded" in (f.line or "")
                for f in frames
            ):
                raise
            raise ValueError(
                "Technical missing. Frozen A rejected the simulated menu. " + str(cause)
            ) from exc

    return call


def execute(name):
    import e2_batch as job
    from lab import guard, Pause

    if name == "recover":
        import psutil

        rec = job.read(job.ROOT / "state/screen-pid.json")
        if rec["script"] == "e2_batch.py" and psutil.pid_exists(rec["pid"]):
            prior = psutil.Process(rec["pid"])
            if any("e2_batch.py" in s for s in prior.cmdline()):
                try:
                    prior.wait(timeout=145)
                except psutil.TimeoutExpired:
                    raise RuntimeError("The earlier startup has not released its lock")
        name = "screen"
    if name == "screen":
        with guard("remaining") as free:
            if not free:
                return 42
            if (job.ROOT / "remaining-summary.json").exists():
                return 0
            import screen
            from unittest.mock import patch

            with patch.object(screen, "build", retain_mask_failure(screen.build)):
                job.screen_task()
    else:
        from e2_play import play_lane

        import bridge
        from unittest.mock import patch

        with patch.object(bridge, "start", retain_mask_failure(bridge.start)):
            return play_lane(name)
    return 0


if __name__ == "__main__":
    import e2_batch as ctx

    try:
        sys.exit(execute(sys.argv[1]))
    except ctx.Pause:
        sys.exit(75)
