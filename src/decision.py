"""A seat-local recorder. Commit only the command the referee accepted."""

from lab import fingerprint
from dataclasses import dataclass, field
import time


class ProtocolError(RuntimeError):
    pass


def command_map(row):
    legal = row["packet"]["legal"]
    if len(set(legal)) != len(legal) or not legal:
        raise ProtocolError("bad menu")
    if row["node"].state["fallback"]:
        raise ProtocolError("observation incomplete")
    reverse = {a: [] for a in legal}
    for token, a in sorted(row["node"].commands.items()):
        if a not in reverse:
            raise ProtocolError("detached slot")
        reverse[a].append(int(token))
    prior = {
        c: sum(float(row["prior"][t]) for t, a in row["orders"].items() if c == a)
        for c in legal
    }
    return reverse, prior


def resolve(ref, proposal, confirmed, allowed, late=False):
    if ref not in allowed:
        raise ProtocolError("invalid reference")
    if confirmed and not late and proposal in allowed:
        return proposal
    return ref


@dataclass
class Session:
    game: str
    seat: int
    history: object
    last: int = -1
    request: str = ""
    pending: object = None
    blocked: bool = False
    observed: int = 0
    committed: int = 0
    timings: list = field(default_factory=list)

    def reject(self):
        self.pending = None
        self.blocked = True

    def accept(self):
        if not self.pending:
            return False
        row, cmd = self.pending
        slot = self.history.commit(row, cmd, False)
        if row["node"].commands[slot] != cmd:
            raise ProtocolError("slot round trip")
        self.pending = None
        self.committed += 1
        return True

    def fast(self, packet):
        from private_inputs import own_packet

        t = time.perf_counter()
        if self.blocked or packet.get("seat") != self.seat:
            raise ProtocolError("wrong session")
        i = packet["id"]
        if packet["req"].get("wait") or i < self.last:
            return None
        clean = own_packet(
            {
                k: packet[k]
                for k in ("req", "legal", "lines", "own", "preview")
                if k in packet
            },
            self.seat,
        )
        key = fingerprint([self.game, self.seat, i, clean])
        if i == self.last:
            if key == self.request:
                return None
            self.reject()
            raise ProtocolError("request correction")
        self.accept()
        (row,) = self.history.observe(
            [
                dict(
                    clean,
                    game=self.game,
                    seat=self.seat,
                    id=i,
                    arenaBatch=packet["arenaBatch"],
                )
            ]
        )
        self.observed += 1
        reverse, mass = command_map(row)
        slot = max(sorted(row["orders"]), key=row["prior"].__getitem__)
        cmd = row["orders"][slot]
        if cmd != row["actor"] or not reverse[cmd]:
            raise ProtocolError("unwritable choice")
        self.pending = (row, cmd)
        self.request = key
        self.last = i
        self.timings.append(time.perf_counter() - t)
        return cmd, dict(
            policy="K",
            view=row["node"].original_observation_sha,
            slot=int(slot),
            unmapped=sum(not v for v in reverse.values()),
            mass=mass[cmd],
        )

    def stage(self, rqid, key, proposed, confirmed, late=False):
        if not self.pending or self.blocked or rqid != self.last or key != self.request:
            return None
        row, old = self.pending
        allowed = {k for k, v in command_map(row)[0].items() if v}
        cmd = resolve(old, proposed, confirmed, allowed, late)
        self.pending = (row, cmd)
        return cmd
