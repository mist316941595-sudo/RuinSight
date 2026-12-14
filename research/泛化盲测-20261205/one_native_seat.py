"""Keep only the frozen native worker for the seat this process is playing."""

import multiprocessing as mp
from queue import Queue
from threading import Thread

from live_neural_arena import NativeSeats, pump_native, worker


class ActivePipe:
    def __init__(self):
        self.by_seat = {}

    def __getitem__(self, seat):
        return self.by_seat[seat]

    def __iter__(self):
        return iter(self.by_seat.values())

    def __len__(self):
        return len(self.by_seat)


class OneNativeSeat(NativeSeats):
    def __init__(self, args, bank):
        self.ctx = mp.get_context('spawn')
        self.proposals, self.bank = args.proposals, bank
        self.pipes, self.jobs = ActivePipe(), []
        self.bus = Queue()

    def activate(self, seat):
        if seat in self.pipes.by_seat:
            if self.jobs[0].is_alive():
                return
        self.close()
        self.bus = Queue()
        parent, child = self.ctx.Pipe()
        process = self.ctx.Process(target=worker, args=(child, self.bank, self.proposals, seat))
        try:
            process.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.pipes.by_seat[seat] = parent
        self.jobs.append(process)
        try:
            if not parent.poll(100):
                raise RuntimeError('Public native worker did not initialize')
            message = parent.recv()
            if message['kind'] != 'ready':
                raise RuntimeError(message)
            Thread(target=pump_native, args=(parent, self.bus), daemon=True).start()
        except BaseException:
            self.close()
            raise

    def close(self):
        super().close()
        self.pipes.by_seat.clear()
        self.jobs.clear()
