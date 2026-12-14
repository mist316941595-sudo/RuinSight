"""Reuse the archive's Rust worker pool while keeping all move code and budgets upstream."""

import asyncio
from concurrent.futures import ProcessPoolExecutor
import logging
import os
from pathlib import Path
import sys


def run():
    from fp.search import main as search

    sys.path.append(str(Path(os.environ['HOLDOUT_FOUL_ADAPTER'])))
    from framework_foul_seat import serve

    logging.basicConfig(level=logging.ERROR)
    with ProcessPoolExecutor(max_workers=4) as pool:
        class BorrowedPool:
            def __init__(self, max_workers):
                if max_workers != 4:
                    raise ValueError('Unexpected upstream worker count')

            def __enter__(self):
                return pool

            def __exit__(self, *exc):
                return False

        search.ProcessPoolExecutor = BorrowedPool
        asyncio.run(serve())


if __name__ == '__main__':
    run()
