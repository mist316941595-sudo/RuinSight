"""Run the unmodified historical protocol with a resident pool, as in the full-game evaluation."""
import asyncio
from concurrent.futures import ProcessPoolExecutor
import logging, os, runpy

def main():
    from fp.search import main as search
    logging.basicConfig(level=logging.ERROR)
    serve=runpy.run_path(os.environ["LEGACY_FOUL_SEAT"])["serve"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        class BorrowedPool:
            def __init__(self,max_workers):
                assert max_workers==4
            def __enter__(self):return pool
            def __exit__(self,*exc):return False
        search.ProcessPoolExecutor=BorrowedPool
        asyncio.run(serve())

if __name__=="__main__":main()
