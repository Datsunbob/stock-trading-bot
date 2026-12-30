import asyncio
import importlib
import logging
import os
import time

from .. import config

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)


async def stage(name, root):
    module, _, func = name.partition(":")
    print(f"STAGE {name}", flush=True)
    await getattr(importlib.import_module(f"tradebots.newslab.{module}"), func or "main")(root)
    print(f"STAGE DONE {name}", flush=True)


async def run():
    root = config.DATA_DIR / "news"
    root.mkdir(parents=True, exist_ok=True)
    for name in filter(None, os.environ.get("STAGES", "").split(",")):
        await asyncio.gather(*(stage(x, root) for x in name.split("+")))  # a+b run side by side
    print("ALL STAGES DONE", flush=True)


try:
    asyncio.run(run())
except Exception:
    logging.exception("STAGE FAILED")
time.sleep(10 ** 8)  # finished: stay idle instead of restarting
