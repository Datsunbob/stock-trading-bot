import asyncio
import time

from tradebots import data


def test_live_requests_go_first_and_the_limit_holds():
    gate, order = data.Gate(per_minute=6000, burst=1), []

    async def ask(name, priority):
        data.PRIORITY.set(priority)
        await gate.wait()
        order.append(name)

    async def main():
        await gate.wait()
        old = [asyncio.create_task(ask("history", data.HISTORY)) for _ in range(20)]
        await asyncio.sleep(0)
        await asyncio.gather(*old, *(asyncio.create_task(ask("live", data.LIVE)) for _ in range(5)))
    t = time.monotonic()
    asyncio.run(main())
    assert order.index("history") >= 4 and order[-1] == "history" and len(order) == 25
    assert time.monotonic() - t > 0.2
    asyncio.run(ask("again", 0))  # works in a new event loop


def test_a_cancelled_request_gives_up_its_turn():
    gate = data.Gate(per_minute=600, burst=1)

    async def main():
        await gate.wait()
        a = asyncio.create_task(gate.wait())
        await asyncio.sleep(0)
        a.cancel()
        await asyncio.wait_for(gate.wait(), 1)
    asyncio.run(main())
