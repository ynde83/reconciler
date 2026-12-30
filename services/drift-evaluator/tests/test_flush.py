import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[3] / "scripts"))

from evaluator import main
from evaluator.drift import DriftReport


# fake jetstream that records or fails publishes
class FakeJS:
    def __init__(self, fail=False):
        self.fail = fail
        self.sent = []

    # record the msg id or raise when failing
    async def publish(self, subject, payload, headers=None, timeout=None):
        if self.fail:
            raise TimeoutError("nats unavailable")
        self.sent.append(headers["Nats-Msg-Id"])
        return SimpleNamespace(stream="MLOPS", seq=len(self.sent), duplicate=None)


EVENT = {"id": "evt-0000abcd", "type": "test"}
DRIFT = DriftReport({"f3": 1.0, "f7": 1.0, "f9": 1.0}, ["f3", "f7", "f9"], 1.0, True)


# reset the pending event and the detector around each test
@pytest.fixture(autouse=True)
def clean():
    main.state["pending_event"] = None
    main.detector.__init__(cooldown_sec=300)
    yield
    main.state["pending_event"] = None
    main.detector.__init__(cooldown_sec=300)


def test_pending_cleared_after_success():
    js = FakeJS()
    main.state["pending_event"] = EVENT
    asyncio.run(main.flush_pending(js))
    assert main.state["pending_event"] is None
    assert js.sent == ["evt-0000abcd"]


def test_pending_kept_after_failure():
    js = FakeJS(fail=True)
    main.state["pending_event"] = EVENT
    asyncio.run(main.flush_pending(js))
    assert main.state["pending_event"] == EVENT
    assert js.sent == []


def test_retry_uses_same_id():
    main.state["pending_event"] = EVENT
    asyncio.run(main.flush_pending(FakeJS(fail=True)))
    js = FakeJS()
    asyncio.run(main.flush_pending(js))
    assert js.sent == ["evt-0000abcd"]


def test_cooldown_starts_only_after_publish():
    main.state["pending_event"] = EVENT
    asyncio.run(main.flush_pending(FakeJS(fail=True)))
    assert main.detector.cooldown_remaining(time.time()) == 0
    asyncio.run(main.flush_pending(FakeJS()))
    assert main.detector.cooldown_remaining(time.time()) > 0


def test_nats_outage_gives_one_event(monkeypatch):
    js = FakeJS(fail=True)
    built = []

    # count built events, keep the real builder
    def build(*args, **kwargs):
        event = {"id": f"evt-{len(built)}"}
        built.append(event)
        return event

    # run the loop with nats down, then bring it back
    async def scenario():
        task = asyncio.create_task(main.check_loop())
        await asyncio.sleep(0.2)
        js.fail = False
        await asyncio.sleep(0.2)
        task.cancel()

    monkeypatch.setattr(main, "CHECK_INTERVAL", 0.01)
    monkeypatch.setattr(main, "run_check", lambda: DRIFT)
    monkeypatch.setattr(main, "build_event", build)
    monkeypatch.setitem(main.state, "js", js)
    asyncio.run(scenario())
    assert len(built) == 1
    assert js.sent == ["evt-0"]
