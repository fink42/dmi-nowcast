"""CycleScheduler — basic wiring + lifecycle.

Doesn't exercise the actual 5-minute trigger (apscheduler's interval
trigger is well-tested upstream); we just confirm that ``start`` calls
``run_cycle``, ``shutdown`` is clean, and both post-cycle hooks fire —
the synchronous ``on_cycle_complete`` and the awaited ``after_cycle``
(Web Push, Phase D) — with an exception in either one contained.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from dmi_nowcast_sidecar.compute import CycleEngine, CycleResult
from dmi_nowcast_sidecar.config import Config
from dmi_nowcast_sidecar.scheduler import CycleScheduler, PublicationTrigger


@pytest.mark.asyncio
async def test_start_runs_initial_cycle(minimal_config: Config) -> None:
    engine = CycleEngine(minimal_config)
    engine.run_cycle = AsyncMock(  # type: ignore[method-assign]
        return_value=CycleResult(state=None, error="mocked"),
    )
    on_complete = MagicMock()
    scheduler = CycleScheduler(
        engine, interval_min=5, jitter_sec=30, on_cycle_complete=on_complete,
    )
    try:
        await scheduler.start(run_immediately=True)
        engine.run_cycle.assert_awaited_once()
        # On-complete hook fires once for the initial cycle.
        on_complete.assert_called_once()
        args = on_complete.call_args[0]
        assert isinstance(args[0], CycleResult)
    finally:
        await scheduler.shutdown()


@pytest.mark.asyncio
async def test_start_can_skip_initial_cycle(minimal_config: Config) -> None:
    engine = CycleEngine(minimal_config)
    engine.run_cycle = AsyncMock(  # type: ignore[method-assign]
        return_value=CycleResult(state=None, error=None),
    )
    scheduler = CycleScheduler(engine)
    try:
        await scheduler.start(run_immediately=False)
        engine.run_cycle.assert_not_awaited()
    finally:
        await scheduler.shutdown()


@pytest.mark.asyncio
async def test_on_complete_hook_failure_does_not_crash_cycle(
    minimal_config: Config,
) -> None:
    """If the on_cycle_complete callback raises, the cycle itself must
    not propagate that exception — we only log it."""
    engine = CycleEngine(minimal_config)
    engine.run_cycle = AsyncMock(  # type: ignore[method-assign]
        return_value=CycleResult(state=None),
    )

    def _boom(_r: CycleResult) -> None:
        raise RuntimeError("kaboom")

    scheduler = CycleScheduler(engine, on_cycle_complete=_boom)
    try:
        # Must not raise.
        await scheduler.start(run_immediately=True)
    finally:
        await scheduler.shutdown()


@pytest.mark.asyncio
async def test_shutdown_closes_engine(minimal_config: Config) -> None:
    engine = CycleEngine(minimal_config)
    engine.run_cycle = AsyncMock(  # type: ignore[method-assign]
        return_value=CycleResult(state=None),
    )
    engine.aclose = AsyncMock()  # type: ignore[method-assign]
    scheduler = CycleScheduler(engine)
    await scheduler.start(run_immediately=False)
    await scheduler.shutdown()
    engine.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_after_cycle_hook_is_awaited_after_the_sync_hook(
    minimal_config: Config,
) -> None:
    """The async hook runs once per cycle, with the cycle's result, and
    after the synchronous one (which stamps app.state)."""
    engine = CycleEngine(minimal_config)
    result = CycleResult(state=None, error=None)
    engine.run_cycle = AsyncMock(return_value=result)  # type: ignore[method-assign]
    order: list[str] = []
    seen: list[CycleResult] = []

    async def _after(r: CycleResult) -> None:
        order.append("after")
        seen.append(r)

    scheduler = CycleScheduler(
        engine,
        on_cycle_complete=lambda _r: order.append("sync"),
        after_cycle=_after,
    )
    try:
        await scheduler.start(run_immediately=True)
        assert order == ["sync", "after"]
        assert seen == [result]
    finally:
        await scheduler.shutdown()


@pytest.mark.asyncio
async def test_after_cycle_hook_failure_does_not_crash_cycle(
    minimal_config: Config,
) -> None:
    """A push fan-out that blows up must cost a notification, never the
    radar cycle."""
    engine = CycleEngine(minimal_config)
    engine.run_cycle = AsyncMock(  # type: ignore[method-assign]
        return_value=CycleResult(state=None),
    )

    async def _boom(_r: CycleResult) -> None:
        raise RuntimeError("push exploded")

    scheduler = CycleScheduler(engine, after_cycle=_boom)
    try:
        await scheduler.start(run_immediately=True)  # must not raise
    finally:
        await scheduler.shutdown()


# --- Following DMI's publication moments ------------------------------------

T0 = datetime(2026, 12, 26, 12, 30, tzinfo=timezone.utc)


def _at(minute: int, second: int) -> datetime:
    return T0 + timedelta(minutes=minute, seconds=second)


def test_publication_trigger_walks_the_offsets_and_rolls_over() -> None:
    trigger = PublicationTrigger([186, 125, 540])
    fired: list[datetime] = []
    previous, now = None, _at(0, 0)
    for _ in range(4):
        previous = trigger.get_next_fire_time(previous, now)
        fired.append(previous)
        # apscheduler asks again a moment after each firing.
        now = previous + timedelta(milliseconds=3)
    assert fired == [_at(2, 5), _at(3, 6), _at(9, 0), _at(12, 5)]


def test_publication_trigger_does_not_repeat_a_firing() -> None:
    """Asked at the very instant it fired, it gives the next one."""
    trigger = PublicationTrigger([125, 186])
    assert trigger.get_next_fire_time(_at(2, 5), _at(2, 5)) == _at(3, 6)


@pytest.mark.parametrize("offsets", [[], [-1], [600]])
def test_publication_trigger_refuses_impossible_offsets(offsets) -> None:
    with pytest.raises(ValueError):
        PublicationTrigger(offsets)


def _follower(
    config: Config, monkeypatch, *, now: datetime, newest: datetime | None,
) -> tuple[CycleScheduler, AsyncMock]:
    import dmi_nowcast_sidecar.scheduler as module

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: ANN001
            return now

    monkeypatch.setattr(module, "datetime", _Clock)
    engine = CycleEngine(config)
    engine._last_frame_ts = newest
    engine.run_cycle = AsyncMock(  # type: ignore[method-assign]
        return_value=CycleResult(state=None),
    )
    scheduler = CycleScheduler(engine, publication_offsets_sec=[125, 186, 540])
    return scheduler, engine.run_cycle


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("now", "newest", "runs"),
    [
        (_at(2, 5), None, 1),            # nothing computed yet
        (_at(2, 5), _at(-20, 0), 1),     # the 12:20 image may be out
        (_at(3, 6), _at(-10, 0), 0),     # it is in service, the next is 9 min off
        (_at(9, 0), _at(-10, 0), 1),     # the last run always goes
        (_at(3, 6), _at(-40, 0), 1),     # an outage: keep looking
    ],
)
async def test_publication_job_runs_only_when_an_image_can_be_new(
    minimal_config: Config, monkeypatch, now, newest, runs,
) -> None:
    scheduler, run_cycle = _follower(
        minimal_config, monkeypatch, now=now, newest=newest,
    )
    await scheduler._run_if_due()
    assert run_cycle.await_count == runs


@pytest.mark.asyncio
async def test_publication_job_does_not_overlap_and_recovers(
    minimal_config: Config, monkeypatch,
) -> None:
    scheduler, run_cycle = _follower(
        minimal_config, monkeypatch, now=_at(2, 5), newest=None,
    )
    release = asyncio.Event()

    async def _slow() -> CycleResult:
        await release.wait()
        raise RuntimeError("a failed run must not block the next one")

    run_cycle.side_effect = _slow
    first = asyncio.create_task(scheduler._run_if_due())
    await asyncio.sleep(0)
    await scheduler._run_if_due()
    assert run_cycle.await_count == 1
    release.set()
    with pytest.raises(RuntimeError):
        await first
    run_cycle.side_effect = None
    await scheduler._run_if_due()
    assert run_cycle.await_count == 2


@pytest.mark.asyncio
async def test_publication_schedule_is_used_when_configured(
    minimal_config: Config,
) -> None:
    engine = CycleEngine(minimal_config)
    engine.run_cycle = AsyncMock(  # type: ignore[method-assign]
        return_value=CycleResult(state=None),
    )
    offsets = minimal_config.poll.publication_offsets_sec
    scheduler = CycleScheduler(engine, publication_offsets_sec=offsets)
    try:
        await scheduler.start(run_immediately=True)
        engine.run_cycle.assert_awaited_once()
        job = scheduler._scheduler.get_job("dmi_cycle")
        assert isinstance(job.trigger, PublicationTrigger)
        assert int(job.next_run_time.timestamp()) % 600 in offsets
    finally:
        await scheduler.shutdown()
