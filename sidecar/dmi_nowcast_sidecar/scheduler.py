"""apscheduler wiring for the radar cycle.

Two cadences: every ``interval_min`` ± jitter, or, with
``publication_offsets_sec``, at the moments DMI publishes
(``config.PollConfig.follow_publication``).

The scheduler owns no domain logic — it just fires :meth:`CycleEngine.run_cycle`
on the configured cadence and updates ``app.state.last_cycle_at`` so the
``/healthz`` endpoint can report freshness. Failures inside the cycle are
logged but never propagate up; the next firing is the retry.

Two post-cycle hooks, both optional and both isolated from the cycle:
``on_cycle_complete`` is synchronous and trivial (it stamps app state),
``after_cycle`` is awaited and may do real work off the loop (Web Push
evaluation and fan-out, website Phase D). An exception in either is logged
and swallowed — a notification that fails must never cost the next radar
cycle.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable, Sequence

import structlog
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.base import BaseTrigger
from apscheduler.triggers.interval import IntervalTrigger

from .compute import CycleEngine, CycleResult

_log = structlog.get_logger(__name__)

#: Seconds between two full-range radar images.
FRAME_CADENCE_S = 600
#: No image has been published sooner than this after its image time: the
#: earliest of 8,195 took 12:01 (``config.PollConfig``). One minute of margin.
EARLIEST_PUBLICATION_S = 660
#: A run delayed by a busy event loop still runs, up to this late.
MISFIRE_GRACE_S = 30


class PublicationTrigger(BaseTrigger):
    """Fires at fixed offsets past every whole ten minutes, UTC."""

    def __init__(self, offsets_sec: Sequence[int]) -> None:
        self.offsets_sec = sorted(set(int(o) for o in offsets_sec))
        if not self.offsets_sec:
            raise ValueError("at least one publication offset is needed")
        if self.offsets_sec[0] < 0 or self.offsets_sec[-1] >= FRAME_CADENCE_S:
            raise ValueError(
                f"publication offsets must be in [0, {FRAME_CADENCE_S})",
            )

    def get_next_fire_time(
        self, previous_fire_time: datetime | None, now: datetime,
    ) -> datetime:
        after = now
        if previous_fire_time is not None:
            # Strictly after the run that just fired, or it would fire twice.
            after = max(now, previous_fire_time + timedelta(seconds=1))
        stamp = after.timestamp()
        slot = int(stamp // FRAME_CADENCE_S) * FRAME_CADENCE_S
        for offset in self.offsets_sec:
            if slot + offset >= stamp:
                return datetime.fromtimestamp(slot + offset, timezone.utc)
        return datetime.fromtimestamp(
            slot + FRAME_CADENCE_S + self.offsets_sec[0], timezone.utc,
        )

    def is_last(self, now: datetime) -> bool:
        """Whether ``now`` belongs to the last run of its ten minutes."""
        return now.timestamp() % FRAME_CADENCE_S >= self.offsets_sec[-1]


class CycleScheduler:
    """Wraps an AsyncIOScheduler around a single ``CycleEngine`` job."""

    def __init__(
        self,
        engine: CycleEngine,
        *,
        interval_min: int = 5,
        jitter_sec: int = 30,
        on_cycle_complete: Callable[[CycleResult], None] | None = None,
        after_cycle: Callable[[CycleResult], Awaitable[None]] | None = None,
        publication_offsets_sec: Sequence[int] | None = None,
    ) -> None:
        self.engine = engine
        self.interval_min = interval_min
        self.jitter_sec = jitter_sec
        self._on_complete = on_cycle_complete
        self._after_cycle = after_cycle
        self._publication = (
            PublicationTrigger(publication_offsets_sec)
            if publication_offsets_sec is not None else None
        )
        self._running = False
        self._scheduler = AsyncIOScheduler(timezone=timezone.utc)

    async def _run_if_due(self) -> None:
        """The publication job: run the cycle unless it cannot find anything.

        The offsets sit seconds apart, so one can come up while the cycle
        an earlier one started is still computing; it is dropped here rather
        than by apscheduler, which would log a warning each time.
        """
        if self._running:
            return
        now = datetime.now(timezone.utc)
        newest = self.engine.newest_frame_ts
        if (
            newest is not None
            and not self._publication.is_last(now)
            and (now - newest).total_seconds()
            < FRAME_CADENCE_S + EARLIEST_PUBLICATION_S
        ):
            return
        self._running = True
        try:
            await self._run_once()
        finally:
            self._running = False

    async def _run_once(self) -> None:
        """Single-cycle wrapper used as the apscheduler job target."""
        result = await self.engine.run_cycle()
        if self._on_complete is not None:
            try:
                self._on_complete(result)
            except Exception as exc:  # noqa: BLE001
                _log.warning("on_cycle_complete_hook_failed", error=str(exc))
        if self._after_cycle is not None:
            try:
                await self._after_cycle(result)
            except Exception as exc:  # noqa: BLE001
                _log.warning("after_cycle_hook_failed", error=str(exc))

    async def start(
        self, *, run_immediately: bool = True, wait: bool = True,
    ) -> None:
        """Run an initial cycle (optional), then start the recurring trigger.

        ``wait=False`` does not await that first cycle: it is scheduled as
        the job's first firing, right now, and runs in the background under
        the same ``max_instances=1`` guard as every later one — so the app
        can serve (``state.json`` from disk, ``/healthz``) while a cold
        first cycle takes its minute.
        """
        first_run: dict = {}
        if run_immediately and wait:
            _log.info("scheduler_starting", initial_cycle=True)
            await self._run_once()
        elif run_immediately:
            _log.info("scheduler_starting", initial_cycle=True, background=True)
            first_run["next_run_time"] = datetime.now(timezone.utc)
        if self._publication is not None:
            self._scheduler.add_job(
                self._run_if_due,
                trigger=self._publication,
                id="dmi_cycle",
                replace_existing=True,
                max_instances=len(self._publication.offsets_sec) + 1,
                coalesce=True,
                misfire_grace_time=MISFIRE_GRACE_S,
                **first_run,
            )
            self._scheduler.start()
            _log.info(
                "scheduler_running",
                publication_offsets_sec=self._publication.offsets_sec,
            )
            return
        self._scheduler.add_job(
            self._run_once,
            trigger=IntervalTrigger(
                minutes=self.interval_min,
                jitter=self.jitter_sec,
            ),
            id="dmi_cycle",
            replace_existing=True,
            max_instances=1,  # don't overlap if a cycle runs long
            coalesce=True,    # drop missed firings instead of running them all
            **first_run,
        )
        self._scheduler.start()
        _log.info(
            "scheduler_running",
            interval_min=self.interval_min,
            jitter_sec=self.jitter_sec,
        )

    async def shutdown(self) -> None:
        _log.info("scheduler_stopping")
        try:
            self._scheduler.shutdown(wait=False)
        except Exception as exc:  # noqa: BLE001
            _log.warning("scheduler_shutdown_error", error=str(exc))
        await self.engine.aclose()
