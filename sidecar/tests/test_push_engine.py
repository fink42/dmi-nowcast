"""The push decision state machine — the part that spams or stays silent.

Every sequence below is written on the radar clock at the 10-minute
fullRange cadence, because that is the clock the machine actually
advances on.

``_drive`` pins ``persistence_obs=2`` deliberately, and it is the one
place in this file where the number is not the shipped one. The streak is
the mechanism under test here — a rule that fires on the first
observation has no streak to reset, defer or carry across a re-arm, and
half of these sequences would collapse into a single step. The SHIPPED
rule is one observation (``push_rules.DEFAULT_PERSISTENCE_OBS``, decided
2026-09-13); ``test_the_shipped_rule_is_one_observation`` below pins that,
and the service-level behaviour lives in ``test_push_backend.py``.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from dmi_nowcast_core.push_rules import (
    DEFAULT_PERSISTENCE_OBS,
    DEFAULT_REARM_AFTER_MIN,
)

from dmi_nowcast_sidecar.push.engine import (
    INITIAL_STATE,
    Decision,
    Observation,
    QuietHours,
    Rules,
    SubState,
    evaluate,
    in_quiet_hours,
)

CADENCE = timedelta(minutes=10)
#: A June day: Copenhagen is CEST (UTC+2), far from any quiet window.
T0 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
CPH = "Europe/Copenhagen"
UTC = timezone.utc


def _obs(
    step: int,
    p: float | None,
    *,
    eta: float | None = None,
    mm: float | None = None,
    observed: float | None = None,
    base: datetime = T0,
) -> Observation:
    return Observation(
        radar_ts_utc=base + step * CADENCE,
        p_rain=p,
        eta_min=eta,
        intensity_mm_h=mm,
        observed_mm_h=observed,
    )


def _drive(
    probs,
    *,
    threshold_pct: int = 60,
    state: SubState = INITIAL_STATE,
    quiet: QuietHours | None = None,
    tz: str = CPH,
    # Two observations, so every sequence has a streak to observe. See the
    # module docstring — this is not the shipped persistence. The
    # all-clear is off here: these sequences pin the ARMING, whose actions
    # the all-clear never changes; its own tests enable it explicitly.
    rules: Rules = Rules(persistence_obs=2, allclear_enabled=False),
    eta: float | None = None,
    observed: float | None = None,
    base: datetime = T0,
    now_at_radar: bool = False,
):
    """Feed a probability sequence; return (actions, states, observations)."""
    actions: list[str] = []
    states: list[SubState] = []
    observations: list[Observation] = []
    for i, p in enumerate(probs):
        obs = _obs(i, p, eta=eta, observed=observed, base=base)
        now_utc = (
            obs.radar_ts_utc
            if now_at_radar
            else obs.radar_ts_utc + timedelta(minutes=2)
        )
        decision = evaluate(
            state,
            obs,
            threshold_pct=threshold_pct,
            quiet=quiet,
            tz=tz,
            now_utc=now_utc,
            rules=rules,
        )
        state = decision.state
        actions.append(decision.action)
        states.append(state)
        observations.append(obs)
    return actions, states, observations


# --------------------------------------------------------------------------
# Persistence: one frame of clutter never pushes
# --------------------------------------------------------------------------


def test_initial_state_is_armed_and_empty() -> None:
    assert INITIAL_STATE == SubState(
        armed=True, streak=0, below_since_utc=None, last_eval_radar_ts=None
    )


def test_one_wet_observation_does_not_fire() -> None:
    actions, states, _ = _drive([0.9])
    assert actions == ["none"]
    assert states[-1].armed is True
    assert states[-1].streak == 1


def test_two_consecutive_wet_fire_exactly_once() -> None:
    actions, states, _ = _drive([0.9, 0.9])
    assert actions == ["none", "notify"]
    assert states[-1].armed is False
    assert states[-1].below_since_utc is None


def test_dry_observation_between_two_wet_resets_the_streak() -> None:
    actions, states, _ = _drive([0.9, 0.1, 0.9])
    assert actions == ["none", "none", "none"]
    assert states[1].streak == 0
    assert states[-1].streak == 1
    assert states[-1].armed is True


def test_probability_exactly_at_threshold_fires() -> None:
    actions, _, _ = _drive([0.60, 0.60], threshold_pct=60)
    assert actions == ["none", "notify"]


def test_probability_just_below_threshold_never_fires() -> None:
    actions, states, _ = _drive([0.59] * 6, threshold_pct=60)
    assert "notify" not in actions
    assert states[-1].streak == 0


def test_none_probability_never_counts_as_over() -> None:
    actions, states, _ = _drive([None] * 6)
    assert actions == ["none"] * 6
    assert states[-1].streak == 0


def test_none_probability_is_no_observation() -> None:
    # A lead that went missing is not evidence of rain, and not evidence
    # of dry either. It is skipped, exactly as every replay skips a null
    # row: the streak neither breaks nor advances across the gap.
    actions, states, _ = _drive([0.9, None, 0.9])
    assert actions == ["none", "none", "notify"]
    assert states[1].streak == 1


def test_none_while_disarmed_does_not_start_the_dry_clock() -> None:
    """A nodata gap after a push must not re-arm the subscription.

    Before R2 a None reading started (or kept) the 60-minute dry clock, so
    a six-frame nodata gap straight after a warning re-armed it and the
    first wet frame after the gap warned again.
    """
    rules = Rules(persistence_obs=1, allclear_enabled=False)
    probs = [0.9] + [None] * 7 + [0.9]
    actions, states, _ = _drive(probs, rules=rules)
    assert actions[0] == "notify"
    assert all(s.below_since_utc is None for s in states[1:8])
    assert all(s.streak == states[0].streak for s in states[1:8])
    assert actions[-1] == "none" and states[-1].armed is False


def _replay_skipping_nulls(probs, rules, *, threshold_pct=60, eta=None):
    """The replays' contract: rows with a null probability are skipped."""
    state = INITIAL_STATE
    out = []
    for i, p in enumerate(probs):
        if p is None:
            continue
        obs = _obs(i, p, eta=eta)
        decision = evaluate(
            state, obs, threshold_pct=threshold_pct, quiet=None, tz=CPH,
            now_utc=obs.radar_ts_utc + timedelta(minutes=2), rules=rules,
        )
        state = decision.state
        out.append((i, decision.action, decision.state))
    return out


def _engine_over_everything(probs, rules, *, threshold_pct=60, eta=None):
    state = INITIAL_STATE
    out = []
    for i, p in enumerate(probs):
        obs = _obs(i, p, eta=eta)
        decision = evaluate(
            state, obs, threshold_pct=threshold_pct, quiet=None, tz=CPH,
            now_utc=obs.radar_ts_utc + timedelta(minutes=2), rules=rules,
        )
        state = decision.state
        if p is None:
            assert decision.action == "none"
            continue
        out.append((i, decision.action, decision.state))
    return out


def _without_bookkeeping(state: SubState) -> SubState:
    return SubState(
        armed=state.armed, streak=state.streak,
        below_since_utc=state.below_since_utc, last_eval_radar_ts=None,
        notified=state.notified, below_streak=state.below_streak,
        all_clear_sent=state.all_clear_sent,
    )


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("persistence", [1, 2])
def test_none_rows_are_equivalent_to_skipping_them(seed, persistence) -> None:
    """Engine over a series WITH None rows == engine over the same series
    with those rows REMOVED (the replays' behaviour), decision for decision
    and state for state — apart from ``last_eval_radar_ts`` bookkeeping.

    Random series mixing wet runs, dry spells long enough to re-arm and
    nodata gaps both short and long, with the all-clear on.
    """
    rng = random.Random(seed * 7 + persistence)
    probs: list[float | None] = []
    while len(probs) < 300:
        kind = rng.random()
        run = rng.randint(1, 9)
        if kind < 0.25:
            probs += [None] * run
        elif kind < 0.55:
            probs += [rng.uniform(0.6, 1.0) for _ in range(run)]
        else:
            probs += [rng.uniform(0.0, 0.59) for _ in range(run)]
    rules = Rules(persistence_obs=persistence, allclear_enabled=True)
    eta = rng.choice([None, 20.0, 1.0])
    engine = _engine_over_everything(probs, rules, eta=eta)
    replay = _replay_skipping_nulls(probs, rules, eta=eta)
    assert [(i, a) for i, a, _ in engine] == [(i, a) for i, a, _ in replay]
    assert [_without_bookkeeping(s) for _, _, s in engine] == [
        _without_bookkeeping(s) for _, _, s in replay
    ]
    # And the property is not vacuous: the series did fire and did re-arm.
    actions = [a for _, a, _ in replay]
    assert actions.count("notify") + actions.count("already_raining") >= 1


def test_persistence_one_fires_on_the_first_wet_observation() -> None:
    actions, _, _ = _drive([0.9, 0.9], rules=Rules(persistence_obs=1, allclear_enabled=False))
    assert actions == ["notify", "none"]


def test_the_shipped_rule_is_one_observation() -> None:
    """``Rules()`` is the product contract, and it comes from one module.

    DECIDE-14, 2026-09-13: the fan-out required two observations while the
    scoreboard, the threshold fit's replay, the page and the benchmark all
    required one, so the table in service was fitted for a rule nobody
    was on. One observation now, everywhere, and the constant lives in
    ``dmi_nowcast_core.push_rules`` so it cannot be forked again.
    """
    assert Rules().persistence_obs == DEFAULT_PERSISTENCE_OBS == 1
    assert Rules().rearm_after_min == DEFAULT_REARM_AFTER_MIN == 60
    actions, _, _ = _drive([0.9, 0.9], rules=Rules())
    assert actions == ["notify", "none"]


def test_persistence_three_needs_three_consecutive() -> None:
    actions, _, _ = _drive(
        [0.9, 0.9, 0.1, 0.9, 0.9, 0.9], rules=Rules(persistence_obs=3)
    )
    assert actions == ["none", "none", "none", "none", "none", "notify"]


# --------------------------------------------------------------------------
# Hysteresis: disarm on push, re-arm only after 60 dry minutes
# --------------------------------------------------------------------------


def test_wet_observations_after_firing_keep_it_disarmed() -> None:
    actions, states, _ = _drive([0.9] * 10)
    assert actions.count("notify") == 1
    assert actions.index("notify") == 1
    assert states[-1].armed is False
    assert states[-1].below_since_utc is None


def test_rearm_happens_at_exactly_sixty_dry_minutes() -> None:
    # index 0,1 wet -> notify at 1. Index 2 is the first dry observation,
    # so the re-arm clock starts there: +50 is still disarmed, +60 armed.
    probs = [0.9, 0.9] + [0.0] * 8
    actions, states, obs = _drive(probs)
    assert actions == ["none", "notify"] + ["none"] * 8

    first_dry = obs[2].radar_ts_utc
    assert states[2].below_since_utc == first_dry
    by_offset = {
        int((o.radar_ts_utc - first_dry).total_seconds() // 60): s
        for o, s in zip(obs[2:], states[2:])
    }
    assert by_offset[50].armed is False
    assert by_offset[60].armed is True
    assert by_offset[60].below_since_utc is None
    assert by_offset[60].streak == 0


def test_a_wet_observation_restarts_the_dry_clock() -> None:
    # Dry from index 2; a wet blip at +30 min (index 5) clears
    # below_since, so the clock restarts at index 6.
    probs = [0.9, 0.9] + [0.0, 0.0, 0.0, 0.9] + [0.0] * 8
    actions, states, obs = _drive(probs)
    assert actions.count("notify") == 1
    assert states[5].below_since_utc is None
    assert states[6].below_since_utc == obs[6].radar_ts_utc
    # 50 min after the restart the sub is still disarmed...
    assert states[11].armed is False
    assert (obs[11].radar_ts_utc - obs[6].radar_ts_utc) == timedelta(minutes=50)
    # ...and re-arms only at the full hour.
    assert states[12].armed is True


def test_it_fires_again_after_rearming() -> None:
    probs = [0.9, 0.9] + [0.0] * 8 + [0.9, 0.9]
    actions, states, _ = _drive(probs)
    assert actions.count("notify") == 2
    assert [i for i, a in enumerate(actions) if a == "notify"] == [1, 11]
    assert states[-1].armed is False


def test_over_threshold_while_disarmed_clears_below_since() -> None:
    probs = [0.9, 0.9, 0.0, 0.0, 0.9]
    _, states, _ = _drive(probs)
    assert states[3].below_since_utc is not None
    assert states[4].below_since_utc is None
    assert states[4].armed is False


def test_over_threshold_at_the_mark_rearms_and_fires_at_persistence_one() -> None:
    # The arm is settled before the probability is looked at: at +70 the
    # dry spell that started at +10 is exactly 60 minutes old, so the
    # subscription re-arms and this same observation — over threshold,
    # persistence 1 — fires.
    probs = [0.9] + [0.0] * 6 + [0.9]
    actions, states, obs = _drive(probs, rules=Rules(persistence_obs=1, allclear_enabled=False))
    assert actions == ["notify"] + ["none"] * 6 + ["notify"]
    assert states[1].below_since_utc == obs[1].radar_ts_utc
    assert obs[7].radar_ts_utc - obs[1].radar_ts_utc == timedelta(minutes=60)
    assert states[7].streak == 1
    assert states[7].armed is False  # consumed by the second push
    assert states[7].below_since_utc is None


def test_over_threshold_before_the_mark_stays_disarmed() -> None:
    # Ten minutes short of the mark nothing changes: the observation at
    # +60 finds a 50-minute spell, so it only clears the dry clock — and
    # with the clock cleared, +70 has nothing to re-arm on either.
    probs = [0.9] + [0.0] * 5 + [0.9, 0.9]
    actions, states, obs = _drive(probs, rules=Rules(persistence_obs=1, allclear_enabled=False))
    assert actions == ["notify"] + ["none"] * 7
    assert obs[6].radar_ts_utc - obs[1].radar_ts_utc == timedelta(minutes=50)
    assert states[6].armed is False
    assert states[6].below_since_utc is None
    assert states[7].armed is False


def test_over_threshold_at_the_mark_starts_the_streak_at_persistence_two() -> None:
    # Same re-arm, but persistence 2: the observation at the mark re-arms
    # from a clean slate and becomes streak 1, and the next wet one fires.
    probs = [0.9, 0.9] + [0.0] * 6 + [0.9, 0.9]
    actions, states, obs = _drive(probs)
    assert actions == ["none", "notify"] + ["none"] * 7 + ["notify"]
    assert states[2].below_since_utc == obs[2].radar_ts_utc
    assert obs[8].radar_ts_utc - obs[2].radar_ts_utc == timedelta(minutes=60)
    assert states[8].armed is True
    assert states[8].streak == 1
    assert states[8].below_since_utc is None


def test_a_dry_observation_at_the_mark_still_rearms_silently() -> None:
    # The dry path through the re-arm check is unchanged, persistence 1
    # included: the observation that finds the spell 60 minutes old
    # re-arms, and being dry it fires nothing.
    probs = [0.9] + [0.0] * 7
    actions, states, obs = _drive(probs, rules=Rules(persistence_obs=1, allclear_enabled=False))
    assert actions == ["notify"] + ["none"] * 7
    assert states[1].below_since_utc == obs[1].radar_ts_utc
    assert states[6].armed is False  # +60: a 50-minute spell
    assert states[7].armed is True  # +70: the full hour
    assert states[7].streak == 0
    assert states[7].below_since_utc is None


def test_regression_the_shower_that_arrived_with_no_push() -> None:
    # Seen live at the user's point: disarmed at 05:40; dry observations
    # from 06:00 on, so the re-arm clock started at 06:00; at 07:00 the
    # calibrated probability crossed the 40 % threshold with the spell
    # exactly 60 minutes old. The machine used to clear the clock and
    # stay disarmed, so 07:00, 07:10 and 07:20 could not fire and the
    # shower reached the point at 07:30 unannounced.
    rules = Rules(persistence_obs=1)
    state = SubState(
        armed=False,
        streak=1,
        below_since_utc=None,
        last_eval_radar_ts=datetime(2026, 8, 31, 5, 40, tzinfo=UTC),
    )
    sequence = [
        (datetime(2026, 8, 31, 6, 0, tzinfo=UTC), 0.05),
        (datetime(2026, 8, 31, 6, 10, tzinfo=UTC), 0.07),
        (datetime(2026, 8, 31, 6, 20, tzinfo=UTC), 0.04),
        (datetime(2026, 8, 31, 6, 30, tzinfo=UTC), 0.11),
        (datetime(2026, 8, 31, 6, 40, tzinfo=UTC), 0.16),
        (datetime(2026, 8, 31, 6, 50, tzinfo=UTC), 0.29),
        (datetime(2026, 8, 31, 7, 0, tzinfo=UTC), 0.62),
    ]
    actions: list[str] = []
    states: list[SubState] = []
    for radar_ts, p in sequence:
        decision = evaluate(
            state,
            Observation(
                radar_ts_utc=radar_ts,
                p_rain=p,
                eta_min=33.0,
                intensity_mm_h=0.8,
            ),
            threshold_pct=40,
            quiet=None,
            tz=CPH,
            now_utc=radar_ts + timedelta(minutes=2),
            rules=rules,
        )
        state = decision.state
        actions.append(decision.action)
        states.append(state)

    assert states[0].below_since_utc == datetime(2026, 8, 31, 6, 0, tzinfo=UTC)
    assert all(s.armed is False for s in states[:6])
    assert actions == ["none"] * 6 + ["notify"]


# --------------------------------------------------------------------------
# "Already raining" consumes the arm silently
# --------------------------------------------------------------------------


@pytest.mark.parametrize("eta", [0.0, 1.0, 1.5])
def test_already_raining_when_eta_at_or_below_the_limit(eta: float) -> None:
    actions, states, _ = _drive([0.9, 0.9], eta=eta)
    assert actions == ["none", "already_raining"]
    assert states[-1].armed is False
    assert states[-1].below_since_utc is None


def test_eta_just_above_the_limit_still_notifies() -> None:
    actions, _, _ = _drive([0.9, 0.9], eta=1.6)
    assert actions == ["none", "notify"]


def test_eta_none_still_notifies() -> None:
    # No ETA within the horizon is the "window wording" case downstream,
    # not a reason to stay silent.
    actions, _, _ = _drive([0.9, 0.9], eta=None)
    assert actions == ["none", "notify"]


def test_already_raining_disarms_for_the_full_hour_too() -> None:
    probs = [0.9, 0.9] + [0.0] * 5
    actions, states, _ = _drive(probs, eta=0.5)
    assert actions[1] == "already_raining"
    assert all(s.armed is False for s in states[1:])


# --------------------------------------------------------------------------
# "Already raining" also means: the radar says it is raining HERE, NOW
# --------------------------------------------------------------------------


@pytest.mark.parametrize("observed", [0.5, 0.8, 1.49, 12.0])
def test_observed_rain_at_the_point_is_already_raining(observed: float) -> None:
    """The ETA is comfortably far out — 16 min, well past the 1.5 min
    limit — but the radar measures rain falling at the point right now.
    That is the case the ETA product cannot see: its first ensemble
    timestep is already ~10 min ahead of the image."""
    actions, states, _ = _drive([0.9, 0.9], eta=16.0, observed=observed)
    assert actions == ["none", "already_raining"]
    assert states[-1].armed is False
    assert states[-1].below_since_utc is None


def test_observed_below_the_threshold_still_notifies() -> None:
    """0.3 mm/h is under the pipeline's 0.5 detection threshold — drizzle
    or virga aloft, not the shower the alert is about."""
    actions, _, _ = _drive([0.9, 0.9], eta=16.0, observed=0.3)
    assert actions == ["none", "notify"]


def test_observed_none_leaves_the_old_behaviour_exactly() -> None:
    """No observed grid (an older cycle, a failed reduction, a nodata
    pixel) must decide on the ETA alone, as it always did — an unknown
    observation is never a wet one, and never a dry one either."""
    assert _drive([0.9, 0.9], eta=16.0, observed=None)[0] == ["none", "notify"]
    assert _drive([0.9, 0.9], eta=0.5, observed=None)[0] == ["none", "already_raining"]


def test_observed_threshold_is_configurable() -> None:
    # persistence 2 like ``_drive``'s default, so the assertion below is
    # about the observed threshold and not about which step fires.
    rules = Rules(raining_now_mm_h=2.0, persistence_obs=2)
    assert _drive([0.9, 0.9], eta=16.0, observed=1.5, rules=rules)[0][-1] == "notify"
    assert _drive([0.9, 0.9], eta=16.0, observed=2.0, rules=rules)[0][-1] == "already_raining"


def test_live_20260904_0620z_case_does_not_push_into_falling_rain() -> None:
    """Regression on a real push the user received.

    2026-09-04 06:20Z, Odense: p = 0.47 against a 40 % threshold (over),
    ETA 15.6 min — because the shower overhead was clearing and the NEXT
    cell was ~30 min out — while the radar measured 1.49 mm/h p90 in the
    1 km disc at the point. The notification said "rain incoming" into
    rain that was falling on the user. Two of the first four live pushes
    were this exact shape.
    """
    live = Rules(raining_now_mm_h=0.5)
    state = SubState(
        armed=True, streak=1, below_since_utc=None,
        last_eval_radar_ts=T0 - CADENCE,
    )
    obs = Observation(
        radar_ts_utc=T0,
        p_rain=0.47,
        eta_min=15.6,
        intensity_mm_h=0.9,
        observed_mm_h=1.49,
    )
    decision = evaluate(
        state, obs, threshold_pct=40, quiet=None, tz=CPH,
        now_utc=T0 + timedelta(minutes=2), rules=live,
    )
    assert decision.action == "already_raining"
    assert decision.state.armed is False

    # Same frame with the observation absent is the bug as shipped —
    # pinned so the regression can't be "fixed" by dropping the field.
    without = evaluate(
        state,
        Observation(
            radar_ts_utc=T0, p_rain=0.47, eta_min=15.6,
            intensity_mm_h=0.9, observed_mm_h=None,
        ),
        threshold_pct=40, quiet=None, tz=CPH,
        now_utc=T0 + timedelta(minutes=2), rules=live,
    )
    assert without.action == "notify"


def test_forecast_now_mm_h_carries_but_never_decides() -> None:
    """The deterministic "raining now" field rides on the observation for
    logging; it must NOT silence a notification.

    The panel reads its headline from the advected field because the radar
    frame is 14-24 min old. A push is a different bargain: silencing one on
    an extrapolation means the user hears nothing when the extrapolation is
    wrong. So a wet ``forecast_now_mm_h`` over a dry measurement and an ETA
    20 min out still notifies — the rules are exactly what they were.
    """
    live = Rules(raining_now_mm_h=0.5)
    state = SubState(
        armed=True, streak=1, below_since_utc=None,
        last_eval_radar_ts=T0 - CADENCE,
    )
    wet_forecast = Observation(
        radar_ts_utc=T0,
        p_rain=0.9,
        eta_min=20.0,
        intensity_mm_h=1.2,
        observed_mm_h=0.0,        # the radar frame says dry at the point
        forecast_now_mm_h=4.0,    # the advected field says wet, right now
    )
    decision = evaluate(
        state, wet_forecast, threshold_pct=40, quiet=None, tz=CPH,
        now_utc=T0 + timedelta(minutes=2), rules=live,
    )
    assert decision.action == "notify"

    # Byte-for-byte the same verdict as the observation without the field:
    # nothing downstream of it moved.
    without = evaluate(
        state,
        Observation(
            radar_ts_utc=T0, p_rain=0.9, eta_min=20.0,
            intensity_mm_h=1.2, observed_mm_h=0.0,
        ),
        threshold_pct=40, quiet=None, tz=CPH,
        now_utc=T0 + timedelta(minutes=2), rules=live,
    )
    assert without == decision

    # And it cannot rescue one either: a dry forecast over a wet
    # measurement is still "already raining".
    raining = evaluate(
        state,
        Observation(
            radar_ts_utc=T0, p_rain=0.9, eta_min=20.0, intensity_mm_h=1.2,
            observed_mm_h=2.0, forecast_now_mm_h=0.0,
        ),
        threshold_pct=40, quiet=None, tz=CPH,
        now_utc=T0 + timedelta(minutes=2), rules=live,
    )
    assert raining.action == "already_raining"


def test_forecast_now_mm_h_defaults_to_none() -> None:
    """Additive: every existing construction site keeps working."""
    obs = Observation(radar_ts_utc=T0, p_rain=0.5, eta_min=None,
                      intensity_mm_h=None)
    assert obs.forecast_now_mm_h is None


# --------------------------------------------------------------------------
# Quiet hours defer, they do not disarm
# --------------------------------------------------------------------------"""

QUIET = QuietHours(start="22:00", end="07:00")
#: 2026-06-01 23:00Z is 2026-06-02 01:00 in Copenhagen — inside the window.
T_QUIET = datetime(2026, 6, 1, 23, 0, tzinfo=UTC)


def test_deferred_keeps_it_armed_and_the_streak_grows() -> None:
    actions, states, _ = _drive(
        [0.9] * 4, quiet=QUIET, base=T_QUIET, now_at_radar=True
    )
    assert actions == ["none", "deferred_quiet", "deferred_quiet", "deferred_quiet"]
    assert all(s.armed for s in states)
    assert [s.streak for s in states] == [1, 2, 3, 4]


def test_first_observation_after_the_window_fires() -> None:
    # Local 06:20 .. 07:00 on a CEST day: 04:20Z .. 05:00Z. The window
    # ends at local 07:00, so the 05:00Z observation is the first one
    # allowed to deliver.
    base = datetime(2026, 6, 2, 4, 20, tzinfo=UTC)
    actions, states, obs = _drive(
        [0.9] * 5, quiet=QUIET, base=base, now_at_radar=True
    )
    assert obs[4].radar_ts_utc.astimezone(ZoneInfo(CPH)).hour == 7
    assert actions == [
        "none",
        "deferred_quiet",
        "deferred_quiet",
        "deferred_quiet",
        "notify",
    ]
    assert states[-1].armed is False


def test_event_that_ends_inside_the_window_fires_nothing() -> None:
    actions, states, _ = _drive(
        [0.9, 0.9, 0.9, 0.0, 0.0], quiet=QUIET, base=T_QUIET, now_at_radar=True
    )
    assert "notify" not in actions
    assert actions == [
        "none",
        "deferred_quiet",
        "deferred_quiet",
        "none",
        "none",
    ]
    assert states[-1].armed is True
    assert states[-1].streak == 0


def test_quiet_hours_take_precedence_over_already_raining() -> None:
    actions, states, _ = _drive(
        [0.9, 0.9], quiet=QUIET, base=T_QUIET, now_at_radar=True, eta=0.2
    )
    assert actions == ["none", "deferred_quiet"]
    assert states[-1].armed is True


def test_quiet_hours_take_precedence_over_observed_rain_too() -> None:
    actions, states, _ = _drive(
        [0.9, 0.9], quiet=QUIET, base=T_QUIET, now_at_radar=True,
        eta=16.0, observed=3.0,
    )
    assert actions == ["none", "deferred_quiet"]
    assert states[-1].armed is True


def test_no_quiet_window_never_defers() -> None:
    actions, _, _ = _drive([0.9, 0.9], quiet=None, base=T_QUIET, now_at_radar=True)
    assert actions == ["none", "notify"]


# --------------------------------------------------------------------------
# The observation clock is monotonic
# --------------------------------------------------------------------------


def test_replayed_observation_leaves_the_state_untouched() -> None:
    state = SubState(
        armed=True,
        streak=1,
        below_since_utc=None,
        last_eval_radar_ts=T0 + 5 * CADENCE,
    )
    for step in (5, 4, 0):
        decision = evaluate(
            state,
            _obs(step, 0.99),
            threshold_pct=60,
            quiet=None,
            tz=CPH,
            now_utc=T0 + 6 * CADENCE,
        )
        assert decision == Decision(state, "none")
        assert decision.state is state


def test_a_repeated_observation_cannot_complete_a_streak() -> None:
    # The no-new-frame fast path, replayed: the same wet frame twice must
    # not look like two consecutive observations. Persistence 2 so there is
    # a streak to complete at all.
    state = INITIAL_STATE
    for _ in range(5):
        state = evaluate(
            state,
            _obs(0, 0.99),
            threshold_pct=60,
            quiet=None,
            tz=CPH,
            now_utc=T0,
            rules=Rules(persistence_obs=2),
        ).state
    assert state.streak == 1
    assert state.armed is True


def test_every_evaluated_observation_advances_last_eval_radar_ts() -> None:
    _, states, obs = _drive([0.9, 0.1, None, 0.9, 0.9, 0.0])
    assert [s.last_eval_radar_ts for s in states] == [
        o.radar_ts_utc for o in obs
    ]


# --------------------------------------------------------------------------
# Property: two pushes require a full dry hour between them
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_notify_never_repeats_without_a_dry_hour(seed: int) -> None:
    rng = random.Random(seed)
    probs = [
        None if rng.random() < 0.05 else round(rng.random(), 3)
        for _ in range(240)
    ]
    etas = [None if rng.random() < 0.5 else rng.uniform(0, 40) for _ in probs]

    state = INITIAL_STATE
    fired: list[int] = []
    observations: list[Observation] = []
    for i, (p, eta) in enumerate(zip(probs, etas)):
        obs = _obs(i, p, eta=eta)
        observations.append(obs)
        decision = evaluate(
            state,
            obs,
            threshold_pct=60,
            quiet=None,
            tz=CPH,
            now_utc=obs.radar_ts_utc,
        )
        state = decision.state
        if decision.action == "notify":
            fired.append(i)

    def dry(i: int) -> bool:
        p = probs[i]
        return p is None or p < 0.6

    for previous, current in zip(fired, fired[1:]):
        # Between two pushes there must be a dry spell that reached the
        # full re-arm hour, measured the way the machine measures it:
        # from the first dry observation to the observation that finds
        # the spell 60 minutes old. That observation is the one that
        # re-arms, and it counts whether it is itself dry or wet — a wet
        # one re-arms and is then evaluated normally, so it can be
        # `current` itself. Hence the range runs to `current` inclusive
        # and the span is taken before the run is broken.
        longest = timedelta(0)
        run_start: int | None = None
        for i in range(previous + 1, current + 1):
            if run_start is not None:
                span = (
                    observations[i].radar_ts_utc
                    - observations[run_start].radar_ts_utc
                )
                longest = max(longest, span)
            if dry(i):
                if run_start is None:
                    run_start = i
            else:
                run_start = None
        assert longest >= timedelta(minutes=60), (
            f"seed {seed}: pushes at {previous} and {current} "
            f"with only {longest} of consecutive dry between them"
        )


# --------------------------------------------------------------------------
# in_quiet_hours
# --------------------------------------------------------------------------


def _at(local: datetime, tz: str = CPH) -> datetime:
    """A local wall-clock time as the UTC instant it corresponds to."""
    return local.replace(tzinfo=ZoneInfo(tz)).astimezone(UTC)


def test_no_window_is_never_quiet() -> None:
    assert in_quiet_hours(T0, CPH, None) is False


@pytest.mark.parametrize(
    ("hour", "minute", "expected"),
    [(7, 59, False), (8, 0, True), (8, 59, True), (9, 0, False)],
)
def test_normal_window(hour: int, minute: int, expected: bool) -> None:
    quiet = QuietHours(start="08:00", end="09:00")
    moment = _at(datetime(2026, 6, 1, hour, minute))
    assert in_quiet_hours(moment, CPH, quiet) is expected


@pytest.mark.parametrize(
    ("hour", "minute", "expected"),
    [
        (21, 59, False),
        (22, 0, True),
        (3, 0, True),
        (6, 59, True),
        (7, 0, False),
    ],
)
def test_wrapped_window(hour: int, minute: int, expected: bool) -> None:
    moment = _at(datetime(2026, 6, 1, hour, minute))
    assert in_quiet_hours(moment, CPH, QUIET) is expected


@pytest.mark.parametrize("hour", [0, 7, 8, 12, 23])
def test_equal_start_and_end_is_an_empty_window(hour: int) -> None:
    quiet = QuietHours(start="08:00", end="08:00")
    assert in_quiet_hours(_at(datetime(2026, 6, 1, hour, 0)), CPH, quiet) is False


def test_spring_forward_skipped_hour() -> None:
    # 2026-03-29: 02:00 CET -> 03:00 CEST at 01:00Z. Local 02:30 never
    # happens; a 02:30-03:30 window still catches local 03:00.
    quiet = QuietHours(start="02:30", end="03:30")
    before = datetime(2026, 3, 29, 0, 30, tzinfo=UTC)  # local 01:30 CET
    after = datetime(2026, 3, 29, 1, 0, tzinfo=UTC)  # local 03:00 CEST
    past = datetime(2026, 3, 29, 1, 30, tzinfo=UTC)  # local 03:30 CEST
    assert before.astimezone(ZoneInfo(CPH)).strftime("%H:%M") == "01:30"
    assert after.astimezone(ZoneInfo(CPH)).strftime("%H:%M") == "03:00"
    assert in_quiet_hours(before, CPH, quiet) is False
    assert in_quiet_hours(after, CPH, quiet) is True
    assert in_quiet_hours(past, CPH, quiet) is False


def test_spring_forward_window_end_is_local_seven() -> None:
    # On 2026-03-29 Copenhagen is CEST after the change: local 07:00 = 05:00Z.
    assert in_quiet_hours(datetime(2026, 3, 29, 4, 59, tzinfo=UTC), CPH, QUIET) is True
    assert in_quiet_hours(datetime(2026, 3, 29, 5, 0, tzinfo=UTC), CPH, QUIET) is False


def test_fall_back_repeated_hour_both_passes() -> None:
    # 2026-10-25: 03:00 CEST -> 02:00 CET at 01:00Z, so local 02:30
    # happens twice. A 02:00-03:00 window covers both passes.
    quiet = QuietHours(start="02:00", end="03:00")
    first = datetime(2026, 10, 25, 0, 30, tzinfo=UTC)  # 02:30 CEST
    second = datetime(2026, 10, 25, 1, 30, tzinfo=UTC)  # 02:30 CET
    assert first.astimezone(ZoneInfo(CPH)).strftime("%H:%M") == "02:30"
    assert second.astimezone(ZoneInfo(CPH)).strftime("%H:%M") == "02:30"
    assert in_quiet_hours(first, CPH, quiet) is True
    assert in_quiet_hours(second, CPH, quiet) is True


def test_fall_back_window_end_is_local_seven() -> None:
    # Back on CET: local 07:00 = 06:00Z.
    assert in_quiet_hours(datetime(2026, 10, 25, 5, 59, tzinfo=UTC), CPH, QUIET) is True
    assert in_quiet_hours(datetime(2026, 10, 25, 6, 0, tzinfo=UTC), CPH, QUIET) is False


def test_non_hour_offset_timezone() -> None:
    # Asia/Kolkata is UTC+05:30 — the half-hour offset must not be lost.
    tz = "Asia/Kolkata"
    quiet_moment = datetime(2026, 6, 1, 20, 0, tzinfo=UTC)  # local 01:30
    awake_moment = datetime(2026, 6, 1, 1, 35, tzinfo=UTC)  # local 07:05
    edge_moment = datetime(2026, 6, 1, 1, 25, tzinfo=UTC)  # local 06:55
    assert quiet_moment.astimezone(ZoneInfo(tz)).strftime("%H:%M") == "01:30"
    assert in_quiet_hours(quiet_moment, tz, QUIET) is True
    assert in_quiet_hours(awake_moment, tz, QUIET) is False
    assert in_quiet_hours(edge_moment, tz, QUIET) is True


@pytest.mark.parametrize("tz", ["Mars/Olympus_Mons", "", "Europe/Kopenhagen"])
def test_unknown_timezone_is_not_quiet_and_does_not_raise(tz: str) -> None:
    assert in_quiet_hours(T0, tz, QUIET) is False


def test_malformed_window_is_not_quiet() -> None:
    assert in_quiet_hours(T0, CPH, QuietHours(start="bogus", end="07:00")) is False


def test_naive_now_is_a_programming_error() -> None:
    naive = datetime(2026, 6, 1, 23, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        in_quiet_hours(naive, CPH, QUIET)
    with pytest.raises(ValueError, match="timezone-aware"):
        in_quiet_hours(naive, CPH, None)


def test_evaluate_propagates_the_naive_now_error() -> None:
    # Only reachable on the branch that consults the window, but it must
    # not be swallowed into a silent "not quiet".
    state = SubState(
        armed=True, streak=1, below_since_utc=None, last_eval_radar_ts=None
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        evaluate(
            state,
            _obs(1, 0.99),
            threshold_pct=60,
            quiet=QUIET,
            tz=CPH,
            now_utc=datetime(2026, 6, 1, 23, 0),
        )


# --------------------------------------------------------------------------
# The all-clear: one silent retraction of a pushed warning
# --------------------------------------------------------------------------

#: The shipped all-clear on the persistence the rest of this file drives.
ALLCLEAR = Rules(persistence_obs=2)


def test_all_clear_defaults_come_from_push_rules() -> None:
    from dmi_nowcast_core.push_rules import (
        DEFAULT_ALLCLEAR_ENABLED,
        DEFAULT_ALLCLEAR_READINGS,
    )

    assert Rules().allclear_enabled is DEFAULT_ALLCLEAR_ENABLED is True
    assert Rules().allclear_readings == DEFAULT_ALLCLEAR_READINGS == 2


def test_two_readings_below_after_a_push_give_one_all_clear() -> None:
    actions, states, _ = _drive([0.9, 0.9, 0.1, 0.1], rules=ALLCLEAR)
    assert actions == ["none", "notify", "none", "all_clear"]
    assert states[1].notified is True and states[1].below_streak == 0
    assert states[2].below_streak == 1 and states[2].all_clear_sent is False
    assert states[3].below_streak == 2 and states[3].all_clear_sent is True
    # The all-clear changes no arming: still disarmed, dry clock running.
    assert states[3].armed is False
    assert states[3].below_since_utc == states[2].below_since_utc


def test_an_over_threshold_reading_resets_the_count() -> None:
    actions, states, _ = _drive(
        [0.9, 0.9, 0.1, 0.9, 0.1, 0.1], rules=ALLCLEAR,
    )
    assert actions == ["none", "notify", "none", "none", "none", "all_clear"]
    assert states[3].below_streak == 0


def test_all_clear_is_sent_once_until_the_rearm() -> None:
    # Push, all-clear, then dry for the rest of the hour, a wet frame and
    # more dry: nothing else is ever retracted before the re-arm.
    probs = [0.9, 0.9, 0.1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1]
    actions, _, _ = _drive(probs, rules=ALLCLEAR)
    assert actions.count("all_clear") == 1
    assert actions.index("all_clear") == 3


def test_all_clear_rearm_and_next_push_are_unchanged() -> None:
    """The arming sequence is identical with the all-clear on and off."""
    rng = random.Random(7)
    probs = [rng.choice([0.0, 0.3, 0.7, 0.9, None]) for _ in range(300)]
    on, s_on, _ = _drive(probs, rules=ALLCLEAR)
    off, s_off, _ = _drive(probs, rules=Rules(persistence_obs=2, allclear_enabled=False))
    assert "all_clear" in on
    assert [a if a != "all_clear" else "none" for a in on] == off
    assert [(s.armed, s.streak, s.below_since_utc) for s in s_on] == [
        (s.armed, s.streak, s.below_since_utc) for s in s_off
    ]
    # Every all-clear follows a notify with no re-arm between.
    last = None
    for action in on:
        if action == "notify":
            last = "notify"
        elif action == "all_clear":
            assert last == "notify"
            last = "all_clear"


def test_after_the_rearm_a_new_push_can_be_retracted_again() -> None:
    probs = [0.9, 0.9, 0.1, 0.1] + [0.1] * 5 + [0.9, 0.9, 0.1, 0.1]
    actions, states, _ = _drive(probs, rules=ALLCLEAR)
    assert actions.count("notify") == 2
    assert actions.count("all_clear") == 2
    assert actions[-1] == "all_clear"


def test_the_rearm_observation_is_not_an_all_clear() -> None:
    # Readings = 20 with a 60-min re-arm: the dry spell re-arms first, and
    # the re-arm clears the memory, so the all-clear never comes.
    rules = Rules(persistence_obs=2, allclear_readings=20)
    actions, states, _ = _drive([0.9, 0.9] + [0.1] * 25, rules=rules)
    assert "all_clear" not in actions
    assert states[-1].armed is True and states[-1].notified is False


def test_none_probability_neither_counts_nor_resets() -> None:
    actions, states, _ = _drive([0.9, 0.9, 0.1, None, 0.1], rules=ALLCLEAR)
    assert actions == ["none", "notify", "none", "none", "all_clear"]
    assert states[3].below_streak == 1


def test_disabled_flag_never_retracts() -> None:
    rules = Rules(persistence_obs=2, allclear_enabled=False)
    actions, states, _ = _drive([0.9, 0.9, 0.1, 0.1, 0.1], rules=rules)
    assert "all_clear" not in actions
    assert states[-1].all_clear_sent is False


def test_readings_one_retracts_on_the_first_below() -> None:
    rules = Rules(persistence_obs=2, allclear_readings=1)
    actions, _, _ = _drive([0.9, 0.9, 0.1], rules=rules)
    assert actions == ["none", "notify", "all_clear"]


def test_no_all_clear_after_already_raining() -> None:
    """Nothing was sent, so there is nothing to retract."""
    actions, states, _ = _drive(
        [0.9, 0.9], rules=ALLCLEAR, observed=2.0,
    )
    assert actions == ["none", "already_raining"]
    assert states[-1].notified is False
    state = states[-1]
    later, _, _ = _drive(
        [None, 0.1, 0.1, 0.1], rules=ALLCLEAR, state=state,
        base=T0 + 2 * CADENCE,
    )
    assert "all_clear" not in later


def test_no_all_clear_once_the_rain_has_arrived() -> None:
    """Single-threshold rule: the shower came and went, nothing to retract."""
    _, states, _ = _drive([0.9, 0.9], rules=ALLCLEAR)
    actions, wet, _ = _drive(
        [0.9], rules=ALLCLEAR, state=states[-1], observed=2.0,
        base=T0 + 2 * CADENCE,
    )
    assert actions == ["none"]
    assert wet[-1].notified is False and wet[-1].armed is False
    later, _, _ = _drive(
        [0.1, 0.1, 0.1], rules=ALLCLEAR, state=wet[-1], base=T0 + 3 * CADENCE,
    )
    assert "all_clear" not in later


def test_quiet_hours_do_not_defer_an_all_clear() -> None:
    # Pushed before the window, then the window covers the dry frames.
    _, states, _ = _drive([0.9, 0.9], rules=ALLCLEAR)
    assert states[-1].notified is True
    always_quiet = QuietHours(start="00:00", end="23:59")
    actions, after, _ = _drive(
        [0.1, 0.1], rules=ALLCLEAR, state=states[-1],
        quiet=always_quiet, base=T0 + 2 * CADENCE,
    )
    assert actions == ["none", "all_clear"]
    assert after[-1].all_clear_sent is True


def test_quiet_deferred_warning_has_nothing_to_retract() -> None:
    """A warning quiet hours held back was never sent: still armed."""
    always_quiet = QuietHours(start="00:00", end="23:59")
    actions, states, _ = _drive(
        [0.9, 0.9, 0.1, 0.1, 0.1], rules=ALLCLEAR, quiet=always_quiet,
    )
    assert "notify" not in actions and "all_clear" not in actions
    assert states[-1].notified is False


def test_a_state_stored_before_the_all_clear_loads_and_never_retracts() -> None:
    """Old positional construction still works and defaults are inert."""
    old = SubState(
        armed=False, streak=1, below_since_utc=None,
        last_eval_radar_ts=T0 + CADENCE,
    )
    assert (old.notified, old.below_streak, old.all_clear_sent) == (False, 0, False)
    actions, _, _ = _drive(
        [0.1, 0.1, 0.1], rules=ALLCLEAR, state=old, base=T0 + 2 * CADENCE,
    )
    assert "all_clear" not in actions


def test_replayed_observation_cannot_complete_an_all_clear() -> None:
    _, states, observations = _drive([0.9, 0.9, 0.1], rules=ALLCLEAR)
    again = evaluate(
        states[-1], observations[-1], threshold_pct=60, quiet=None, tz=CPH,
        now_utc=observations[-1].radar_ts_utc, rules=ALLCLEAR,
    )
    assert again.action == "none" and again.state == states[-1]
