"""Deterministic T0 clock checks for E10; no model or external time service used."""
import json
from datetime import date, datetime, timezone
from pathlib import Path

from braincore.temporal import (
    AmbiguousLocalTime, ClockSnapshot, NonexistentLocalTime, TimeWindow,
    all_day_window, local_day_window, resolve_local, utc_iso,
)


def evaluate():
    checks = []

    def check(name, fn):
        fn()
        checks.append({'case': name, 'status': 'passed'})

    check('Belem date differs from UTC date', lambda: _equal(
        ClockSnapshot.capture('2026-12-15T00:30:00Z', 'America/Belem', 'fixture').local_date,
        '2026-12-14'))
    check('Belem day interval begins at UTC-3 local midnight', lambda: _equal(
        ClockSnapshot.capture('2026-12-15T12:00:00Z', 'America/Belem', 'fixture').day_start_utc,
        '2026-12-15T03:00:00.000000Z'))
    check('spring DST civil day is 23 hours', lambda: _equal(
        _duration_hours(local_day_window(date(2026, 3, 8), 'America/New_York')), 23))
    check('fall DST civil day is 25 hours', lambda: _equal(
        _duration_hours(local_day_window(date(2026, 11, 1), 'America/New_York')), 25))
    check('ambiguous wall time requires explicit fold', lambda: _raises(
        AmbiguousLocalTime, lambda: resolve_local(datetime(2026, 11, 1, 1, 30), 'America/New_York')))
    check('fold values produce distinct instants', lambda: _assert(
        utc_iso(resolve_local(datetime(2026, 11, 1, 1, 30), 'America/New_York', 0)) !=
        utc_iso(resolve_local(datetime(2026, 11, 1, 1, 30), 'America/New_York', 1))))
    check('nonexistent wall time is rejected', lambda: _raises(
        NonexistentLocalTime, lambda: resolve_local(datetime(2026, 3, 8, 2, 30), 'America/New_York')))
    check('one-day all-day interval has exclusive end', lambda: _equal(
        _duration_hours(all_day_window(date(2026, 3, 8), date(2026, 3, 9), 'America/New_York')), 23))
    check('interval bounds are half-open', lambda: _assert(
        _overlaps(TimeWindow('2026-12-15T00:00:00Z', '2026-12-16T00:00:00Z'),
                  '2026-12-14T23:00:00Z', '2026-12-15T00:00:00Z') is False and
        _overlaps(TimeWindow('2026-12-15T00:00:00Z', '2026-12-16T00:00:00Z'),
                  '2026-12-15T23:00:00Z', '2026-12-16T01:00:00Z') is True))
    check('event crossing midnight intersects both civil days', lambda: _assert(
        _overlaps(local_day_window(date(2026, 12, 14), 'America/Belem'),
                  '2026-12-15T02:30:00Z', '2026-12-15T03:30:00Z') and
        _overlaps(local_day_window(date(2026, 12, 15), 'America/Belem'),
                  '2026-12-15T02:30:00Z', '2026-12-15T03:30:00Z')))

    return {
        'experiment': 'E10-clock-conformance',
        'status': 'deterministic implementation checks; not a model comparison',
        'cases': len(checks), 'passed': len(checks), 'failed': 0,
        'clock_source': 'fixed synthetic instants',
        'checks': checks,
    }


def _equal(actual, expected):
    if actual != expected:
        raise AssertionError(f'{actual!r} != {expected!r}')


def _assert(value):
    if not value:
        raise AssertionError('condition failed')


def _raises(exception, fn):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f'{exception.__name__} was not raised')


def _duration_hours(window):
    start = datetime.fromisoformat(window.start_utc.replace('Z', '+00:00'))
    end = datetime.fromisoformat(window.end_utc.replace('Z', '+00:00'))
    return (end - start).total_seconds() / 3600


def _overlaps(window, start, end):
    return utc_iso(start) < window.end_utc and utc_iso(end) > window.start_utc


if __name__ == '__main__':
    result = evaluate()
    Path('experiments/e10_temporal.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(result['experiment'], result['passed'], '/', result['cases'], 'passed')
