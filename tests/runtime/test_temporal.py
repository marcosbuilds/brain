import unittest
import sqlite3
from datetime import date, datetime

from braincore.temporal import (
    AmbiguousLocalTime, CalendarEventRevision, ClockSnapshot, DiaryEntry,
    NonexistentLocalTime, TemporalAccess, TemporalRepository, TimeWindow,
    TemporalContextPreparer, TemporalCoverage, TemporalSnapshotCache,
    all_day_window, local_day_window, resolve_local, utc_iso,
)


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.db.row_factory = sqlite3.Row
        self.db.execute('CREATE TABLE sources(owner TEXT, id TEXT, enabled INTEGER NOT NULL, PRIMARY KEY(owner,id))')
        self.db.executemany('INSERT INTO sources VALUES(?,?,1)', [('alice','cal-a'),('alice','cal-b'),('alice','diary'),('bob','cal-a')])
        self.repo = TemporalRepository(self.db)
        self.access = TemporalAccess('alice', frozenset({'calendar'}), 'daily-summary')

    def tearDown(self):
        self.db.close()

    def event(self, *, owner='alice', event_id='meet', revision=1,
              compartment='calendar', purpose='daily-summary',
              start='2026-12-15T10:00:00Z', end='2026-12-15T11:00:00Z',
              observed='2026-12-15T08:00:00Z', source='cal-a', status='confirmed', title='Review'):
        return CalendarEventRevision(owner, event_id, revision, compartment, purpose,
            start, end, 'America/Belem', False, status, observed, source, f'v{revision}', title)

    def test_clock_uses_injected_instant_and_local_day(self):
        clock = ClockSnapshot.capture('2026-12-15T00:30:00Z', 'America/Belem', 'confirmed-setting', 'injected')
        self.assertEqual(clock.local_date, '2026-12-14')
        self.assertEqual(clock.day_start_utc, '2026-12-14T03:00:00.000000Z')
        self.assertEqual(clock.day_end_utc, '2026-12-15T03:00:00.000000Z')
        self.assertEqual(clock.clock_status, 'injected')

    def test_dst_civil_days_are_not_fixed_24_hours(self):
        spring = local_day_window(date(2026, 3, 8), 'America/New_York')
        fall = local_day_window(date(2026, 11, 1), 'America/New_York')
        self.assertEqual((datetime.fromisoformat(spring.end_utc.replace('Z', '+00:00')) -
                          datetime.fromisoformat(spring.start_utc.replace('Z', '+00:00'))).total_seconds(), 23*3600)
        self.assertEqual((datetime.fromisoformat(fall.end_utc.replace('Z', '+00:00')) -
                          datetime.fromisoformat(fall.start_utc.replace('Z', '+00:00'))).total_seconds(), 25*3600)

    def test_ambiguous_and_nonexistent_local_times_are_explicit(self):
        wall = datetime(2026, 11, 1, 1, 30)
        with self.assertRaises(AmbiguousLocalTime):
            resolve_local(wall, 'America/New_York')
        first = resolve_local(wall, 'America/New_York', fold=0)
        second = resolve_local(wall, 'America/New_York', fold=1)
        self.assertNotEqual(utc_iso(first), utc_iso(second))
        with self.assertRaises(NonexistentLocalTime):
            resolve_local(datetime(2026, 3, 8, 2, 30), 'America/New_York')

    def test_all_day_uses_local_date_and_exclusive_end(self):
        window = all_day_window(date(2026, 3, 8), date(2026, 3, 9), 'America/New_York')
        self.assertEqual(window.start_utc, '2026-03-08T05:00:00.000000Z')
        self.assertEqual(window.end_utc, '2026-03-09T04:00:00.000000Z')

    def test_event_is_retrieved_by_overlap_with_half_open_day(self):
        self.repo.put_event_revision(self.event(start='2026-12-15T02:30:00Z', end='2026-12-15T03:30:00Z'))
        dec14 = local_day_window(date(2026, 12, 14), 'America/Belem')
        dec15 = local_day_window(date(2026, 12, 15), 'America/Belem')
        self.assertEqual(len(self.repo.events_in_window(self.access, dec14, '2026-12-15T12:00:00Z')), 1)
        self.assertEqual(len(self.repo.events_in_window(self.access, dec15, '2026-12-15T12:00:00Z')), 1)
        at_end = TimeWindow('2026-12-15T11:00:00Z', '2026-12-15T12:00:00Z')
        self.assertEqual(self.repo.events_in_window(self.access, at_end, '2026-12-15T12:00:00Z'), [])

    def test_future_occurrence_observed_today_is_not_treated_as_future_observation(self):
        self.repo.put_event_revision(self.event(start='2026-12-20T10:00:00Z', end='2026-12-20T11:00:00Z'))
        window = TimeWindow('2026-12-20T00:00:00Z', '2026-12-21T00:00:00Z')
        self.assertEqual(len(self.repo.events_in_window(self.access, window, '2026-12-15T12:00:00Z')), 1)

    def test_latest_revision_and_cancellation_replace_old_state(self):
        self.repo.put_event_revision(self.event(revision=1))
        self.repo.put_event_revision(self.event(revision=2, status='cancelled', observed='2026-12-15T09:00:00Z'))
        window = TimeWindow('2026-12-15T09:00:00Z', '2026-12-15T12:00:00Z')
        current = self.repo.events_in_window(self.access, window, '2026-12-15T10:00:00Z')
        historical = self.repo.events_in_window(self.access, window, '2026-12-15T08:30:00Z')
        self.assertEqual([(e['revision'], e['status']) for e in current], [(2, 'cancelled')])
        self.assertEqual([(e['revision'], e['status']) for e in historical], [(1, 'confirmed')])

    def test_moved_revision_does_not_resurface_in_old_scope(self):
        self.repo.put_event_revision(self.event(revision=1, compartment='calendar'))
        self.repo.put_event_revision(self.event(revision=2, compartment='private', observed='2026-12-15T09:00:00Z'))
        window = TimeWindow('2026-12-15T09:00:00Z', '2026-12-15T12:00:00Z')
        self.assertEqual(self.repo.events_in_window(self.access, window, '2026-12-15T10:00:00Z'), [])

    def test_source_revocation_does_not_resurface_older_revision(self):
        self.repo.put_event_revision(self.event(revision=1, source='cal-a'))
        self.repo.put_event_revision(self.event(revision=2, source='cal-b', observed='2026-12-15T09:00:00Z'))
        self.db.execute("UPDATE sources SET enabled=0 WHERE owner='alice' AND id='cal-b'")
        window = TimeWindow('2026-12-15T09:00:00Z', '2026-12-15T12:00:00Z')
        self.assertEqual(self.repo.events_in_window(self.access, window, '2026-12-15T10:00:00Z'), [])

    def test_owner_purpose_and_scope_filter_before_output(self):
        self.repo.put_event_revision(self.event(owner='bob'))
        self.repo.put_event_revision(self.event(event_id='other-purpose', purpose='analytics'))
        window = TimeWindow('2026-12-15T09:00:00Z', '2026-12-15T12:00:00Z')
        self.assertEqual(self.repo.events_in_window(self.access, window, '2026-12-15T12:00:00Z'), [])
        wrong_purpose = TemporalAccess('alice', frozenset({'calendar'}), 'analytics')
        self.assertEqual(len(self.repo.events_in_window(wrong_purpose, window, '2026-12-15T12:00:00Z')), 1)

    def test_future_revision_is_hidden_until_observed(self):
        self.repo.put_event_revision(self.event(observed='2026-12-16T08:00:00Z'))
        window = TimeWindow('2026-12-15T09:00:00Z', '2026-12-15T12:00:00Z')
        self.assertEqual(self.repo.events_in_window(self.access, window, '2026-12-15T12:00:00Z'), [])

    def test_diary_requires_confirmation_and_evidence(self):
        entry = DiaryEntry('alice', 'episode-1', 'calendar', 'daily-summary',
            '2026-12-14T10:00:00Z', '2026-12-14T10:30:00Z', '2026-12-15T08:00:00Z',
            'study-session', ('source-fragment-1',), 'pending', 'diary', 'v1', 'Reviewed notes')
        self.repo.put_diary_entry(entry)
        window = TimeWindow('2026-12-14T00:00:00Z', '2026-12-15T00:00:00Z')
        self.assertEqual(self.repo.diary_in_window(self.access, window, '2026-12-15T08:10:00Z'), [])
        self.assertTrue(self.repo.confirm_diary_entry('alice', 'episode-1', '2026-12-15T08:15:00Z'))
        self.assertEqual(self.repo.diary_in_window(self.access, window, '2026-12-15T08:10:00Z'), [])
        found = self.repo.diary_in_window(self.access, window, '2026-12-15T08:30:00Z')
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]['evidence_refs'], ['source-fragment-1'])
        self.db.execute("UPDATE sources SET enabled=0 WHERE owner='alice' AND id='diary'")
        self.assertEqual(self.repo.diary_in_window(self.access, window, '2026-12-15T08:30:00Z'), [])
        self.assertFalse(self.repo.confirm_diary_entry('alice', 'episode-1', '2026-12-15T08:35:00Z'))

    def test_diary_cannot_be_inserted_as_already_confirmed(self):
        entry = DiaryEntry('alice', 'episode-direct', 'calendar', 'daily-summary',
            '2026-12-14T10:00:00Z', '2026-12-14T10:30:00Z', '2026-12-15T08:00:00Z',
            'study-session', ('source-fragment-1',), 'confirmed', 'diary', 'v1', 'Reviewed notes',
            '2026-12-15T08:01:00Z')
        with self.assertRaises(PermissionError):
            self.repo.put_diary_entry(entry)

    def test_diary_cannot_record_future_activity_or_unproven_entry(self):
        with self.assertRaises(ValueError):
            DiaryEntry('alice', 'future', 'calendar', 'daily-summary',
                '2026-12-16T10:00:00Z', '2026-12-16T10:30:00Z', '2026-12-15T08:00:00Z',
                'study-session', ('ref',), 'pending', 'diary', 'v1', 'Planned')
        with self.assertRaises(ValueError):
            DiaryEntry('alice', 'no-evidence', 'calendar', 'daily-summary',
                '2026-12-14T10:00:00Z', '2026-12-14T10:30:00Z', '2026-12-15T08:00:00Z',
                'study-session', (), 'pending', 'diary', 'v1', 'No source')

    def test_snapshot_is_reference_only_and_uses_explicit_coverage(self):
        self.repo.put_event_revision(self.event(title='Sensitive event title'))
        clock = ClockSnapshot.capture('2026-12-15T12:00:00Z', 'America/Belem', 'confirmed-setting')
        coverage = TemporalCoverage('complete', (('cal-a', 'sync-17'),))
        preparer = TemporalContextPreparer(self.repo)
        snapshot = preparer.prepare_day(
            self.access, clock, coverage, 'policy-1',
            '2026-12-15T12:00:00Z', '2026-12-16T02:00:00Z')
        self.assertEqual(snapshot.coverage.state, 'complete')
        self.assertEqual(len(snapshot.references), 1)
        self.assertEqual(snapshot.references[0].item_id, 'meet')
        self.assertNotIn('Sensitive event title', str(snapshot))
        self.assertEqual(snapshot.valid_until, '2026-12-16T02:00:00.000000Z')
        self.assertIsNotNone(preparer.cached_day(
            self.access, clock, coverage, 'policy-1', '2026-12-15T13:00:00Z'))

    def test_snapshot_expires_at_next_event_boundary(self):
        self.repo.put_event_revision(self.event(start='2026-12-15T15:00:00Z',
                                                end='2026-12-15T16:00:00Z'))
        clock = ClockSnapshot.capture('2026-12-15T12:00:00Z', 'America/Belem', 'confirmed-setting')
        coverage = TemporalCoverage('complete', (('cal-a', 'sync-17'),))
        snapshot = TemporalContextPreparer(self.repo).prepare_day(
            self.access, clock, coverage, 'policy-1',
            '2026-12-15T12:00:00Z', '2026-12-16T02:00:00Z')
        self.assertEqual(snapshot.valid_until, '2026-12-15T15:00:00.000000Z')

    def test_empty_partial_snapshot_never_implies_no_events(self):
        clock = ClockSnapshot.capture('2026-12-15T12:00:00Z', 'America/Belem', 'confirmed-setting')
        coverage = TemporalCoverage('partial', (('cal-a', 'sync-17'),))
        preparer = TemporalContextPreparer(self.repo)
        snapshot = preparer.prepare_day(self.access, clock, coverage, 'policy-1',
            '2026-12-15T12:00:00Z', '2026-12-16T02:00:00Z')
        self.assertEqual(snapshot.references, ())
        self.assertEqual(snapshot.coverage.state, 'partial')

    def test_unreported_event_source_downgrades_complete_coverage(self):
        self.repo.put_event_revision(self.event(source='cal-b'))
        clock = ClockSnapshot.capture('2026-12-15T12:00:00Z', 'America/Belem', 'confirmed-setting')
        coverage = TemporalCoverage('complete', (('cal-a', 'sync-17'),))
        snapshot = TemporalContextPreparer(self.repo).prepare_day(
            self.access, clock, coverage, 'policy-1',
            '2026-12-15T12:00:00Z', '2026-12-16T02:00:00Z')
        self.assertEqual(snapshot.coverage.state, 'partial')
        self.assertEqual(snapshot.source_ids, ('cal-a', 'cal-b'))
        self.assertEqual(snapshot.references[0].source, 'cal-b')

    def test_snapshot_cache_misses_after_source_revision_or_revocation(self):
        self.repo.put_event_revision(self.event())
        clock = ClockSnapshot.capture('2026-12-15T12:00:00Z', 'America/Belem', 'confirmed-setting')
        coverage = TemporalCoverage('complete', (('cal-a', 'sync-17'),))
        preparer = TemporalContextPreparer(self.repo, TemporalSnapshotCache())
        preparer.prepare_day(self.access, clock, coverage, 'policy-1',
            '2026-12-15T12:00:00Z', '2026-12-16T02:00:00Z')
        self.assertIsNotNone(preparer.cached_day(self.access, clock, coverage, 'policy-1',
                                                 '2026-12-15T13:00:00Z'))
        self.repo.put_event_revision(self.event(revision=2, title='Revised'))
        self.assertIsNone(preparer.cached_day(self.access, clock, coverage, 'policy-1',
                                              '2026-12-15T13:00:00Z'))
        preparer.prepare_day(self.access, clock, coverage, 'policy-1',
            '2026-12-15T13:00:00Z', '2026-12-16T02:00:00Z')
        self.db.execute("UPDATE sources SET enabled=0 WHERE owner='alice' AND id='cal-a'")
        self.assertIsNone(preparer.cached_day(self.access, clock, coverage, 'policy-1',
                                              '2026-12-15T13:30:00Z'))

    def test_diary_confirmation_changes_source_epoch_and_invalidates_snapshot(self):
        entry = DiaryEntry('alice', 'episode-cache', 'calendar', 'daily-summary',
            '2026-12-15T09:00:00Z', '2026-12-15T09:30:00Z', '2026-12-15T12:00:00Z',
            'study-session', ('evidence-ref',), 'pending', 'diary', 'v1', 'Private note')
        self.repo.put_diary_entry(entry)
        clock = ClockSnapshot.capture('2026-12-15T12:00:00Z', 'America/Belem', 'confirmed-setting')
        coverage = TemporalCoverage('complete', (('diary', 'sync-4'),))
        preparer = TemporalContextPreparer(self.repo)
        snapshot = preparer.prepare_day(self.access, clock, coverage, 'policy-1',
            '2026-12-15T12:00:00Z', '2026-12-16T02:00:00Z')
        self.assertEqual(snapshot.references, ())
        self.assertIsNotNone(preparer.cached_day(self.access, clock, coverage, 'policy-1',
                                                 '2026-12-15T12:05:00Z'))
        self.assertTrue(self.repo.confirm_diary_entry('alice', 'episode-cache', '2026-12-15T12:10:00Z'))
        self.assertIsNone(preparer.cached_day(self.access, clock, coverage, 'policy-1',
                                              '2026-12-15T12:15:00Z'))

    def test_snapshot_scope_policy_day_and_ttl_are_part_of_cache_key(self):
        clock = ClockSnapshot.capture('2026-12-15T12:00:00Z', 'America/Belem', 'confirmed-setting')
        coverage = TemporalCoverage('complete', (('cal-a', 'sync-17'),))
        preparer = TemporalContextPreparer(self.repo)
        snapshot = preparer.prepare_day(self.access, clock, coverage, 'policy-1',
            '2026-12-15T12:00:00Z', '2026-12-16T04:00:00Z')
        self.assertEqual(snapshot.valid_until, clock.day_end_utc)
        self.assertIsNone(preparer.cached_day(self.access, clock, coverage, 'policy-2',
                                              '2026-12-15T13:00:00Z'))
        self.assertIsNone(preparer.cached_day(self.access, clock, coverage, 'policy-1',
                                              clock.day_end_utc))

    def test_not_authorized_snapshot_contains_no_references_or_source_ids(self):
        clock = ClockSnapshot.capture('2026-12-15T12:00:00Z', 'America/Belem', 'confirmed-setting')
        no_access = TemporalAccess('alice', frozenset(), 'daily-summary')
        coverage = TemporalCoverage('not_authorized')
        snapshot = TemporalContextPreparer(self.repo).prepare_day(
            no_access, clock, coverage, 'policy-1',
            '2026-12-15T12:00:00Z', '2026-12-16T02:00:00Z')
        self.assertEqual(snapshot.references, ())
        self.assertEqual(snapshot.source_ids, ())


if __name__ == '__main__':
    unittest.main()
