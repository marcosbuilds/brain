"""Deterministic clock and typed temporal records for the Brain runtime."""
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
import sqlite3
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


UTC = timezone.utc


class AmbiguousLocalTime(ValueError):
    pass


class NonexistentLocalTime(ValueError):
    pass


def _parse_datetime(value):
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    else:
        raise TypeError('expected an aware datetime or ISO-8601 string')
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError('timezone required')
    return dt


def utc_iso(value):
    dt = _parse_datetime(value).astimezone(UTC)
    return dt.isoformat(timespec='microseconds').replace('+00:00', 'Z')


def _zone(zone_name):
    if not isinstance(zone_name, str) or not zone_name:
        raise ValueError('IANA time zone is required')
    try:
        return ZoneInfo(zone_name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError('unknown IANA time zone') from exc


def resolve_local(local: datetime, zone_name: str, fold: int | None = None) -> datetime:
    """Resolve a wall time without silently choosing an offset or shifting a gap."""
    if local.tzinfo is not None:
        raise ValueError('local wall time must be naive')
    if fold not in (None, 0, 1):
        raise ValueError('fold must be 0, 1, or omitted')
    zone = _zone(zone_name)
    candidates = {}
    for candidate_fold in (0, 1):
        candidate = local.replace(tzinfo=zone, fold=candidate_fold)
        round_trip = candidate.astimezone(UTC).astimezone(zone)
        if round_trip.replace(tzinfo=None) == local:
            candidates[utc_iso(candidate)] = candidate
    if not candidates:
        raise NonexistentLocalTime(f'{local.isoformat()} does not exist in {zone_name}')
    if len(candidates) > 1:
        if fold is None:
            raise AmbiguousLocalTime(f'{local.isoformat()} is ambiguous in {zone_name}; specify fold')
        for candidate in candidates.values():
            if candidate.fold == fold:
                return candidate
        raise AmbiguousLocalTime(f'fold {fold} is unavailable for {local.isoformat()} in {zone_name}')
    return next(iter(candidates.values()))


def local_day_window(day: date, zone_name: str) -> 'TimeWindow':
    """Return [local midnight, next local midnight), converted to UTC."""
    if not isinstance(day, date) or isinstance(day, datetime):
        raise TypeError('day must be a date')
    start = resolve_local(datetime.combine(day, time.min), zone_name, fold=0)
    end = resolve_local(datetime.combine(day + timedelta(days=1), time.min), zone_name, fold=0)
    return TimeWindow(utc_iso(start), utc_iso(end))


@dataclass(frozen=True)
class TimeWindow:
    start_utc: str
    end_utc: str

    def __post_init__(self):
        start, end = utc_iso(self.start_utc), utc_iso(self.end_utc)
        if end <= start:
            raise ValueError('time window must have positive duration')
        object.__setattr__(self, 'start_utc', start)
        object.__setattr__(self, 'end_utc', end)


@dataclass(frozen=True)
class ClockSnapshot:
    request_at_utc: str
    zone: str
    zone_origin: str
    local_date: str
    day_start_utc: str
    day_end_utc: str
    clock_status: str = 'trusted'

    @classmethod
    def capture(cls, request_at, zone: str, zone_origin: str, clock_status='trusted'):
        instant = utc_iso(request_at)
        tz = _zone(zone)
        if not isinstance(zone_origin, str) or not zone_origin:
            raise ValueError('zone_origin is required')
        if clock_status not in {'trusted', 'injected', 'fallback_utc', 'unavailable'}:
            raise ValueError('invalid clock status')
        local_date = datetime.fromisoformat(instant.replace('Z', '+00:00')).astimezone(tz).date()
        window = local_day_window(local_date, zone)
        return cls(instant, zone, zone_origin, local_date.isoformat(),
                   window.start_utc, window.end_utc, clock_status)

    @property
    def day_window(self):
        return TimeWindow(self.day_start_utc, self.day_end_utc)


def all_day_window(start_date: date, end_date_exclusive: date, zone: str) -> TimeWindow:
    """Build a civil-date interval with an exclusive end date."""
    if end_date_exclusive <= start_date:
        raise ValueError('all-day end date must be after start date')
    start = local_day_window(start_date, zone)
    end = local_day_window(end_date_exclusive, zone)
    return TimeWindow(start.start_utc, end.start_utc)


@dataclass(frozen=True)
class TemporalAccess:
    owner: str
    compartments: frozenset[str]
    purpose: str

    def __post_init__(self):
        if not self.owner or not self.purpose:
            raise ValueError('owner and purpose are required')
        if type(self.compartments) is not frozenset or any(not isinstance(c, str) or not c for c in self.compartments):
            raise ValueError('compartments must be a frozen set of non-empty names')


@dataclass(frozen=True)
class CalendarEventRevision:
    owner: str
    event_id: str
    revision: int
    compartment: str
    purpose: str
    start_utc: str
    end_utc: str
    original_zone: str
    all_day: bool
    status: str
    observed_at: str
    source: str
    source_version: str
    title: str

    def __post_init__(self):
        for name in ('owner', 'event_id', 'compartment', 'purpose', 'source', 'source_version'):
            if not getattr(self, name):
                raise ValueError(f'{name} is required')
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError('revision must be a positive integer')
        start, end = utc_iso(self.start_utc), utc_iso(self.end_utc)
        if end <= start:
            raise ValueError('event must have positive duration')
        object.__setattr__(self, 'start_utc', start)
        object.__setattr__(self, 'end_utc', end)
        object.__setattr__(self, 'observed_at', utc_iso(self.observed_at))
        _zone(self.original_zone)
        if type(self.all_day) is not bool or self.status not in {'tentative', 'confirmed', 'cancelled'}:
            raise ValueError('invalid event state')
        if not isinstance(self.title, str) or len(self.title) > 2048:
            raise ValueError('invalid event title')


@dataclass(frozen=True)
class DiaryEntry:
    owner: str
    entry_id: str
    compartment: str
    purpose: str
    occurred_start_utc: str
    occurred_end_utc: str
    observed_at: str
    kind: str
    evidence_refs: tuple[str, ...]
    confirmation: str
    source: str
    source_version: str
    text: str
    confirmation_at: str | None = None

    def __post_init__(self):
        for name in ('owner', 'entry_id', 'compartment', 'purpose', 'kind', 'source', 'source_version'):
            if not getattr(self, name):
                raise ValueError(f'{name} is required')
        start, end, observed = map(utc_iso, (self.occurred_start_utc, self.occurred_end_utc, self.observed_at))
        if end <= start or end > observed:
            raise ValueError('diary occurrence must be completed before observation')
        object.__setattr__(self, 'occurred_start_utc', start)
        object.__setattr__(self, 'occurred_end_utc', end)
        object.__setattr__(self, 'observed_at', observed)
        if not self.evidence_refs or any(not isinstance(ref, str) or not ref for ref in self.evidence_refs):
            raise ValueError('diary entries require evidence references')
        if self.confirmation not in {'pending', 'confirmed', 'rejected'}:
            raise ValueError('invalid diary confirmation state')
        if self.confirmation == 'confirmed' and self.confirmation_at is None:
            raise ValueError('confirmed diary entries require confirmation_at')
        if self.confirmation_at is not None:
            object.__setattr__(self, 'confirmation_at', utc_iso(self.confirmation_at))
            if self.confirmation != 'confirmed':
                raise ValueError('only confirmed entries may have confirmation_at')
        if not isinstance(self.text, str) or len(self.text) > 4096:
            raise ValueError('invalid diary text')


class TemporalRepository:
    """SQLite T1 store for synthetic calendar revisions and explicit diary records."""
    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS calendar_event_revisions(
          owner TEXT NOT NULL, event_id TEXT NOT NULL, revision INTEGER NOT NULL,
          compartment TEXT NOT NULL, purpose TEXT NOT NULL,
          start_utc TEXT NOT NULL, end_utc TEXT NOT NULL, original_zone TEXT NOT NULL,
          all_day INTEGER NOT NULL, status TEXT NOT NULL, observed_at TEXT NOT NULL,
          source TEXT NOT NULL, source_version TEXT NOT NULL, title TEXT NOT NULL,
          PRIMARY KEY(owner,event_id,revision),
          FOREIGN KEY(owner,source) REFERENCES sources(owner,id));
        CREATE INDEX IF NOT EXISTS calendar_event_window
          ON calendar_event_revisions(owner,observed_at,start_utc,end_utc);
        CREATE TABLE IF NOT EXISTS diary_entries(
          owner TEXT NOT NULL, entry_id TEXT NOT NULL, compartment TEXT NOT NULL,
          purpose TEXT NOT NULL, occurred_start_utc TEXT NOT NULL, occurred_end_utc TEXT NOT NULL,
          observed_at TEXT NOT NULL, kind TEXT NOT NULL, evidence_refs TEXT NOT NULL,
          confirmation TEXT NOT NULL, confirmation_at TEXT, source TEXT NOT NULL,
          source_version TEXT NOT NULL, text TEXT NOT NULL,
          PRIMARY KEY(owner,entry_id),
          FOREIGN KEY(owner,source) REFERENCES sources(owner,id));
        CREATE INDEX IF NOT EXISTS diary_entry_window
          ON diary_entries(owner,occurred_start_utc,occurred_end_utc);
        CREATE TABLE IF NOT EXISTS temporal_source_epoch(
          owner TEXT NOT NULL, source TEXT NOT NULL, epoch INTEGER NOT NULL DEFAULT 0,
          PRIMARY KEY(owner,source));
        CREATE TRIGGER IF NOT EXISTS temporal_epoch_event_insert
          AFTER INSERT ON calendar_event_revisions BEGIN
          INSERT INTO temporal_source_epoch(owner,source,epoch) VALUES(NEW.owner,NEW.source,1)
          ON CONFLICT(owner,source) DO UPDATE SET epoch=epoch+1; END;
        CREATE TRIGGER IF NOT EXISTS temporal_epoch_event_update
          AFTER UPDATE ON calendar_event_revisions BEGIN
          INSERT INTO temporal_source_epoch(owner,source,epoch) VALUES(NEW.owner,NEW.source,1)
          ON CONFLICT(owner,source) DO UPDATE SET epoch=epoch+1; END;
        CREATE TRIGGER IF NOT EXISTS temporal_epoch_event_delete
          AFTER DELETE ON calendar_event_revisions BEGIN
          INSERT INTO temporal_source_epoch(owner,source,epoch) VALUES(OLD.owner,OLD.source,1)
          ON CONFLICT(owner,source) DO UPDATE SET epoch=epoch+1; END;
        CREATE TRIGGER IF NOT EXISTS temporal_epoch_diary_insert
          AFTER INSERT ON diary_entries BEGIN
          INSERT INTO temporal_source_epoch(owner,source,epoch) VALUES(NEW.owner,NEW.source,1)
          ON CONFLICT(owner,source) DO UPDATE SET epoch=epoch+1; END;
        CREATE TRIGGER IF NOT EXISTS temporal_epoch_diary_update
          AFTER UPDATE ON diary_entries BEGIN
          INSERT INTO temporal_source_epoch(owner,source,epoch) VALUES(NEW.owner,NEW.source,1)
          ON CONFLICT(owner,source) DO UPDATE SET epoch=epoch+1; END;
        CREATE TRIGGER IF NOT EXISTS temporal_epoch_diary_delete
          AFTER DELETE ON diary_entries BEGIN
          INSERT INTO temporal_source_epoch(owner,source,epoch) VALUES(OLD.owner,OLD.source,1)
          ON CONFLICT(owner,source) DO UPDATE SET epoch=epoch+1; END;
        CREATE TRIGGER IF NOT EXISTS temporal_epoch_source_update
          AFTER UPDATE OF enabled ON sources BEGIN
          INSERT INTO temporal_source_epoch(owner,source,epoch) VALUES(NEW.owner,NEW.id,1)
          ON CONFLICT(owner,source) DO UPDATE SET epoch=epoch+1; END;
        ''')

    def source_epoch_signature(self, owner, source_ids):
        values = []
        for source_id in sorted(set(source_ids)):
            row = self.db.execute('''SELECT s.enabled,COALESCE(e.epoch,0) FROM sources s
              LEFT JOIN temporal_source_epoch e ON e.owner=s.owner AND e.source=s.id
              WHERE s.owner=? AND s.id=?''', (owner, source_id)).fetchone()
            values.append((source_id, None, 0) if row is None else
                          (source_id, int(row[0]), int(row[1])))
        encoded = json.dumps(values, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
        return hashlib.sha256(encoded).hexdigest()

    def _active_source(self, owner, source):
        row = self.db.execute('SELECT enabled FROM sources WHERE owner=? AND id=?', (owner, source)).fetchone()
        if not row or not row[0]:
            raise PermissionError('temporal source unavailable')

    def put_event_revision(self, event: CalendarEventRevision):
        self._active_source(event.owner, event.source)
        current = self.db.execute(
            'SELECT MAX(revision) FROM calendar_event_revisions WHERE owner=? AND event_id=?',
            (event.owner, event.event_id),
        ).fetchone()[0]
        if current is not None and event.revision <= current:
            raise ValueError('event revisions must increase monotonically')
        with self.db:
            self.db.execute('INSERT INTO calendar_event_revisions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (
                event.owner, event.event_id, event.revision, event.compartment, event.purpose,
                event.start_utc, event.end_utc, event.original_zone, int(event.all_day), event.status,
                event.observed_at, event.source, event.source_version, event.title,
            ))

    def events_in_window(self, access: TemporalAccess, window: TimeWindow, asof):
        if not access.compartments:
            return []
        asof = utc_iso(asof)
        marks = ','.join('?' for _ in access.compartments)
        # Pick the latest revision first, then apply its current scope and source policy.
        # This prevents a revoked or moved revision from revealing an older one.
        query = f'''WITH ranked AS (
          SELECT e.*, ROW_NUMBER() OVER(PARTITION BY e.owner,e.event_id ORDER BY e.revision DESC) AS rn
          FROM calendar_event_revisions e WHERE e.owner=? AND e.observed_at<=?)
          SELECT r.* FROM ranked r JOIN sources s ON r.owner=s.owner AND r.source=s.id
          WHERE r.rn=1 AND r.compartment IN ({marks}) AND r.purpose=? AND s.enabled=1
            AND r.start_utc<? AND r.end_utc>? ORDER BY r.start_utc,r.event_id'''
        params = (access.owner, asof, *sorted(access.compartments), access.purpose,
                  window.end_utc, window.start_utc)
        return [dict(row) for row in self.db.execute(query, params)]

    def put_diary_entry(self, entry: DiaryEntry):
        if entry.confirmation != 'pending':
            raise PermissionError('new diary entries must remain pending until explicit confirmation')
        self._active_source(entry.owner, entry.source)
        with self.db:
            self.db.execute('INSERT INTO diary_entries VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (
                entry.owner, entry.entry_id, entry.compartment, entry.purpose,
                entry.occurred_start_utc, entry.occurred_end_utc, entry.observed_at,
                entry.kind, json.dumps(entry.evidence_refs, ensure_ascii=False), entry.confirmation,
                entry.confirmation_at, entry.source, entry.source_version, entry.text,
            ))

    def confirm_diary_entry(self, owner: str, entry_id: str, confirmed_at):
        """Trusted local simulation of one explicit user confirmation."""
        with self.db:
            changed = self.db.execute("""UPDATE diary_entries SET confirmation='confirmed', confirmation_at=?
              WHERE owner=? AND entry_id=? AND confirmation='pending'
              AND source IN (SELECT id FROM sources WHERE owner=? AND enabled=1)""",
              (utc_iso(confirmed_at), owner, entry_id, owner)).rowcount
        return changed == 1

    def diary_in_window(self, access: TemporalAccess, window: TimeWindow, asof):
        if not access.compartments:
            return []
        marks = ','.join('?' for _ in access.compartments)
        query = f'''SELECT d.* FROM diary_entries d JOIN sources s ON d.owner=s.owner AND d.source=s.id
          WHERE d.owner=? AND d.compartment IN ({marks}) AND d.purpose=? AND d.confirmation='confirmed'
            AND s.enabled=1 AND d.observed_at<=? AND d.confirmation_at<=?
            AND d.occurred_start_utc<? AND d.occurred_end_utc>?
          ORDER BY d.occurred_start_utc,d.entry_id'''
        params = (access.owner, *sorted(access.compartments), access.purpose,
                  utc_iso(asof), utc_iso(asof), window.end_utc, window.start_utc)
        results = []
        for row in self.db.execute(query, params):
            item = dict(row)
            item['evidence_refs'] = json.loads(item['evidence_refs'])
            results.append(item)
        return results


_COVERAGE_STATES = {'complete', 'partial', 'stale', 'unavailable', 'not_authorized'}


@dataclass(frozen=True)
class TemporalCoverage:
    """Coverage attested by the trusted source adapter; never inferred from zero rows."""
    state: str
    source_versions: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if self.state not in _COVERAGE_STATES:
            raise ValueError('invalid temporal coverage state')
        if type(self.source_versions) is not tuple:
            raise ValueError('source_versions must be a tuple')
        if any(type(item) is not tuple or len(item) != 2 or
               any(not isinstance(part, str) or not part for part in item)
               for item in self.source_versions):
            raise ValueError('source versions must be (source_id, version) pairs')
        if len({item[0] for item in self.source_versions}) != len(self.source_versions):
            raise ValueError('source IDs must be unique in coverage')
        object.__setattr__(self, 'source_versions', tuple(sorted(self.source_versions)))
        if self.state == 'not_authorized' and self.source_versions:
            raise ValueError('not_authorized coverage cannot name or fingerprint sources')

    @property
    def source_ids(self):
        return tuple(sorted(source for source, _ in self.source_versions))


@dataclass(frozen=True)
class TemporalReference:
    """Small daily index entry; full title/text is materialized only on demand."""
    kind: str
    item_id: str
    revision: int | None
    start_utc: str
    end_utc: str
    status: str
    source: str
    source_version: str

    def __post_init__(self):
        if self.kind not in {'calendar_event', 'diary_entry'} or not self.item_id or not self.source or not self.source_version:
            raise ValueError('invalid temporal reference')
        start, end = utc_iso(self.start_utc), utc_iso(self.end_utc)
        if end <= start:
            raise ValueError('reference interval must have positive duration')
        object.__setattr__(self, 'start_utc', start)
        object.__setattr__(self, 'end_utc', end)
        if self.revision is not None and (type(self.revision) is not int or self.revision < 1):
            raise ValueError('revision must be positive when present')


@dataclass(frozen=True)
class TemporalSnapshot:
    owner: str
    purpose: str
    compartments: tuple[str, ...]
    scope_fingerprint: str
    zone: str
    local_date: str
    policy_version: str
    coverage: TemporalCoverage
    built_at: str
    valid_until: str
    source_epoch: str
    references: tuple[TemporalReference, ...]
    source_ids: tuple[str, ...]

    def __post_init__(self):
        if not self.owner or not self.purpose or not self.policy_version:
            raise ValueError('snapshot key fields are required')
        object.__setattr__(self, 'built_at', utc_iso(self.built_at))
        object.__setattr__(self, 'valid_until', utc_iso(self.valid_until))
        if self.valid_until <= self.built_at:
            raise ValueError('snapshot validity must be positive')
        if type(self.references) is not tuple or type(self.source_ids) is not tuple:
            raise ValueError('snapshot references and source IDs must be tuples')

    def key(self):
        return (self.owner, self.purpose, self.compartments, self.scope_fingerprint,
                self.zone, self.local_date, self.policy_version,
                self.coverage.state, self.coverage.source_versions)


class TemporalSnapshotCache:
    """Bounded in-process cache. It is never an authorization source."""
    def __init__(self, max_entries=256):
        if type(max_entries) is not int or not 1 <= max_entries <= 10000:
            raise ValueError('max_entries must be from 1 to 10000')
        self.max_entries = max_entries
        self._items = {}

    def put(self, snapshot: TemporalSnapshot):
        key = snapshot.key()
        if key not in self._items and len(self._items) >= self.max_entries:
            oldest_key = min(self._items, key=lambda k: self._items[k].built_at)
            del self._items[oldest_key]
        self._items[key] = snapshot

    def get(self, *, access: TemporalAccess, clock: ClockSnapshot,
            coverage: TemporalCoverage, policy_version: str, now):
        scope_raw = json.dumps([access.owner, access.purpose, sorted(access.compartments)],
                               separators=(',', ':')).encode('utf-8')
        scope_fingerprint = hashlib.sha256(scope_raw).hexdigest()
        key = (access.owner, access.purpose, tuple(sorted(access.compartments)),
               scope_fingerprint, clock.zone, clock.local_date, policy_version,
               coverage.state, coverage.source_versions)
        snapshot = self._items.get(key)
        if snapshot is None:
            return None
        instant = utc_iso(now)
        if instant < snapshot.built_at or instant >= snapshot.valid_until:
            del self._items[key]
            return None
        return snapshot

    def invalidate_owner(self, owner):
        for key in [key for key in self._items if key[0] == owner]:
            del self._items[key]

    def invalidate_source(self, owner, source_id):
        for key, snapshot in list(self._items.items()):
            if snapshot.owner == owner and source_id in snapshot.source_ids:
                del self._items[key]

    def invalidate_policy(self, policy_version):
        for key in [key for key in self._items if key[6] == policy_version]:
            del self._items[key]

    def __len__(self):
        return len(self._items)


class TemporalContextPreparer:
    """Build a small, versioned daily reference index with explicit coverage."""
    def __init__(self, repository: TemporalRepository, cache: TemporalSnapshotCache | None = None):
        self.repository = repository
        self.cache = cache or TemporalSnapshotCache()

    @staticmethod
    def _scope_fingerprint(access):
        raw = json.dumps([access.owner, access.purpose, sorted(access.compartments)],
                         ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        return hashlib.sha256(raw).hexdigest()

    def prepare_day(self, access: TemporalAccess, clock: ClockSnapshot,
                    coverage: TemporalCoverage, policy_version: str,
                    built_at, valid_until, max_references=256):
        if self.repository.db.in_transaction:
            raise RuntimeError('snapshot preparation requires a transaction boundary')
        self.repository.db.execute('BEGIN')
        try:
            snapshot = self._prepare_day_snapshot(access, clock, coverage, policy_version,
                                                  built_at, valid_until, max_references)
            self.repository.db.commit()
        except Exception:
            self.repository.db.rollback()
            raise
        self.cache.put(snapshot)
        return snapshot

    def _prepare_day_snapshot(self, access, clock, coverage, policy_version,
                              built_at, valid_until, max_references):
        if not isinstance(coverage, TemporalCoverage):
            raise TypeError('trusted TemporalCoverage is required')
        if not policy_version or not isinstance(policy_version, str):
            raise ValueError('policy_version is required')
        if type(max_references) is not int or not 1 <= max_references <= 10000:
            raise ValueError('max_references must be from 1 to 10000')
        built_at = utc_iso(built_at)
        requested_until = min(utc_iso(valid_until), clock.day_end_utc)
        if requested_until <= built_at:
            raise ValueError('snapshot expires before or at build time')
        window = clock.day_window
        source_ids = coverage.source_ids
        epoch_before = self.repository.source_epoch_signature(access.owner, source_ids)
        references = []
        if coverage.state != 'not_authorized' and access.compartments:
            for event in self.repository.events_in_window(access, window, built_at):
                references.append(TemporalReference(
                    'calendar_event', event['event_id'], event['revision'],
                    event['start_utc'], event['end_utc'], event['status'],
                    event['source'], event['source_version']))
            for entry in self.repository.diary_in_window(access, window, built_at):
                references.append(TemporalReference(
                    'diary_entry', entry['entry_id'], None,
                    entry['occurred_start_utc'], entry['occurred_end_utc'],
                    'confirmed', entry['source'], entry['source_version']))
        references.sort(key=lambda ref: (ref.start_utc, ref.kind, ref.item_id, ref.revision or 0))
        effective_coverage = coverage.state
        observed_source_ids = {reference.source for reference in references}
        if not observed_source_ids <= set(source_ids):
            # A complete report must enumerate every source it covers. Keep
            # known references but downgrade the claim and fingerprint them.
            effective_coverage = 'partial'
            source_ids = tuple(sorted(set(source_ids) | observed_source_ids))
        if len(references) > max_references:
            references = references[:max_references]
            if effective_coverage == 'complete':
                effective_coverage = 'partial'
        future_boundaries = [boundary for reference in references
                             for boundary in (reference.start_utc, reference.end_utc)
                             if boundary > built_at]
        bounded_until = min([requested_until, *future_boundaries]) if future_boundaries else requested_until
        if bounded_until <= built_at:
            raise RuntimeError('snapshot has no positive validity interval')
        epoch_after = self.repository.source_epoch_signature(access.owner, source_ids)
        epoch_after_listed = self.repository.source_epoch_signature(access.owner, coverage.source_ids)
        if epoch_before != epoch_after_listed:
            raise RuntimeError('temporal sources changed while the snapshot was being built')
        if coverage.state == 'not_authorized' and references:
            raise PermissionError('unauthorized temporal context cannot contain references')
        snapshot = TemporalSnapshot(
            owner=access.owner, purpose=access.purpose,
            compartments=tuple(sorted(access.compartments)),
            scope_fingerprint=self._scope_fingerprint(access), zone=clock.zone,
            local_date=clock.local_date, policy_version=policy_version,
            coverage=TemporalCoverage(effective_coverage, coverage.source_versions),
            built_at=built_at, valid_until=bounded_until, source_epoch=epoch_after,
            references=tuple(references), source_ids=source_ids,
        )
        return snapshot

    def cached_day(self, access: TemporalAccess, clock: ClockSnapshot,
                   coverage: TemporalCoverage, policy_version: str, now):
        snapshot = self.cache.get(access=access, clock=clock, coverage=coverage,
                                  policy_version=policy_version, now=now)
        if snapshot is None:
            return None
        current_epoch = self.repository.source_epoch_signature(access.owner, snapshot.source_ids)
        if current_epoch != snapshot.source_epoch:
            self.cache.invalidate_owner(access.owner)
            return None
        return snapshot
