use std::collections::HashMap;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use hnsw_rs::prelude::{DistCosine, Hnsw};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::config::ensure_parent;

const INDEX_NEIGHBORHOOD: usize = 32;
const INDEX_EXTRA_CAPACITY: usize = 128;
const RECENT_MEMORY_HALF_LIFE_DAYS: f64 = 30.0;

#[derive(Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "layer", rename_all = "snake_case")]
pub enum MemoryScope {
    General {
        environment_id: String,
    },
    Personal {
        environment_id: String,
        owner_id: String,
    },
}

impl MemoryScope {
    pub fn general(environment_id: impl Into<String>) -> Self {
        Self::General {
            environment_id: environment_id.into(),
        }
    }

    pub fn personal(environment_id: impl Into<String>, owner_id: impl Into<String>) -> Self {
        Self::Personal {
            environment_id: environment_id.into(),
            owner_id: owner_id.into(),
        }
    }

    fn parts(&self) -> (&str, &'static str, Option<&str>) {
        match self {
            Self::General { environment_id } => (environment_id, "general", None),
            Self::Personal {
                environment_id,
                owner_id,
            } => (environment_id, "personal", Some(owner_id)),
        }
    }

    fn validate(&self) -> Result<()> {
        let (environment_id, _, owner_id) = self.parts();
        validate_scope_id("environment_id", environment_id)?;
        if let Some(owner_id) = owner_id {
            validate_scope_id("owner_id", owner_id)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    Fact,
    Preference,
    Episode,
    Goal,
    Skill,
    Correction,
}

impl MemoryKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Fact => "fact",
            Self::Preference => "preference",
            Self::Episode => "episode",
            Self::Goal => "goal",
            Self::Skill => "skill",
            Self::Correction => "correction",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "fact" => Ok(Self::Fact),
            "preference" => Ok(Self::Preference),
            "episode" => Ok(Self::Episode),
            "goal" => Ok(Self::Goal),
            "skill" => Ok(Self::Skill),
            "correction" => Ok(Self::Correction),
            _ => bail!("unknown memory kind: {value}"),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPrivacy {
    LocalOnly,
    RemoteAllowed,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionState {
    Planned,
    Started,
    Succeeded,
    Failed,
    Denied,
    Unknown,
}

impl ExecutionState {
    fn as_str(self) -> &'static str {
        match self {
            Self::Planned => "planned",
            Self::Started => "started",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Denied => "denied",
            Self::Unknown => "unknown",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "planned" => Ok(Self::Planned),
            "started" => Ok(Self::Started),
            "succeeded" => Ok(Self::Succeeded),
            "failed" => Ok(Self::Failed),
            "denied" => Ok(Self::Denied),
            "unknown" => Ok(Self::Unknown),
            _ => bail!("unknown execution state: {value}"),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionSource {
    Loran,
    Host,
}

impl ExecutionSource {
    fn as_str(self) -> &'static str {
        match self {
            Self::Loran => "loran",
            Self::Host => "host",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "loran" => Ok(Self::Loran),
            "host" => Ok(Self::Host),
            _ => bail!("unknown execution source: {value}"),
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ExecutionEventInput {
    pub event_id: String,
    pub task_id: String,
    pub action_id: String,
    pub source_sequence: u64,
    pub state: ExecutionState,
    pub summary: String,
    pub evidence_ref: Option<String>,
    pub importance: f32,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ExecutionEventRecord {
    pub event_id: String,
    pub task_id: String,
    pub action_id: String,
    pub source: ExecutionSource,
    pub source_sequence: u64,
    pub state: ExecutionState,
    pub summary: String,
    pub evidence_ref: Option<String>,
    pub importance: f32,
    pub received_at_unix_ms: i64,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct TaskContextRecord {
    pub task_id: String,
    pub objective: String,
    pub latest_request: String,
    pub platform_id: Option<String>,
    pub platform_version: Option<String>,
}

impl MemoryPrivacy {
    fn as_str(self) -> &'static str {
        match self {
            Self::LocalOnly => "local_only",
            Self::RemoteAllowed => "remote_allowed",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "local_only" => Ok(Self::LocalOnly),
            "remote_allowed" => Ok(Self::RemoteAllowed),
            _ => bail!("unknown memory privacy: {value}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecallBoundary {
    Local,
    Remote,
}

#[derive(Clone, Debug)]
pub struct MemoryInput {
    pub kind: MemoryKind,
    pub content: String,
    pub source_ref: Option<String>,
    pub confidence: f32,
    pub importance: f32,
    pub privacy: MemoryPrivacy,
}

#[derive(Clone, Debug, Serialize)]
pub struct MemoryRecord {
    pub id: i64,
    pub scope: MemoryScope,
    pub kind: MemoryKind,
    pub content: String,
    pub source_ref: Option<String>,
    pub confidence: f32,
    pub importance: f32,
    pub privacy: MemoryPrivacy,
    pub created_at: i64,
    pub last_accessed_at: Option<i64>,
    pub access_count: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecallHit {
    pub memory: MemoryRecord,
    pub semantic_score: f32,
    pub activation_score: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct HybridRecallCandidateDiagnostic {
    pub memory_id: i64,
    pub source_ref: Option<String>,
    pub semantic_rank: Option<usize>,
    pub lexical_rank: Option<usize>,
    pub fused_rank: usize,
    pub fused_score: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct HybridRecallDiagnostics {
    pub semantic_candidate_count: usize,
    pub lexical_candidate_count: usize,
    pub candidate_count: usize,
    pub candidates: Vec<HybridRecallCandidateDiagnostic>,
}

#[derive(Clone, Copy)]
struct HybridRecallOptions {
    limit: usize,
    boundary: RecallBoundary,
    capture_diagnostics: bool,
}

struct MemoryIndex {
    hnsw: Hnsw<'static, f32, DistCosine>,
    indexed_count: usize,
    capacity: usize,
}

#[derive(Default)]
struct LexicalStats {
    document_count: usize,
    total_length: usize,
    document_frequency: HashMap<String, usize>,
}

impl LexicalStats {
    fn add(&mut self, terms: &HashMap<String, usize>) {
        self.document_count += 1;
        self.total_length += terms.values().sum::<usize>();
        for term in terms.keys() {
            *self.document_frequency.entry(term.clone()).or_default() += 1;
        }
    }

    fn merge(&mut self, other: &Self) {
        self.document_count += other.document_count;
        self.total_length += other.total_length;
        for (term, frequency) in &other.document_frequency {
            *self.document_frequency.entry(term.clone()).or_default() += frequency;
        }
    }
}

struct LexicalDocument {
    terms: HashMap<String, usize>,
    privacy: MemoryPrivacy,
}

#[derive(Default)]
struct LexicalIndex {
    documents: HashMap<i64, LexicalDocument>,
    all_stats: LexicalStats,
    remote_stats: LexicalStats,
}

impl LexicalIndex {
    fn insert(&mut self, id: i64, content: &str, privacy: MemoryPrivacy) {
        let terms = token_counts(content);
        self.all_stats.add(&terms);
        if privacy == MemoryPrivacy::RemoteAllowed {
            self.remote_stats.add(&terms);
        }
        self.documents
            .insert(id, LexicalDocument { terms, privacy });
    }
}

pub struct MemoryStore {
    connection: Connection,
    indexes: HashMap<MemoryScope, MemoryIndex>,
    lexical_indexes: HashMap<MemoryScope, LexicalIndex>,
    remote_recall_queries: u64,
    remote_exact_fallbacks: u64,
}

impl MemoryStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        ensure_parent(path)?;
        let connection = Connection::open(path)
            .with_context(|| format!("could not open memory database {}", path.display()))?;
        Self::from_connection(connection)
    }

    pub fn in_memory() -> Result<Self> {
        Self::from_connection(Connection::open_in_memory()?)
    }

    fn from_connection(connection: Connection) -> Result<Self> {
        connection.busy_timeout(std::time::Duration::from_secs(3))?;
        connection.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             CREATE TABLE IF NOT EXISTS memory_items (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 environment_id TEXT NOT NULL,
                 layer TEXT NOT NULL CHECK(layer IN ('general', 'personal')),
                 owner_id TEXT,
                 kind TEXT NOT NULL,
                 content TEXT NOT NULL,
                 source_ref TEXT,
                 confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
                 importance REAL NOT NULL CHECK(importance >= 0.0 AND importance <= 1.0),
                 privacy TEXT NOT NULL CHECK(privacy IN ('local_only', 'remote_allowed')),
                 created_at INTEGER NOT NULL,
                 last_accessed_at INTEGER,
                 access_count INTEGER NOT NULL DEFAULT 0,
                 embedding BLOB NOT NULL,
                 CHECK((layer = 'general' AND owner_id IS NULL) OR (layer = 'personal' AND owner_id IS NOT NULL))
             );
             CREATE INDEX IF NOT EXISTS memory_scope_recent
                 ON memory_items(environment_id, layer, owner_id, created_at DESC);
             CREATE INDEX IF NOT EXISTS memory_scope_kind
                 ON memory_items(environment_id, layer, owner_id, kind);
             CREATE TABLE IF NOT EXISTS execution_events (
                 environment_id TEXT NOT NULL,
                 owner_id TEXT NOT NULL,
                 event_id TEXT NOT NULL,
                 source TEXT NOT NULL CHECK(source IN ('loran', 'host')),
                 task_id TEXT NOT NULL,
                 action_id TEXT NOT NULL,
                 source_sequence INTEGER NOT NULL CHECK(source_sequence >= 0),
                 state TEXT NOT NULL CHECK(state IN ('planned', 'started', 'succeeded', 'failed', 'denied', 'unknown')),
                 summary TEXT NOT NULL,
                 evidence_ref TEXT,
                 importance REAL NOT NULL CHECK(importance >= 0.0 AND importance <= 1.0),
                 privacy TEXT NOT NULL CHECK(privacy IN ('local_only', 'remote_allowed')),
                 received_at_unix_ms INTEGER NOT NULL,
                 PRIMARY KEY(environment_id, owner_id, source, event_id),
                 UNIQUE(environment_id, owner_id, source, task_id, action_id, source_sequence)
             );
             CREATE INDEX IF NOT EXISTS execution_scope_recent
                 ON execution_events(environment_id, owner_id, task_id, received_at_unix_ms DESC);
             CREATE TABLE IF NOT EXISTS task_contexts (
                 environment_id TEXT NOT NULL,
                 owner_id TEXT NOT NULL,
                 task_id TEXT NOT NULL,
                 objective TEXT NOT NULL,
                 latest_request TEXT NOT NULL,
                 platform_id TEXT,
                 platform_version TEXT,
                 privacy TEXT NOT NULL CHECK(privacy IN ('local_only', 'remote_allowed')),
                 PRIMARY KEY(environment_id, owner_id, task_id)
             );",
        )?;
        Ok(Self {
            connection,
            indexes: HashMap::new(),
            lexical_indexes: HashMap::new(),
            remote_recall_queries: 0,
            remote_exact_fallbacks: 0,
        })
    }

    pub fn remember(
        &mut self,
        scope: MemoryScope,
        input: MemoryInput,
        embedding: &[f32],
    ) -> Result<i64> {
        scope.validate()?;
        validate_embedding(embedding)?;
        ensure!(
            !input.content.trim().is_empty(),
            "memory content cannot be empty"
        );
        ensure!(
            input.content.len() <= 64_000,
            "memory content exceeds 64 KB"
        );
        ensure!(
            input.confidence.is_finite() && (0.0..=1.0).contains(&input.confidence),
            "confidence must be between 0 and 1"
        );
        ensure!(
            input.importance.is_finite() && (0.0..=1.0).contains(&input.importance),
            "importance must be between 0 and 1"
        );
        if let Some(source_ref) = &input.source_ref {
            ensure!(source_ref.len() <= 512, "source_ref exceeds 512 bytes");
        }

        let (environment_id, layer, owner_id) = scope.parts();
        self.connection.execute(
            "INSERT INTO memory_items(environment_id, layer, owner_id, kind, content, source_ref,
                 confidence, importance, privacy, created_at, embedding)
             VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                environment_id,
                layer,
                owner_id,
                input.kind.as_str(),
                input.content.trim(),
                input.source_ref,
                input.confidence,
                input.importance,
                input.privacy.as_str(),
                unix_now(),
                encode_embedding(embedding),
            ],
        )?;
        let id = self.connection.last_insert_rowid();

        if let Some(index) = self.indexes.get_mut(&scope) {
            if index.indexed_count >= index.capacity {
                self.rebuild_index(&scope)?;
            } else {
                index.hnsw.insert((embedding, id as usize));
                index.indexed_count += 1;
            }
        }
        if let Some(index) = self.lexical_indexes.get_mut(&scope) {
            index.insert(id, input.content.trim(), input.privacy);
        }
        Ok(id)
    }

    pub fn record_execution_event(
        &mut self,
        environment_id: &str,
        owner_id: &str,
        source: ExecutionSource,
        input: &ExecutionEventInput,
        privacy: MemoryPrivacy,
    ) -> Result<bool> {
        validate_scope_id("environment_id", environment_id)?;
        validate_scope_id("owner_id", owner_id)?;
        validate_scope_id("event_id", &input.event_id)?;
        validate_scope_id("task_id", &input.task_id)?;
        validate_scope_id("action_id", &input.action_id)?;
        ensure!(
            (1..=i64::MAX as u64).contains(&input.source_sequence),
            "execution source_sequence must be greater than zero and within the supported range"
        );
        ensure!(
            input.summary.len() <= 16_000 && !input.summary.trim().is_empty(),
            "execution summary must be 1..16000 bytes"
        );
        ensure!(
            input.importance.is_finite() && (0.0..=1.0).contains(&input.importance),
            "execution importance must be between 0 and 1"
        );
        if let Some(evidence_ref) = &input.evidence_ref {
            ensure!(
                !evidence_ref.trim().is_empty()
                    && evidence_ref.len() <= 512
                    && !evidence_ref.chars().any(char::is_control),
                "execution evidence_ref must be 1..512 bytes without control characters"
            );
        }
        ensure!(
            source != ExecutionSource::Loran || input.state == ExecutionState::Planned,
            "Loran may only record planned execution events"
        );
        ensure!(
            source != ExecutionSource::Host || input.state != ExecutionState::Planned,
            "host execution events cannot claim Loran plan state"
        );
        ensure!(
            input.state != ExecutionState::Succeeded || input.evidence_ref.is_some(),
            "successful host execution requires an evidence_ref"
        );

        let inserted = self.connection.execute(
            "INSERT OR IGNORE INTO execution_events(
                environment_id, owner_id, event_id, source, task_id, action_id,
                source_sequence, state, summary, evidence_ref, importance, privacy, received_at_unix_ms
             ) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                environment_id,
                owner_id,
                input.event_id,
                source.as_str(),
                input.task_id,
                input.action_id,
                input.source_sequence as i64,
                input.state.as_str(),
                input.summary.trim(),
                input.evidence_ref,
                input.importance,
                privacy.as_str(),
                unix_now_ms(),
            ],
        )?;
        if inserted == 1 {
            return Ok(true);
        }

        let prior = self.connection.query_row(
            "SELECT task_id, action_id, source_sequence, state, summary, evidence_ref, importance
             FROM execution_events
             WHERE environment_id = ?1 AND owner_id = ?2 AND source = ?3 AND event_id = ?4",
            params![environment_id, owner_id, source.as_str(), input.event_id],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                    row.get::<_, Option<String>>(5)?,
                    row.get::<_, f32>(6)?,
                ))
            },
        ).optional()?;
        let Some((task_id, action_id, source_sequence, state, summary, evidence_ref, importance)) =
            prior
        else {
            bail!("execution source_sequence was reused with a different event_id")
        };
        ensure!(
            task_id == input.task_id
                && action_id == input.action_id
                && source_sequence == input.source_sequence as i64
                && state == input.state.as_str()
                && summary == input.summary.trim()
                && evidence_ref == input.evidence_ref
                && importance == input.importance,
            "execution event_id was replayed with a different payload"
        );
        Ok(false)
    }

    pub fn next_execution_sequence(
        &self,
        environment_id: &str,
        owner_id: &str,
        source: ExecutionSource,
        task_id: &str,
        action_id: &str,
    ) -> Result<u64> {
        validate_scope_id("environment_id", environment_id)?;
        validate_scope_id("owner_id", owner_id)?;
        validate_scope_id("task_id", task_id)?;
        validate_scope_id("action_id", action_id)?;
        let current: i64 = self.connection.query_row(
            "SELECT COALESCE(MAX(source_sequence), 0)
             FROM execution_events
             WHERE environment_id = ?1 AND owner_id = ?2 AND source = ?3
               AND task_id = ?4 AND action_id = ?5",
            params![
                environment_id,
                owner_id,
                source.as_str(),
                task_id,
                action_id
            ],
            |row| row.get(0),
        )?;
        ensure!(current < i64::MAX, "execution source_sequence is exhausted");
        Ok((current + 1) as u64)
    }

    pub fn recent_execution_events(
        &self,
        environment_id: &str,
        owner_id: &str,
        task_id: Option<&str>,
        boundary: RecallBoundary,
        limit: usize,
    ) -> Result<Vec<ExecutionEventRecord>> {
        validate_scope_id("environment_id", environment_id)?;
        validate_scope_id("owner_id", owner_id)?;
        if let Some(task_id) = task_id {
            validate_scope_id("task_id", task_id)?;
        }
        ensure!(
            limit > 0 && limit <= 32,
            "execution event limit must be 1..32"
        );
        let include_local = boundary == RecallBoundary::Local;
        let mut statement = self.connection.prepare(
            "WITH ranked AS (
                 SELECT event_id, source, task_id, action_id, state, summary, evidence_ref,
                        importance, received_at_unix_ms, privacy,
                        source_sequence, ROW_NUMBER() OVER (
                            PARTITION BY task_id, action_id
                            ORDER BY CASE source WHEN 'host' THEN 1 ELSE 0 END DESC,
                                     source_sequence DESC, received_at_unix_ms DESC, rowid DESC
                        ) AS position
                 FROM execution_events
                 WHERE environment_id = ?1 AND owner_id = ?2
                   AND (?3 IS NULL OR task_id = ?3)
             )
             SELECT event_id, source, task_id, action_id, state, summary, evidence_ref,
                    source_sequence, importance, received_at_unix_ms
             FROM ranked
             WHERE position = 1 AND (?4 OR privacy = 'remote_allowed')
             ORDER BY importance DESC, received_at_unix_ms DESC
             LIMIT ?5",
        )?;
        let rows = statement.query_map(
            params![
                environment_id,
                owner_id,
                task_id,
                include_local,
                limit as i64
            ],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                    row.get::<_, String>(5)?,
                    row.get::<_, Option<String>>(6)?,
                    row.get::<_, i64>(7)?,
                    row.get::<_, f32>(8)?,
                    row.get::<_, i64>(9)?,
                ))
            },
        )?;
        let mut events = Vec::new();
        for row in rows {
            let (
                event_id,
                source,
                task_id,
                action_id,
                state,
                summary,
                evidence_ref,
                source_sequence,
                importance,
                received_at_unix_ms,
            ) = row?;
            events.push(ExecutionEventRecord {
                event_id,
                task_id,
                action_id,
                source: ExecutionSource::parse(&source)?,
                source_sequence: source_sequence as u64,
                state: ExecutionState::parse(&state)?,
                summary,
                evidence_ref,
                importance,
                received_at_unix_ms,
            });
        }
        Ok(events)
    }

    pub fn forget_execution_task(
        &mut self,
        environment_id: &str,
        owner_id: &str,
        task_id: &str,
    ) -> Result<usize> {
        validate_scope_id("environment_id", environment_id)?;
        validate_scope_id("owner_id", owner_id)?;
        validate_scope_id("task_id", task_id)?;
        let events_deleted = self.connection.execute(
            "DELETE FROM execution_events
             WHERE environment_id = ?1 AND owner_id = ?2 AND task_id = ?3",
            params![environment_id, owner_id, task_id],
        )?;
        let context_deleted = self.connection.execute(
            "DELETE FROM task_contexts
             WHERE environment_id = ?1 AND owner_id = ?2 AND task_id = ?3",
            params![environment_id, owner_id, task_id],
        )?;
        Ok(events_deleted + context_deleted)
    }

    /// Persists the task objective and pins its platform policy version.
    pub fn update_task_context(
        &mut self,
        environment_id: &str,
        owner_id: &str,
        task_id: &str,
        request: &str,
        platform: Option<(&str, &str)>,
        privacy: MemoryPrivacy,
    ) -> Result<()> {
        validate_scope_id("environment_id", environment_id)?;
        validate_scope_id("owner_id", owner_id)?;
        validate_scope_id("task_id", task_id)?;
        ensure!(
            !request.trim().is_empty() && request.len() <= 20_000,
            "task request must be 1..20000 bytes"
        );
        let existing = self
            .connection
            .query_row(
                "SELECT objective, platform_id, platform_version, privacy FROM task_contexts
             WHERE environment_id = ?1 AND owner_id = ?2 AND task_id = ?3",
                params![environment_id, owner_id, task_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, Option<String>>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        row.get::<_, String>(3)?,
                    ))
                },
            )
            .optional()?;
        match existing {
            None => {
                let (platform_id, platform_version) = platform
                    .map(|(platform_id, version)| {
                        (Some(platform_id.to_string()), Some(version.to_string()))
                    })
                    .unwrap_or((None, None));
                self.connection.execute(
                    "INSERT INTO task_contexts(
                        environment_id, owner_id, task_id, objective, latest_request,
                        platform_id, platform_version, privacy
                     ) VALUES(?1, ?2, ?3, ?4, ?4, ?5, ?6, ?7)",
                    params![
                        environment_id,
                        owner_id,
                        task_id,
                        request.trim(),
                        platform_id,
                        platform_version,
                        privacy.as_str()
                    ],
                )?;
                Ok(())
            }
            Some((_, prior_platform, prior_version, prior_privacy)) => {
                let requested_platform = platform.map(|(platform_id, _)| platform_id);
                let requested_version = platform.map(|(_, version)| version);
                ensure!(
                    prior_platform.as_deref() == requested_platform
                        && prior_version.as_deref() == requested_version,
                    "platform policy version changed during task continuation"
                );
                let retained_privacy =
                    if prior_privacy == "local_only" || privacy == MemoryPrivacy::LocalOnly {
                        "local_only"
                    } else {
                        "remote_allowed"
                    };
                self.connection.execute(
                    "UPDATE task_contexts SET latest_request = ?4, privacy = ?5
                     WHERE environment_id = ?1 AND owner_id = ?2 AND task_id = ?3",
                    params![
                        environment_id,
                        owner_id,
                        task_id,
                        request.trim(),
                        retained_privacy
                    ],
                )?;
                Ok(())
            }
        }
    }

    pub fn task_context(
        &self,
        environment_id: &str,
        owner_id: &str,
        task_id: &str,
        boundary: RecallBoundary,
    ) -> Result<Option<TaskContextRecord>> {
        validate_scope_id("environment_id", environment_id)?;
        validate_scope_id("owner_id", owner_id)?;
        validate_scope_id("task_id", task_id)?;
        let include_local = boundary == RecallBoundary::Local;
        self.connection
            .query_row(
                "SELECT task_id, objective, latest_request, platform_id, platform_version
                 FROM task_contexts
                 WHERE environment_id = ?1 AND owner_id = ?2 AND task_id = ?3
                   AND (?4 OR privacy = 'remote_allowed')",
                params![environment_id, owner_id, task_id, include_local],
                |row| {
                    Ok(TaskContextRecord {
                        task_id: row.get(0)?,
                        objective: row.get(1)?,
                        latest_request: row.get(2)?,
                        platform_id: row.get(3)?,
                        platform_version: row.get(4)?,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn recall(
        &mut self,
        environment_id: &str,
        owner_id: &str,
        query_embedding: &[f32],
        limit: usize,
        boundary: RecallBoundary,
    ) -> Result<Vec<RecallHit>> {
        self.recall_ranked(
            environment_id,
            owner_id,
            query_embedding,
            limit,
            boundary,
            true,
        )
    }

    fn recall_ranked(
        &mut self,
        environment_id: &str,
        owner_id: &str,
        query_embedding: &[f32],
        limit: usize,
        boundary: RecallBoundary,
        mark_accessed: bool,
    ) -> Result<Vec<RecallHit>> {
        validate_scope_id("environment_id", environment_id)?;
        validate_scope_id("owner_id", owner_id)?;
        validate_embedding(query_embedding)?;
        ensure!(limit <= 100, "recall limit cannot exceed 100");
        if limit == 0 {
            return Ok(Vec::new());
        }
        if boundary == RecallBoundary::Remote {
            self.remote_recall_queries += 1;
        }

        let scopes = [
            MemoryScope::general(environment_id),
            MemoryScope::personal(environment_id, owner_id),
        ];
        let mut candidates = Vec::new();
        for scope in scopes {
            self.ensure_index(&scope)?;
            let Some(index) = self.indexes.get(&scope) else {
                continue;
            };
            if index.indexed_count == 0 {
                continue;
            }
            let mut nearest = limit
                .saturating_mul(8)
                .max(INDEX_NEIGHBORHOOD)
                .min(index.indexed_count);
            let (scope_hits, search_underfilled) = loop {
                let neighbors = index.hnsw.search(
                    query_embedding,
                    nearest,
                    nearest
                        .saturating_mul(4)
                        .max(INDEX_NEIGHBORHOOD * 4)
                        .min(index.indexed_count),
                );
                let search_underfilled = neighbors.len() < nearest;
                let mut new_hits = Vec::new();
                for neighbor in neighbors {
                    let Some(memory) = self.load_record(neighbor.d_id as i64)? else {
                        continue;
                    };
                    if boundary == RecallBoundary::Remote
                        && memory.privacy == MemoryPrivacy::LocalOnly
                    {
                        continue;
                    }
                    if memory.scope != scope {
                        continue;
                    }
                    let semantic_score = (1.0_f32 - neighbor.distance).clamp(-1.0, 1.0);
                    if semantic_score < 0.15 {
                        continue;
                    }
                    let age_days =
                        (unix_now().saturating_sub(memory.created_at).max(0) as f64) / 86_400.0;
                    let recency = 2_f64.powf(-age_days / RECENT_MEMORY_HALF_LIFE_DAYS) as f32;
                    let activation_score =
                        semantic_score * 0.84 + recency * 0.10 + memory.importance * 0.06;
                    new_hits.push(RecallHit {
                        memory,
                        semantic_score,
                        activation_score,
                    });
                }

                let enough_visible_hits = new_hits.len() >= limit;
                if boundary == RecallBoundary::Local
                    || enough_visible_hits
                    || nearest >= index.indexed_count
                {
                    break (new_hits, search_underfilled);
                }
                nearest = nearest
                    .saturating_mul(2)
                    .max(nearest + 1)
                    .min(index.indexed_count);
            };
            let scope_hits = if boundary == RecallBoundary::Remote && search_underfilled {
                self.remote_exact_fallbacks += 1;
                self.exact_remote_hits(&scope, query_embedding)?
            } else {
                scope_hits
            };
            candidates.extend(scope_hits);
        }

        candidates.sort_by(|left, right| {
            right
                .activation_score
                .total_cmp(&left.activation_score)
                .then_with(|| right.memory.created_at.cmp(&left.memory.created_at))
                .then_with(|| left.memory.id.cmp(&right.memory.id))
        });
        candidates.truncate(limit);
        if mark_accessed {
            self.mark_accessed(&mut candidates)?;
        }
        Ok(candidates)
    }

    fn mark_accessed(&mut self, hits: &mut [RecallHit]) -> Result<()> {
        let accessed_at = unix_now();
        for hit in hits {
            self.connection.execute(
                "UPDATE memory_items SET access_count = access_count + 1, last_accessed_at = ?1 WHERE id = ?2",
                params![accessed_at, hit.memory.id],
            )?;
            hit.memory.last_accessed_at = Some(accessed_at);
            hit.memory.access_count += 1;
        }
        Ok(())
    }

    pub fn recall_hybrid(
        &mut self,
        environment_id: &str,
        owner_id: &str,
        query_embedding: &[f32],
        query_text: &str,
        limit: usize,
        boundary: RecallBoundary,
    ) -> Result<Vec<RecallHit>> {
        let (hits, _) = self.recall_hybrid_inner(
            environment_id,
            owner_id,
            query_embedding,
            query_text,
            HybridRecallOptions {
                limit,
                boundary,
                capture_diagnostics: false,
            },
        )?;
        Ok(hits)
    }

    #[doc(hidden)]
    pub fn recall_hybrid_with_diagnostics(
        &mut self,
        environment_id: &str,
        owner_id: &str,
        query_embedding: &[f32],
        query_text: &str,
        limit: usize,
        boundary: RecallBoundary,
    ) -> Result<(Vec<RecallHit>, HybridRecallDiagnostics)> {
        let (hits, diagnostics) = self.recall_hybrid_inner(
            environment_id,
            owner_id,
            query_embedding,
            query_text,
            HybridRecallOptions {
                limit,
                boundary,
                capture_diagnostics: true,
            },
        )?;
        let Some(diagnostics) = diagnostics else {
            bail!("hybrid recall diagnostics were not captured");
        };
        Ok((hits, diagnostics))
    }

    fn recall_hybrid_inner(
        &mut self,
        environment_id: &str,
        owner_id: &str,
        query_embedding: &[f32],
        query_text: &str,
        options: HybridRecallOptions,
    ) -> Result<(Vec<RecallHit>, Option<HybridRecallDiagnostics>)> {
        let HybridRecallOptions {
            limit,
            boundary,
            capture_diagnostics,
        } = options;
        ensure!(query_text.len() <= 16_000, "query exceeds 16 KB");
        ensure!(limit <= 100, "recall limit cannot exceed 100");
        if limit == 0 {
            let diagnostics = capture_diagnostics.then_some(HybridRecallDiagnostics {
                semantic_candidate_count: 0,
                lexical_candidate_count: 0,
                candidate_count: 0,
                candidates: Vec::new(),
            });
            return Ok((Vec::new(), diagnostics));
        }
        let candidate_limit = limit.saturating_mul(8).clamp(INDEX_NEIGHBORHOOD, 100);
        let semantic_hits = self.recall_ranked(
            environment_id,
            owner_id,
            query_embedding,
            candidate_limit,
            boundary,
            false,
        )?;
        let semantic_candidate_count = semantic_hits.len();
        let lexical_hits = self.lexical_recall_hits(
            environment_id,
            owner_id,
            query_text,
            candidate_limit,
            boundary,
        )?;
        let lexical_candidate_count = lexical_hits.len();

        let mut fused_scores = HashMap::<i64, f32>::new();
        let mut fused_hits = HashMap::<i64, RecallHit>::new();
        let mut semantic_ranks = HashMap::<i64, usize>::new();
        let mut lexical_ranks = HashMap::<i64, usize>::new();
        for (rank, hit) in semantic_hits.into_iter().enumerate() {
            if capture_diagnostics {
                semantic_ranks.insert(hit.memory.id, rank + 1);
            }
            *fused_scores.entry(hit.memory.id).or_default() += reciprocal_rank_fusion_weight(rank);
            fused_hits.insert(hit.memory.id, hit);
        }
        for (rank, hit) in lexical_hits.into_iter().enumerate() {
            if capture_diagnostics {
                lexical_ranks.insert(hit.memory.id, rank + 1);
            }
            *fused_scores.entry(hit.memory.id).or_default() += reciprocal_rank_fusion_weight(rank);
            fused_hits.entry(hit.memory.id).or_insert(hit);
        }

        let mut candidates = fused_hits.into_values().collect::<Vec<_>>();
        for hit in &mut candidates {
            hit.activation_score = fused_scores[&hit.memory.id];
        }
        candidates.sort_by(|left, right| {
            right
                .activation_score
                .total_cmp(&left.activation_score)
                .then_with(|| right.memory.created_at.cmp(&left.memory.created_at))
                .then_with(|| left.memory.id.cmp(&right.memory.id))
        });
        let diagnostics = capture_diagnostics.then(|| HybridRecallDiagnostics {
            semantic_candidate_count,
            lexical_candidate_count,
            candidate_count: candidates.len(),
            candidates: candidates
                .iter()
                .enumerate()
                .map(|(rank, hit)| HybridRecallCandidateDiagnostic {
                    memory_id: hit.memory.id,
                    source_ref: hit.memory.source_ref.clone(),
                    semantic_rank: semantic_ranks.get(&hit.memory.id).copied(),
                    lexical_rank: lexical_ranks.get(&hit.memory.id).copied(),
                    fused_rank: rank + 1,
                    fused_score: fused_scores[&hit.memory.id],
                })
                .collect(),
        });
        candidates.truncate(limit);
        self.mark_accessed(&mut candidates)?;
        Ok((candidates, diagnostics))
    }

    fn lexical_recall_hits(
        &self,
        environment_id: &str,
        owner_id: &str,
        query_text: &str,
        limit: usize,
        boundary: RecallBoundary,
    ) -> Result<Vec<RecallHit>> {
        let query_terms = token_counts(query_text);
        if query_terms.is_empty() {
            return Ok(Vec::new());
        }
        let scopes = [
            MemoryScope::general(environment_id),
            MemoryScope::personal(environment_id, owner_id),
        ];
        let mut corpus = LexicalStats::default();
        for scope in &scopes {
            if let Some(index) = self.lexical_indexes.get(scope) {
                corpus.merge(if boundary == RecallBoundary::Remote {
                    &index.remote_stats
                } else {
                    &index.all_stats
                });
            }
        }
        if corpus.document_count == 0 {
            return Ok(Vec::new());
        }
        let document_count = corpus.document_count as f64;
        let average_length = (corpus.total_length as f64 / document_count).max(1.0);
        let query_idf = query_terms
            .keys()
            .map(|term| {
                let frequency = *corpus.document_frequency.get(term).unwrap_or(&0) as f64;
                let idf = (1.0 + (document_count - frequency + 0.5) / (frequency + 0.5)).ln();
                (term, idf)
            })
            .collect::<Vec<_>>();

        let mut scores = Vec::<(i64, f64)>::new();
        for scope in &scopes {
            let Some(index) = self.lexical_indexes.get(scope) else {
                continue;
            };
            for (id, document) in &index.documents {
                if boundary == RecallBoundary::Remote
                    && document.privacy == MemoryPrivacy::LocalOnly
                {
                    continue;
                }
                let document_length = document.terms.values().sum::<usize>() as f64;
                let score = query_idf
                    .iter()
                    .filter_map(|(term, idf)| {
                        let frequency = *document.terms.get(*term)? as f64;
                        let denominator = frequency
                            + 1.2 * (1.0 - 0.75 + 0.75 * document_length / average_length);
                        Some(idf * frequency * 2.2 / denominator)
                    })
                    .sum::<f64>();
                if score > 0.0 {
                    scores.push((*id, score));
                }
            }
        }
        scores.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        scores.truncate(limit);
        let mut hits = Vec::with_capacity(scores.len());
        for (id, score) in scores {
            let Some(memory) = self.load_record(id)? else {
                continue;
            };
            hits.push(RecallHit {
                memory,
                semantic_score: 0.0,
                activation_score: score as f32,
            });
        }
        Ok(hits)
    }

    pub fn remote_recall_stats(&self) -> (u64, u64) {
        (self.remote_recall_queries, self.remote_exact_fallbacks)
    }

    pub fn recall_exact_remote(
        &self,
        environment_id: &str,
        owner_id: &str,
        query_embedding: &[f32],
        limit: usize,
    ) -> Result<Vec<RecallHit>> {
        validate_scope_id("environment_id", environment_id)?;
        validate_scope_id("owner_id", owner_id)?;
        validate_embedding(query_embedding)?;
        ensure!(limit <= 100, "recall limit cannot exceed 100");
        if limit == 0 {
            return Ok(Vec::new());
        }
        let scopes = [
            MemoryScope::general(environment_id),
            MemoryScope::personal(environment_id, owner_id),
        ];
        let mut candidates = Vec::new();
        for scope in scopes {
            candidates.extend(self.exact_remote_hits(&scope, query_embedding)?);
        }
        candidates.sort_by(|left, right| {
            right
                .activation_score
                .total_cmp(&left.activation_score)
                .then_with(|| right.memory.created_at.cmp(&left.memory.created_at))
                .then_with(|| left.memory.id.cmp(&right.memory.id))
        });
        candidates.truncate(limit);
        Ok(candidates)
    }

    pub fn forget(&mut self, scope: &MemoryScope, id: i64) -> Result<bool> {
        scope.validate()?;
        let (environment_id, layer, owner_id) = scope.parts();
        let deleted = self.connection.execute(
            "DELETE FROM memory_items WHERE id = ?1 AND environment_id = ?2 AND layer = ?3 AND owner_id IS ?4",
            params![id, environment_id, layer, owner_id],
        )?;
        if deleted > 0 {
            if self.indexes.contains_key(scope) {
                self.rebuild_index(scope)?;
            }
            if self.lexical_indexes.contains_key(scope) {
                let index = self.build_lexical_index(scope)?;
                self.lexical_indexes.insert(scope.clone(), index);
            }
        }
        Ok(deleted > 0)
    }

    pub fn counts(&self, environment_id: &str, owner_id: &str) -> Result<(u64, u64)> {
        let general: u64 = self.connection.query_row(
            "SELECT count(*) FROM memory_items WHERE environment_id = ?1 AND layer = 'general'",
            [environment_id],
            |row| row.get::<_, i64>(0).map(|value| value.max(0) as u64),
        )?;
        let personal: u64 = self.connection.query_row(
            "SELECT count(*) FROM memory_items WHERE environment_id = ?1 AND layer = 'personal' AND owner_id = ?2",
            params![environment_id, owner_id],
            |row| row.get::<_, i64>(0).map(|value| value.max(0) as u64),
        )?;
        Ok((general, personal))
    }

    fn ensure_index(&mut self, scope: &MemoryScope) -> Result<()> {
        if !self.indexes.contains_key(scope) {
            let index = self.build_index(scope)?;
            self.indexes.insert(scope.clone(), index);
        }
        if !self.lexical_indexes.contains_key(scope) {
            let index = self.build_lexical_index(scope)?;
            self.lexical_indexes.insert(scope.clone(), index);
        }
        Ok(())
    }

    fn rebuild_index(&mut self, scope: &MemoryScope) -> Result<()> {
        let index = self.build_index(scope)?;
        self.indexes.insert(scope.clone(), index);
        Ok(())
    }

    fn build_index(&self, scope: &MemoryScope) -> Result<MemoryIndex> {
        let (environment_id, layer, owner_id) = scope.parts();
        let mut statement = self.connection.prepare(
            "SELECT id, embedding FROM memory_items
             WHERE environment_id = ?1 AND layer = ?2 AND owner_id IS ?3 ORDER BY id",
        )?;
        let rows = statement.query_map(params![environment_id, layer, owner_id], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?))
        })?;
        let mut vectors = Vec::new();
        for row in rows {
            let (id, bytes) = row?;
            vectors.push((id, decode_embedding(&bytes)?));
        }

        let capacity = vectors
            .len()
            .saturating_add(INDEX_EXTRA_CAPACITY)
            .max(INDEX_EXTRA_CAPACITY);
        let hnsw = Hnsw::new(16, capacity, 16, 100, DistCosine {});
        for (id, embedding) in &vectors {
            hnsw.insert((embedding, *id as usize));
        }
        Ok(MemoryIndex {
            hnsw,
            indexed_count: vectors.len(),
            capacity,
        })
    }

    fn build_lexical_index(&self, scope: &MemoryScope) -> Result<LexicalIndex> {
        let (environment_id, layer, owner_id) = scope.parts();
        let mut statement = self.connection.prepare(
            "SELECT id, content, privacy FROM memory_items
             WHERE environment_id = ?1 AND layer = ?2 AND owner_id IS ?3 ORDER BY id",
        )?;
        let rows = statement.query_map(params![environment_id, layer, owner_id], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })?;
        let mut index = LexicalIndex::default();
        for row in rows {
            let (id, content, privacy) = row?;
            index.insert(id, &content, MemoryPrivacy::parse(&privacy)?);
        }
        Ok(index)
    }

    fn load_record(&self, id: i64) -> Result<Option<MemoryRecord>> {
        self.connection
            .query_row(
                "SELECT id, environment_id, layer, owner_id, kind, content, source_ref, confidence,
                    importance, privacy, created_at, last_accessed_at, access_count
             FROM memory_items WHERE id = ?1",
                [id],
                |row| {
                    let environment_id: String = row.get(1)?;
                    let layer: String = row.get(2)?;
                    let owner_id: Option<String> = row.get(3)?;
                    let scope = match (layer.as_str(), owner_id) {
                        ("general", None) => MemoryScope::general(environment_id),
                        ("personal", Some(owner_id)) => {
                            MemoryScope::personal(environment_id, owner_id)
                        }
                        _ => return Err(rusqlite::Error::InvalidQuery),
                    };
                    let kind = MemoryKind::parse(&row.get::<_, String>(4)?)
                        .map_err(|_| rusqlite::Error::InvalidQuery)?;
                    let privacy = MemoryPrivacy::parse(&row.get::<_, String>(9)?)
                        .map_err(|_| rusqlite::Error::InvalidQuery)?;
                    Ok(MemoryRecord {
                        id: row.get(0)?,
                        scope,
                        kind,
                        content: row.get(5)?,
                        source_ref: row.get(6)?,
                        confidence: row.get(7)?,
                        importance: row.get(8)?,
                        privacy,
                        created_at: row.get(10)?,
                        last_accessed_at: row.get(11)?,
                        access_count: row.get::<_, i64>(12)?.max(0) as u64,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    fn exact_remote_hits(
        &self,
        scope: &MemoryScope,
        query_embedding: &[f32],
    ) -> Result<Vec<RecallHit>> {
        let (environment_id, layer, owner_id) = scope.parts();
        let mut statement = self.connection.prepare(
            "SELECT id, embedding FROM memory_items
             WHERE environment_id = ?1 AND layer = ?2 AND owner_id IS ?3
                 AND privacy = 'remote_allowed' ORDER BY id",
        )?;
        let rows = statement.query_map(params![environment_id, layer, owner_id], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?))
        })?;
        let mut hits = Vec::new();
        for row in rows {
            let (id, bytes) = row?;
            let embedding = decode_embedding(&bytes)?;
            let semantic_score = cosine_similarity(query_embedding, &embedding);
            if semantic_score < 0.15 {
                continue;
            }
            let Some(memory) = self.load_record(id)? else {
                continue;
            };
            let age_days = (unix_now().saturating_sub(memory.created_at).max(0) as f64) / 86_400.0;
            let recency = 2_f64.powf(-age_days / RECENT_MEMORY_HALF_LIFE_DAYS) as f32;
            let activation_score =
                semantic_score * 0.84 + recency * 0.10 + memory.importance * 0.06;
            hits.push(RecallHit {
                memory,
                semantic_score,
                activation_score,
            });
        }
        Ok(hits)
    }
}

fn encode_embedding(embedding: &[f32]) -> Vec<u8> {
    embedding
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn token_counts(text: &str) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for token in text
        .to_lowercase()
        .split(|character: char| !character.is_alphanumeric())
        .filter(|token| token.chars().count() > 1)
    {
        *counts.entry(token.to_string()).or_default() += 1;
    }
    counts
}

fn reciprocal_rank_fusion_weight(rank: usize) -> f32 {
    1.0 / (60.0 + rank as f32 + 1.0)
}

fn decode_embedding(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        bytes.len().is_multiple_of(4),
        "stored embedding has an invalid byte length"
    );
    let vector = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect::<Vec<_>>();
    validate_embedding(&vector)?;
    Ok(vector)
}

fn validate_embedding(embedding: &[f32]) -> Result<()> {
    ensure!(!embedding.is_empty(), "embedding cannot be empty");
    ensure!(
        embedding.iter().all(|value| value.is_finite()),
        "embedding contains non-finite values"
    );
    ensure!(
        embedding.iter().any(|value| value.abs() > f32::EPSILON),
        "embedding cannot be zero"
    );
    Ok(())
}

fn cosine_similarity(left: &[f32], right: &[f32]) -> f32 {
    if left.len() != right.len() {
        return 0.0;
    }
    let dot = left
        .iter()
        .zip(right)
        .map(|(left, right)| f64::from(*left) * f64::from(*right))
        .sum::<f64>();
    let left_norm = left
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        .sqrt();
    let right_norm = right
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        .sqrt();
    if left_norm <= f64::EPSILON || right_norm <= f64::EPSILON {
        return 0.0;
    }
    (dot / (left_norm * right_norm)).clamp(-1.0, 1.0) as f32
}

fn validate_scope_id(name: &str, value: &str) -> Result<()> {
    if value.is_empty()
        || value.len() > 128
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._:/-".contains(&byte))
    {
        bail!("{name} must be 1..128 ASCII letters, digits, or . _ : / -");
    }
    Ok(())
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs().min(i64::MAX as u64) as i64)
        .unwrap_or_default()
}

fn unix_now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis().min(i64::MAX as u128) as i64)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(content: &str, privacy: MemoryPrivacy) -> MemoryInput {
        MemoryInput {
            kind: MemoryKind::Fact,
            content: content.into(),
            source_ref: Some("test".into()),
            confidence: 1.0,
            importance: 0.5,
            privacy,
        }
    }

    fn execution_event(
        event_id: &str,
        state: ExecutionState,
        summary: &str,
        evidence_ref: Option<&str>,
        importance: f32,
    ) -> ExecutionEventInput {
        ExecutionEventInput {
            event_id: event_id.into(),
            task_id: "task-1".into(),
            action_id: "action-1".into(),
            source_sequence: 1,
            state,
            summary: summary.into(),
            evidence_ref: evidence_ref.map(str::to_string),
            importance,
        }
    }

    #[test]
    fn execution_ledger_deduplicates_and_enforces_owner_and_privacy_scope() -> Result<()> {
        let mut store = MemoryStore::in_memory()?;
        let planned = execution_event(
            "plan-1",
            ExecutionState::Planned,
            "Abrir a página",
            None,
            0.5,
        );
        assert!(store.record_execution_event(
            "lab",
            "marcos",
            ExecutionSource::Loran,
            &planned,
            MemoryPrivacy::RemoteAllowed,
        )?);
        let succeeded = execution_event(
            "host-1",
            ExecutionState::Succeeded,
            "A página foi aberta e confirmada pelo host",
            Some("host://actions/host-1"),
            0.9,
        );
        assert!(store.record_execution_event(
            "lab",
            "marcos",
            ExecutionSource::Host,
            &succeeded,
            MemoryPrivacy::LocalOnly,
        )?);
        assert!(!store.record_execution_event(
            "lab",
            "marcos",
            ExecutionSource::Host,
            &succeeded,
            MemoryPrivacy::LocalOnly,
        )?);

        let local = store.recent_execution_events(
            "lab",
            "marcos",
            Some("task-1"),
            RecallBoundary::Local,
            8,
        )?;
        assert_eq!(local.len(), 1);
        assert_eq!(local[0].state, ExecutionState::Succeeded);
        assert_eq!(local[0].source, ExecutionSource::Host);
        assert_eq!(local[0].source_sequence, 1);
        assert_eq!(
            local[0].evidence_ref.as_deref(),
            Some("host://actions/host-1")
        );

        let remote = store.recent_execution_events(
            "lab",
            "marcos",
            Some("task-1"),
            RecallBoundary::Remote,
            8,
        )?;
        assert!(
            remote.is_empty(),
            "remote recall cannot fall back to stale planned state"
        );
        let other_owner =
            store.recent_execution_events("lab", "another-user", None, RecallBoundary::Local, 8)?;
        assert!(other_owner.is_empty());
        Ok(())
    }

    #[test]
    fn execution_ledger_rejects_event_id_and_sequence_collisions() -> Result<()> {
        let mut store = MemoryStore::in_memory()?;
        let first = execution_event(
            "host-1",
            ExecutionState::Started,
            "Host started action",
            None,
            0.7,
        );
        store.record_execution_event(
            "lab",
            "marcos",
            ExecutionSource::Host,
            &first,
            MemoryPrivacy::LocalOnly,
        )?;

        let mut changed_replay = first.clone();
        changed_replay.summary = "Different payload under the same event ID".into();
        assert!(
            store
                .record_execution_event(
                    "lab",
                    "marcos",
                    ExecutionSource::Host,
                    &changed_replay,
                    MemoryPrivacy::LocalOnly,
                )
                .is_err()
        );

        let mut sequence_collision = first;
        sequence_collision.event_id = "host-2".into();
        assert!(
            store
                .record_execution_event(
                    "lab",
                    "marcos",
                    ExecutionSource::Host,
                    &sequence_collision,
                    MemoryPrivacy::LocalOnly,
                )
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn task_context_resumes_objective_and_pins_platform_privately() -> Result<()> {
        let mut store = MemoryStore::in_memory()?;
        store.update_task_context(
            "lab",
            "marcos",
            "task-1",
            "Open the requested web page",
            Some(("web", "2026-12-24.1")),
            MemoryPrivacy::LocalOnly,
        )?;
        store.update_task_context(
            "lab",
            "marcos",
            "task-1",
            "Continue",
            Some(("web", "2026-12-24.1")),
            MemoryPrivacy::RemoteAllowed,
        )?;
        let local = store
            .task_context("lab", "marcos", "task-1", RecallBoundary::Local)?
            .expect("local task context");
        assert_eq!(local.objective, "Open the requested web page");
        assert_eq!(local.latest_request, "Continue");
        assert!(
            store
                .task_context("lab", "marcos", "task-1", RecallBoundary::Remote)?
                .is_none()
        );
        assert!(
            store
                .update_task_context(
                    "lab",
                    "marcos",
                    "task-1",
                    "Continue",
                    Some(("web", "2026-12-25.1")),
                    MemoryPrivacy::LocalOnly,
                )
                .is_err()
        );
        assert!(
            store
                .update_task_context(
                    "lab",
                    "marcos",
                    "task-1",
                    "Continue",
                    None,
                    MemoryPrivacy::LocalOnly,
                )
                .is_err()
        );
        assert_eq!(store.forget_execution_task("lab", "marcos", "task-1")?, 1);
        store.update_task_context(
            "lab",
            "marcos",
            "task-1",
            "A new task",
            Some(("web", "2026-12-25.1")),
            MemoryPrivacy::LocalOnly,
        )?;
        Ok(())
    }

    #[test]
    fn execution_ledger_survives_database_reopen_and_can_be_forgotten() -> Result<()> {
        let path = std::env::temp_dir().join(format!(
            "loran-execution-ledger-{}-{}.sqlite3",
            std::process::id(),
            unix_now_ms()
        ));
        {
            let mut store = MemoryStore::open(&path)?;
            let event = execution_event(
                "host-1",
                ExecutionState::Unknown,
                "A solicitação expirou; o efeito precisa ser verificado",
                None,
                1.0,
            );
            store.record_execution_event(
                "lab",
                "marcos",
                ExecutionSource::Host,
                &event,
                MemoryPrivacy::LocalOnly,
            )?;
        }
        {
            let mut store = MemoryStore::open(&path)?;
            let events = store.recent_execution_events(
                "lab",
                "marcos",
                Some("task-1"),
                RecallBoundary::Local,
                8,
            )?;
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].state, ExecutionState::Unknown);
            assert!(events[0].evidence_ref.is_none());
            assert_eq!(store.forget_execution_task("lab", "marcos", "task-1")?, 1);
            assert!(
                store
                    .recent_execution_events("lab", "marcos", None, RecallBoundary::Local, 8,)?
                    .is_empty()
            );
        }
        for suffix in ["", "-wal", "-shm"] {
            let candidate = std::path::PathBuf::from(format!("{}{suffix}", path.display()));
            let _ = std::fs::remove_file(candidate);
        }
        Ok(())
    }

    #[test]
    fn general_and_personal_memory_are_isolated_and_semantically_indexed() -> Result<()> {
        let mut store = MemoryStore::in_memory()?;
        store.remember(
            MemoryScope::general("lab"),
            input("The project uses a Rust core", MemoryPrivacy::RemoteAllowed),
            &[1.0, 0.0, 0.0],
        )?;
        store.remember(
            MemoryScope::personal("lab", "marcos"),
            input(
                "The user prefers concise Portuguese answers",
                MemoryPrivacy::RemoteAllowed,
            ),
            &[0.95, 0.05, 0.0],
        )?;
        store.remember(
            MemoryScope::personal("lab", "another-user"),
            input("Private unrelated note", MemoryPrivacy::RemoteAllowed),
            &[0.99, 0.0, 0.0],
        )?;

        let hits = store.recall("lab", "marcos", &[1.0, 0.0, 0.0], 5, RecallBoundary::Local)?;
        assert_eq!(hits.len(), 2);
        assert!(
            hits.iter()
                .all(|hit| hit.memory.content != "Private unrelated note")
        );
        assert!(
            hits.iter()
                .any(|hit| matches!(hit.memory.scope, MemoryScope::General { .. }))
        );
        assert!(
            hits.iter()
                .any(|hit| matches!(hit.memory.scope, MemoryScope::Personal { .. }))
        );
        Ok(())
    }

    #[test]
    fn remote_recall_filters_local_only_memory() -> Result<()> {
        let mut store = MemoryStore::in_memory()?;
        store.remember(
            MemoryScope::personal("lab", "marcos"),
            input("Local private memory", MemoryPrivacy::LocalOnly),
            &[1.0, 0.0],
        )?;
        store.remember(
            MemoryScope::personal("lab", "marcos"),
            input("Approved remote memory", MemoryPrivacy::RemoteAllowed),
            &[0.99, 0.01],
        )?;
        let hits = store.recall("lab", "marcos", &[1.0, 0.0], 5, RecallBoundary::Remote)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].memory.content, "Approved remote memory");
        Ok(())
    }

    #[test]
    fn hybrid_recall_finds_a_lexical_match_and_preserves_scope_privacy() -> Result<()> {
        let mut store = MemoryStore::in_memory()?;
        for index in 0..40 {
            store.remember(
                MemoryScope::general("lab"),
                input(
                    &format!("unrelated indexed filler note {index}"),
                    MemoryPrivacy::RemoteAllowed,
                ),
                &[1.0, 0.0],
            )?;
        }
        let expected_id = store.remember(
            MemoryScope::general("lab"),
            input(
                "mangosteen calibration phrase",
                MemoryPrivacy::RemoteAllowed,
            ),
            &[0.0, 1.0],
        )?;
        store.remember(
            MemoryScope::personal("lab", "marcos"),
            input(
                "mangosteen calibration phrase private copy",
                MemoryPrivacy::LocalOnly,
            ),
            &[1.0, 0.0],
        )?;
        store.remember(
            MemoryScope::personal("lab", "another-user"),
            input(
                "mangosteen calibration phrase other owner",
                MemoryPrivacy::RemoteAllowed,
            ),
            &[1.0, 0.0],
        )?;

        let (hits, diagnostics) = store.recall_hybrid_with_diagnostics(
            "lab",
            "marcos",
            &[1.0, 0.0],
            "mangosteen calibration phrase",
            2,
            RecallBoundary::Remote,
        )?;
        assert_eq!(hits.len(), 2);
        let target = hits
            .iter()
            .find(|hit| hit.memory.id == expected_id)
            .expect("lexical match should survive semantic candidate filtering");
        let target_diagnostic = diagnostics
            .candidates
            .iter()
            .find(|candidate| candidate.memory_id == expected_id)
            .expect("lexical candidate should be available for diagnosis");
        assert_eq!(target.memory.privacy, MemoryPrivacy::RemoteAllowed);
        assert!(matches!(target.memory.scope, MemoryScope::General { .. }));
        assert_eq!(target.memory.access_count, 1);
        assert_eq!(target_diagnostic.lexical_rank, Some(1));
        assert_eq!(target_diagnostic.semantic_rank, None);
        assert_eq!(
            target_diagnostic.fused_rank,
            hits.iter()
                .position(|hit| hit.memory.id == expected_id)
                .expect("diagnostic candidate should be in the returned ranking")
                + 1
        );
        assert!(
            hits.iter()
                .all(|hit| hit.memory.content != "mangosteen calibration phrase private copy")
        );
        assert!(
            hits.iter()
                .all(|hit| hit.memory.content != "mangosteen calibration phrase other owner")
        );
        Ok(())
    }

    #[test]
    fn remote_recall_searches_past_local_only_neighbors() -> Result<()> {
        let mut store = MemoryStore::in_memory()?;
        let private_embedding = [1.0, 0.0];
        let allowed_embedding = [0.99, 0.1];
        for index in 0..40 {
            store.remember(
                MemoryScope::personal("lab", "marcos"),
                input(
                    &format!("private nearby memory {index}"),
                    MemoryPrivacy::LocalOnly,
                ),
                &private_embedding,
            )?;
        }
        let allowed_id = store.remember(
            MemoryScope::personal("lab", "marcos"),
            input("allowed relevant memory", MemoryPrivacy::RemoteAllowed),
            &allowed_embedding,
        )?;

        let hits = store.recall(
            "lab",
            "marcos",
            &private_embedding,
            1,
            RecallBoundary::Remote,
        )?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].memory.id, allowed_id);
        assert_eq!(store.remote_recall_stats(), (1, 1));
        Ok(())
    }

    #[test]
    fn forgetting_rebuilds_the_scope_index() -> Result<()> {
        let mut store = MemoryStore::in_memory()?;
        let scope = MemoryScope::personal("lab", "marcos");
        let id = store.remember(
            scope.clone(),
            input("Forget me", MemoryPrivacy::LocalOnly),
            &[1.0, 0.0],
        )?;
        assert_eq!(
            store
                .recall_hybrid(
                    "lab",
                    "marcos",
                    &[1.0, 0.0],
                    "Forget me",
                    1,
                    RecallBoundary::Local,
                )?
                .len(),
            1
        );
        assert!(store.forget(&scope, id)?);
        assert!(
            store
                .recall_hybrid(
                    "lab",
                    "marcos",
                    &[1.0, 0.0],
                    "Forget me",
                    1,
                    RecallBoundary::Local,
                )?
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn memory_survives_reopening_a_database() -> Result<()> {
        let unique = format!("brain-memory-{}-{}.sqlite3", std::process::id(), unix_now());
        let path = std::env::temp_dir().join(unique);
        {
            let mut store = MemoryStore::open(&path)?;
            store.remember(
                MemoryScope::personal("lab", "marcos"),
                input("Persisted memory", MemoryPrivacy::LocalOnly),
                &[0.0, 1.0],
            )?;
        }
        {
            let mut store = MemoryStore::open(&path)?;
            let hits = store.recall("lab", "marcos", &[0.0, 1.0], 1, RecallBoundary::Local)?;
            assert_eq!(hits[0].memory.content, "Persisted memory");
        }
        let _ = std::fs::remove_file(&path);
        Ok(())
    }
}
