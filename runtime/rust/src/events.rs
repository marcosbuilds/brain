use std::io::{self, Write};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::effort::EffortLevel;
use crate::memory::{ExecutionEventInput, ExecutionState};
use crate::session::PlanStep;

pub const SESSION_EVENT_SCHEMA: &str = "brain-session-event-v5";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProgressPhase {
    MemorySearch,
    ModelResponse,
    MemorySave,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProgressState {
    Started,
    Waiting,
    Completed,
    Failed,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionEventBody {
    SessionStarted {
        runtime_version: String,
        runtime_id: String,
        language_model_id: String,
        loran_model_status: String,
        memory_mode: String,
        task_memory_mode: String,
    },
    TurnStarted {
        task_id: String,
        effort_level: EffortLevel,
    },
    Progress {
        phase: ProgressPhase,
        state: ProgressState,
        message: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        elapsed_ms: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        item_count: Option<usize>,
        #[serde(skip_serializing_if = "Option::is_none")]
        stage_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        prompt_tokens: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        completion_tokens: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        total_tokens: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        finish_reason: Option<String>,
    },
    ClarificationRequested {
        question_id: String,
        question: String,
        choices: Vec<String>,
    },
    ExecutionEventStored {
        event_id: String,
        task_id: String,
        action_id: String,
        state: ExecutionState,
        duplicate: bool,
    },
    PlanProposed {
        task_id: String,
        summary: String,
        steps: Vec<PlanStep>,
        assumptions: Vec<String>,
    },
    TaskWaitingForHost {
        task_id: String,
    },
    ClarificationAnswered {
        question_id: String,
    },
    QuestionCancelled {
        question_id: String,
    },
    TurnCancelled,
    AssistantMessage {
        text: String,
    },
    TurnCompleted,
    TurnFailed {
        code: String,
        message: String,
    },
    InputRejected {
        code: String,
        message: String,
    },
    SessionEnded,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SessionEvent {
    pub schema: String,
    pub session_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    pub sequence: u64,
    pub emitted_at_unix_ms: u128,
    #[serde(flatten)]
    pub body: SessionEventBody,
}

impl SessionEvent {
    pub fn new(
        session_id: impl Into<String>,
        turn_id: Option<String>,
        sequence: u64,
        body: SessionEventBody,
    ) -> Self {
        let emitted_at_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        Self {
            schema: SESSION_EVENT_SCHEMA.to_string(),
            session_id: session_id.into(),
            turn_id,
            sequence,
            emitted_at_unix_ms,
            body,
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionInput {
    UserMessage {
        text: String,
        #[serde(default)]
        task_id: Option<String>,
        #[serde(default)]
        effort_level: Option<EffortLevel>,
        #[serde(default)]
        platform_context: Option<PlatformContext>,
    },
    HostExecutionEvent {
        event: ExecutionEventInput,
    },
    ClarificationResponse {
        question_id: String,
        text: String,
    },
    CancelQuestion {
        question_id: String,
    },
    EndSession,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PlatformContext {
    pub platform_id: String,
    pub version: String,
    #[serde(default)]
    pub instructions: String,
    #[serde(default)]
    pub skills: Vec<PlatformSkill>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PlatformSkill {
    pub id: String,
    pub name: String,
    pub instructions: String,
}

pub trait EventSink {
    fn emit(&mut self, event: &SessionEvent) -> io::Result<()>;
}

pub struct JsonLinesEventSink<W> {
    writer: W,
}

impl<W> JsonLinesEventSink<W> {
    pub fn new(writer: W) -> Self {
        Self { writer }
    }

    pub fn into_inner(self) -> W {
        self.writer
    }
}

impl<W: Write> EventSink for JsonLinesEventSink<W> {
    fn emit(&mut self, event: &SessionEvent) -> io::Result<()> {
        serde_json::to_writer(&mut self.writer, event).map_err(io::Error::other)?;
        self.writer.write_all(b"\n")?;
        self.writer.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_lines_sink_writes_parseable_ordered_events() -> io::Result<()> {
        let mut sink = JsonLinesEventSink::new(Vec::new());
        let first = SessionEvent::new(
            "session-a",
            Some("turn-1".into()),
            1,
            SessionEventBody::TurnStarted {
                task_id: "task-1".into(),
                effort_level: EffortLevel::Medium,
            },
        );
        let second = SessionEvent::new(
            "session-a",
            Some("turn-1".into()),
            2,
            SessionEventBody::Progress {
                phase: ProgressPhase::MemorySearch,
                state: ProgressState::Started,
                message: "Buscando memórias relevantes.".into(),
                elapsed_ms: None,
                item_count: None,
                stage_id: None,
                prompt_tokens: None,
                completion_tokens: None,
                total_tokens: None,
                finish_reason: None,
            },
        );
        sink.emit(&first)?;
        sink.emit(&second)?;

        let output = String::from_utf8(sink.into_inner()).expect("JSON is UTF-8");
        let events = output
            .lines()
            .map(serde_json::from_str::<SessionEvent>)
            .collect::<Result<Vec<_>, _>>()
            .expect("each event is valid JSON");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].sequence, 1);
        assert_eq!(events[1].sequence, 2);
        assert_eq!(events[1].session_id, "session-a");
        assert_eq!(events[1].schema, SESSION_EVENT_SCHEMA);
        let turn_started = serde_json::to_value(&events[0])?;
        assert_eq!(turn_started["effort_level"], "medium");
        Ok(())
    }

    #[test]
    fn session_started_separates_runtime_backend_and_unavailable_loran_weights()
    -> Result<(), Box<dyn std::error::Error>> {
        let event = SessionEvent::new(
            "session-a",
            None,
            1,
            SessionEventBody::SessionStarted {
                runtime_version: "0.1.8".into(),
                runtime_id: "brain-runtime-rust-lab".into(),
                language_model_id: "provider/backend-model".into(),
                loran_model_status: "weights_not_present".into(),
                memory_mode: "off".into(),
                task_memory_mode: "host_events".into(),
            },
        );
        let value = serde_json::to_value(event)?;
        assert_eq!(value["schema"], SESSION_EVENT_SCHEMA);
        assert_eq!(value["runtime_id"], "brain-runtime-rust-lab");
        assert_eq!(value["language_model_id"], "provider/backend-model");
        assert_eq!(value["loran_model_status"], "weights_not_present");
        assert_eq!(value["task_memory_mode"], "host_events");
        Ok(())
    }

    #[test]
    fn session_inputs_require_a_question_id_for_clarification_answers() {
        let input: SessionInput = serde_json::from_str(
            r#"{"type":"clarification_response","question_id":"q-session-1","text":"Portugal"}"#,
        )
        .expect("valid clarification response");
        assert_eq!(
            input,
            SessionInput::ClarificationResponse {
                question_id: "q-session-1".into(),
                text: "Portugal".into(),
            }
        );
        assert!(
            serde_json::from_str::<SessionInput>(
                r#"{"type":"clarification_response","text":"Portugal"}"#
            )
            .is_err()
        );
    }

    #[test]
    fn user_messages_keep_legacy_shape_and_accept_task_platform_context() {
        let legacy: SessionInput =
            serde_json::from_str(r#"{"type":"user_message","text":"continue"}"#)
                .expect("legacy user message remains valid");
        assert!(matches!(
            legacy,
            SessionInput::UserMessage {
                task_id: None,
                effort_level: None,
                platform_context: None,
                ..
            }
        ));

        let configured: SessionInput = serde_json::from_str(
            r#"{"type":"user_message","text":"continue","task_id":"task-a","effort_level":"extra","platform_context":{"platform_id":"web","version":"2026-12-24.1","instructions":"Return short UI text.","skills":[{"id":"browser","name":"Browser tasks","instructions":"Ask before external posts."}]}}"#,
        )
        .expect("typed platform context parses");
        let SessionInput::UserMessage {
            task_id,
            effort_level,
            platform_context,
            ..
        } = configured
        else {
            panic!("expected user message")
        };
        assert_eq!(task_id.as_deref(), Some("task-a"));
        assert_eq!(effort_level, Some(EffortLevel::Extra));
        assert_eq!(platform_context.expect("context").skills.len(), 1);
    }

    #[test]
    fn unsupported_effort_levels_are_rejected() {
        assert!(
            serde_json::from_str::<SessionInput>(
                r#"{"type":"user_message","text":"hello","effort_level":"extreme"}"#
            )
            .is_err()
        );
    }
}
