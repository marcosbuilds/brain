use std::io::{self, BufRead};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use brain_runtime::RUNTIME_VERSION;
use brain_runtime::config::{ChatMemoryMode, PrivacyMode, RuntimeConfig, validate_id};
use brain_runtime::effort::{AgentStage, EffortLevel};
use brain_runtime::events::{
    EventSink, JsonLinesEventSink, PlatformContext, ProgressPhase, ProgressState, SessionEvent,
    SessionEventBody, SessionInput,
};
use brain_runtime::memory::{
    ExecutionEventInput, ExecutionEventRecord, ExecutionSource, ExecutionState, MemoryPrivacy,
    MemoryStore, TaskContextRecord,
};
use brain_runtime::model::LocalEmbedder;
use brain_runtime::provider::{ChatMessage, ModelClient};
use brain_runtime::session::{
    ClarificationGate, GateError, ModelTurnOutput, parse_model_turn_output,
};
use brain_runtime::{LORAN_MODEL_STATUS, RUNTIME_ID};
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::{messages_for_turn, recall_boundary, store_user_episode};

const MAX_SESSION_INPUT_CHARS: usize = 20_000;
const MAX_SESSION_EVENT_BYTES: usize = 48_000;
const MAX_CLARIFICATION_RESPONSE_CHARS: usize = 4_000;
const MAX_SESSION_CLARIFICATIONS: u64 = 5;

struct SessionEvents<W> {
    sink: JsonLinesEventSink<W>,
    session_id: String,
    sequence: u64,
}

impl<W: io::Write> SessionEvents<W> {
    fn new(writer: W, session_id: String) -> Self {
        Self {
            sink: JsonLinesEventSink::new(writer),
            session_id,
            sequence: 0,
        }
    }

    fn emit(&mut self, turn_id: Option<&str>, body: SessionEventBody) -> Result<()> {
        self.sequence += 1;
        self.sink.emit(&SessionEvent::new(
            self.session_id.clone(),
            turn_id.map(str::to_string),
            self.sequence,
            body,
        ))?;
        Ok(())
    }
}

struct ActiveSessionTurn {
    turn_id: String,
    task_id: String,
    effort_level: EffortLevel,
    original_request: String,
    history: Vec<ChatMessage>,
    platform_context: Option<PlatformContext>,
    pending_question: Option<String>,
    clarification_number: u64,
    user_inputs: Vec<(String, Vec<f32>)>,
}

struct TurnCompletionContext<'a, W: io::Write> {
    active: &'a mut Option<ActiveSessionTurn>,
    clarification_gate: &'a mut ClarificationGate,
    events: &'a mut SessionEvents<W>,
    environment_id: &'a str,
    owner_id: &'a str,
    store: &'a mut MemoryStore,
    config: &'a RuntimeConfig,
}

struct SessionTurnContext<'a> {
    provider: &'a str,
    model_id: &'a str,
    developer: Option<&'a str>,
    hits: &'a [brain_runtime::memory::RecallHit],
    history: &'a [ChatMessage],
    question: &'a str,
    task_id: &'a str,
    task_events: &'a [ExecutionEventRecord],
    task_context: Option<&'a TaskContextRecord>,
    platform_context: Option<&'a PlatformContext>,
    effort_level: EffortLevel,
}

pub(super) fn run(args: &[String]) -> Result<()> {
    if args.len() != 3 {
        bail!("usage: brain session <environment> <owner> <session_id>");
    }
    brain_runtime::config::validate_id("session_id", &args[2])?;
    let config = RuntimeConfig::from_env()?;
    let client = ModelClient::from_env(&config)?;
    let mut embedder = LocalEmbedder::load(&config.embedding_model_dir)?;
    let mut store = MemoryStore::open(&config.database_path)?;
    let stdin = io::stdin();
    let mut events = SessionEvents::new(io::stdout().lock(), args[2].clone());
    let mut sequence = 0_u64;
    let mut active: Option<ActiveSessionTurn> = None;
    let mut clarification_gate = ClarificationGate::default();

    events.emit(
        None,
        SessionEventBody::SessionStarted {
            runtime_version: RUNTIME_VERSION.into(),
            runtime_id: RUNTIME_ID.into(),
            language_model_id: client.model_id().into(),
            loran_model_status: LORAN_MODEL_STATUS.into(),
            memory_mode: config.chat_memory_mode.as_str().into(),
            task_memory_mode: config.task_memory_mode.as_str().into(),
        },
    )?;

    for line in stdin.lock().lines() {
        let line = line?;
        if line.len() > MAX_SESSION_EVENT_BYTES {
            events.emit(
                active.as_ref().map(|turn| turn.turn_id.as_str()),
                SessionEventBody::InputRejected {
                    code: "event_too_large".into(),
                    message: "O evento ultrapassa o limite de tamanho da sessão.".into(),
                },
            )?;
            continue;
        }
        let input = match serde_json::from_str::<SessionInput>(&line) {
            Ok(input) => input,
            Err(_) => {
                events.emit(
                    active.as_ref().map(|turn| turn.turn_id.as_str()),
                    SessionEventBody::InputRejected {
                        code: "invalid_input".into(),
                        message:
                            "A entrada precisa ser um evento JSON válido do contrato da sessão."
                                .into(),
                    },
                )?;
                continue;
            }
        };

        match input {
            SessionInput::EndSession => {
                if let Some(turn) = active.take()
                    && let Some(question_id) = turn.pending_question
                {
                    let _ = clarification_gate.cancel(&question_id);
                    events.emit(
                        Some(&turn.turn_id),
                        SessionEventBody::QuestionCancelled { question_id },
                    )?;
                    events.emit(Some(&turn.turn_id), SessionEventBody::TurnCancelled)?;
                }
                events.emit(None, SessionEventBody::SessionEnded)?;
                return Ok(());
            }
            SessionInput::UserMessage {
                text,
                task_id,
                effort_level,
                platform_context,
            } => {
                if active.is_some() {
                    events.emit(
                        active.as_ref().map(|turn| turn.turn_id.as_str()),
                        SessionEventBody::InputRejected {
                            code: if clarification_gate.is_waiting() {
                                "clarification_required".into()
                            } else {
                                "turn_in_progress".into()
                            },
                            message: if clarification_gate.is_waiting() {
                                "Responda à pergunta pendente ou cancele-a antes de iniciar outra tarefa.".into()
                            } else {
                                "A tarefa atual ainda está em andamento.".into()
                            },
                        },
                    )?;
                    continue;
                }
                let text = text.trim();
                if text.is_empty() {
                    events.emit(
                        None,
                        SessionEventBody::InputRejected {
                            code: "empty_message".into(),
                            message: "A mensagem não pode estar vazia.".into(),
                        },
                    )?;
                    continue;
                }
                if text.chars().count() > MAX_SESSION_INPUT_CHARS {
                    events.emit(
                        None,
                        SessionEventBody::InputRejected {
                            code: "message_too_long".into(),
                            message: format!("A mensagem ultrapassa o limite de {MAX_SESSION_INPUT_CHARS} caracteres."),
                        },
                    )?;
                    continue;
                }
                let effort_level = effort_level.unwrap_or_default();
                let effort_profile = effort_level.profile();
                sequence += 1;
                let task_id = task_id.unwrap_or_else(|| format!("{}-task-{sequence}", args[2]));
                if validate_id("task_id", &task_id).is_err() {
                    events.emit(
                        None,
                        SessionEventBody::InputRejected {
                            code: "invalid_task_id".into(),
                            message: "O identificador da tarefa não atende ao formato permitido."
                                .into(),
                        },
                    )?;
                    continue;
                }
                if let Some(context) = platform_context.as_ref()
                    && validate_platform_context(context).is_err()
                {
                    events.emit(
                        None,
                        SessionEventBody::InputRejected {
                            code: "invalid_platform_context".into(),
                            message: "O contexto da plataforma excede os limites ou contém identificadores inválidos.".into(),
                        },
                    )?;
                    continue;
                }
                if config.task_memory_mode == brain_runtime::config::TaskMemoryMode::HostEvents {
                    let platform_binding = platform_context
                        .as_ref()
                        .map(|context| (context.platform_id.as_str(), context.version.as_str()));
                    if store
                        .update_task_context(
                            &args[0],
                            &args[1],
                            &task_id,
                            text,
                            platform_binding,
                            privacy_for_config(&config),
                        )
                        .is_err()
                    {
                        events.emit(
                            None,
                            SessionEventBody::InputRejected {
                                code: "task_context_mismatch".into(),
                                message: "A tarefa precisa continuar com a mesma plataforma e versão de skills usadas no início.".into(),
                            },
                        )?;
                        continue;
                    }
                }
                let turn_id = format!("{}-turn-{sequence}", args[2]);
                active = Some(ActiveSessionTurn {
                    turn_id: turn_id.clone(),
                    task_id: task_id.clone(),
                    effort_level,
                    original_request: text.into(),
                    history: Vec::new(),
                    platform_context,
                    pending_question: None,
                    clarification_number: 0,
                    user_inputs: Vec::new(),
                });
                events.emit(
                    Some(&turn_id),
                    SessionEventBody::TurnStarted {
                        task_id: task_id.clone(),
                        effort_level,
                    },
                )?;

                let query_started = Instant::now();
                events.emit(
                    Some(&turn_id),
                    SessionEventBody::Progress {
                        phase: ProgressPhase::MemorySearch,
                        state: ProgressState::Started,
                        message: "Buscando memórias autorizadas para esta tarefa.".into(),
                        elapsed_ms: None,
                        item_count: None,
                        stage_id: None,
                        prompt_tokens: None,
                        completion_tokens: None,
                        total_tokens: None,
                        finish_reason: None,
                    },
                )?;
                let query_embedding = match embedder.encode(text) {
                    Ok(embedding) => embedding,
                    Err(_) => {
                        fail_session_turn(
                            &mut events,
                            &mut active,
                            &turn_id,
                            "memory_embedding_failed",
                            "Não consegui preparar a tarefa para a busca de memória.",
                        )?;
                        continue;
                    }
                };
                if let Some(turn) = active.as_mut() {
                    turn.user_inputs
                        .push((text.to_string(), query_embedding.clone()));
                }
                let hits = match store.recall_hybrid(
                    &args[0],
                    &args[1],
                    &query_embedding,
                    text,
                    effort_profile.memory_items,
                    recall_boundary(&config),
                ) {
                    Ok(hits) => hits,
                    Err(_) => {
                        fail_session_turn(
                            &mut events,
                            &mut active,
                            &turn_id,
                            "memory_search_failed",
                            "Não consegui concluir a busca de memória para esta tarefa.",
                        )?;
                        continue;
                    }
                };
                events.emit(
                    Some(&turn_id),
                    SessionEventBody::Progress {
                        phase: ProgressPhase::MemorySearch,
                        state: ProgressState::Completed,
                        message: "Busca de memória concluída.".into(),
                        elapsed_ms: Some(
                            query_started.elapsed().as_millis().min(u64::MAX as u128) as u64
                        ),
                        item_count: Some(hits.len()),
                        stage_id: None,
                        prompt_tokens: None,
                        completion_tokens: None,
                        total_tokens: None,
                        finish_reason: None,
                    },
                )?;
                let task_events = match load_task_events(
                    &store,
                    &config,
                    &args[0],
                    &args[1],
                    &task_id,
                    effort_profile.execution_events,
                ) {
                    Ok(events) => events,
                    Err(_) => {
                        fail_session_turn(
                            &mut events,
                            &mut active,
                            &turn_id,
                            "task_memory_read_failed",
                            "Não consegui recuperar o estado anterior desta tarefa.",
                        )?;
                        continue;
                    }
                };
                let task_context = match store.task_context(
                    &args[0],
                    &args[1],
                    &task_id,
                    recall_boundary(&config),
                ) {
                    Ok(context) => context,
                    Err(_) => {
                        fail_session_turn(
                            &mut events,
                            &mut active,
                            &turn_id,
                            "task_memory_read_failed",
                            "Não consegui recuperar o objetivo anterior desta tarefa.",
                        )?;
                        continue;
                    }
                };
                let messages = messages_for_session_turn(SessionTurnContext {
                    provider: client.provider(),
                    model_id: client.model_id(),
                    developer: client.developer(),
                    hits: &hits,
                    history: &[],
                    question: text,
                    task_id: &task_id,
                    task_events: &task_events,
                    task_context: task_context.as_ref(),
                    platform_context: active
                        .as_ref()
                        .and_then(|turn| turn.platform_context.as_ref()),
                    effort_level,
                });
                let output = match complete_session_turn(
                    &client,
                    &messages,
                    effort_level,
                    &mut events,
                    &turn_id,
                ) {
                    Ok(output) => output,
                    Err(error) => {
                        let (code, message) = classify_model_failure(&error);
                        active = None;
                        events.emit(
                            Some(&turn_id),
                            SessionEventBody::TurnFailed { code, message },
                        )?;
                        continue;
                    }
                };
                finish_or_pause_turn(
                    output,
                    TurnCompletionContext {
                        active: &mut active,
                        clarification_gate: &mut clarification_gate,
                        events: &mut events,
                        environment_id: &args[0],
                        owner_id: &args[1],
                        store: &mut store,
                        config: &config,
                    },
                )?;
            }
            SessionInput::HostExecutionEvent { event } => {
                let turn_id = active
                    .as_ref()
                    .filter(|turn| turn.task_id == event.task_id)
                    .map(|turn| turn.turn_id.clone());
                if config.task_memory_mode != brain_runtime::config::TaskMemoryMode::HostEvents {
                    events.emit(
                        turn_id.as_deref(),
                        SessionEventBody::InputRejected {
                            code: "task_memory_disabled".into(),
                            message: "O registro de execução está desativado neste ambiente."
                                .into(),
                        },
                    )?;
                    continue;
                }
                let privacy = match config.privacy_mode {
                    PrivacyMode::LocalOnly => MemoryPrivacy::LocalOnly,
                    PrivacyMode::RemoteAllowed => MemoryPrivacy::RemoteAllowed,
                };
                let duplicate = match store.record_execution_event(
                    &args[0],
                    &args[1],
                    ExecutionSource::Host,
                    &event,
                    privacy,
                ) {
                    Ok(duplicate) => !duplicate,
                    Err(_) => {
                        events.emit(
                            turn_id.as_deref(),
                            SessionEventBody::InputRejected {
                                code: "invalid_execution_event".into(),
                                message: "O evento de execução não atende ao contrato ou conflita com um evento já registrado.".into(),
                            },
                        )?;
                        continue;
                    }
                };
                events.emit(
                    turn_id.as_deref(),
                    SessionEventBody::ExecutionEventStored {
                        event_id: event.event_id,
                        task_id: event.task_id,
                        action_id: event.action_id,
                        state: event.state,
                        duplicate,
                    },
                )?;
            }
            SessionInput::ClarificationResponse { question_id, text } => {
                let Some(turn) = active.as_mut() else {
                    emit_gate_rejection(&mut events, None, GateError::NoQuestionPending)?;
                    continue;
                };
                let turn_id = turn.turn_id.clone();
                let task_id = turn.task_id.clone();
                if !clarification_gate.is_waiting() {
                    emit_gate_rejection(&mut events, Some(&turn_id), GateError::NoQuestionPending)?;
                    continue;
                }
                if let Err(error) = clarification_gate.answer(&question_id) {
                    emit_gate_rejection(&mut events, Some(&turn_id), error)?;
                    continue;
                }
                let text = text.trim();
                if text.is_empty() {
                    clarification_gate.request(question_id.clone())?;
                    events.emit(
                        Some(&turn_id),
                        SessionEventBody::InputRejected {
                            code: "empty_clarification".into(),
                            message:
                                "A resposta não pode estar vazia; a pergunta continua pendente."
                                    .into(),
                        },
                    )?;
                    continue;
                }
                if text.chars().count() > MAX_CLARIFICATION_RESPONSE_CHARS {
                    clarification_gate.request(question_id.clone())?;
                    events.emit(
                        Some(&turn_id),
                        SessionEventBody::InputRejected {
                            code: "clarification_too_long".into(),
                            message: format!("A resposta ultrapassa o limite de {MAX_CLARIFICATION_RESPONSE_CHARS} caracteres; a pergunta continua pendente."),
                        },
                    )?;
                    continue;
                }
                let answered_question = turn.pending_question.take().unwrap_or_default();
                let answer_embedding = match embedder.encode(text) {
                    Ok(embedding) => embedding,
                    Err(_) => {
                        clarification_gate.request(question_id.clone())?;
                        turn.pending_question = Some(answered_question);
                        events.emit(
                            Some(&turn_id),
                            SessionEventBody::InputRejected {
                                code: "clarification_embedding_failed".into(),
                                message: "Não consegui preparar essa resposta para a memória; a pergunta continua pendente.".into(),
                            },
                        )?;
                        continue;
                    }
                };
                turn.user_inputs.push((text.to_string(), answer_embedding));
                events.emit(
                    Some(&turn_id),
                    SessionEventBody::ClarificationAnswered { question_id },
                )?;
                turn.history.push(ChatMessage {
                    role: "assistant".into(),
                    content: answered_question.clone(),
                });
                turn.history.push(ChatMessage {
                    role: "user".into(),
                    content: text.into(),
                });
                let retrieval_query = format!(
                    "Original task: {}. Clarification asked: {}. User answer: {}",
                    turn.original_request, answered_question, text
                );
                let query_started = Instant::now();
                events.emit(
                    Some(&turn_id),
                    SessionEventBody::Progress {
                        phase: ProgressPhase::MemorySearch,
                        state: ProgressState::Started,
                        message: "Atualizando as memórias relevantes com a resposta recebida."
                            .into(),
                        elapsed_ms: None,
                        item_count: None,
                        stage_id: None,
                        prompt_tokens: None,
                        completion_tokens: None,
                        total_tokens: None,
                        finish_reason: None,
                    },
                )?;
                let query_embedding = match embedder.encode(&retrieval_query) {
                    Ok(embedding) => embedding,
                    Err(_) => {
                        fail_session_turn(
                            &mut events,
                            &mut active,
                            &turn_id,
                            "memory_embedding_failed",
                            "Não consegui atualizar a busca de memória com a resposta recebida.",
                        )?;
                        continue;
                    }
                };
                let hits = match store.recall_hybrid(
                    &args[0],
                    &args[1],
                    &query_embedding,
                    &retrieval_query,
                    6,
                    recall_boundary(&config),
                ) {
                    Ok(hits) => hits,
                    Err(_) => {
                        fail_session_turn(
                            &mut events,
                            &mut active,
                            &turn_id,
                            "memory_search_failed",
                            "Não consegui atualizar a busca de memória com a resposta recebida.",
                        )?;
                        continue;
                    }
                };
                events.emit(
                    Some(&turn_id),
                    SessionEventBody::Progress {
                        phase: ProgressPhase::MemorySearch,
                        state: ProgressState::Completed,
                        message: "Busca de memória atualizada.".into(),
                        elapsed_ms: Some(
                            query_started.elapsed().as_millis().min(u64::MAX as u128) as u64
                        ),
                        item_count: Some(hits.len()),
                        stage_id: None,
                        prompt_tokens: None,
                        completion_tokens: None,
                        total_tokens: None,
                        finish_reason: None,
                    },
                )?;
                let continuation = format!(
                    "Continue the same task using the user's clarification. Original request: {}",
                    turn.original_request
                );
                let effort_profile = turn.effort_level.profile();
                let task_events = match load_task_events(
                    &store,
                    &config,
                    &args[0],
                    &args[1],
                    &task_id,
                    effort_profile.execution_events,
                ) {
                    Ok(events) => events,
                    Err(_) => {
                        fail_session_turn(
                            &mut events,
                            &mut active,
                            &turn_id,
                            "task_memory_read_failed",
                            "Não consegui recuperar o estado anterior desta tarefa.",
                        )?;
                        continue;
                    }
                };
                let task_context = match store.task_context(
                    &args[0],
                    &args[1],
                    &task_id,
                    recall_boundary(&config),
                ) {
                    Ok(context) => context,
                    Err(_) => {
                        fail_session_turn(
                            &mut events,
                            &mut active,
                            &turn_id,
                            "task_memory_read_failed",
                            "Não consegui recuperar o objetivo anterior desta tarefa.",
                        )?;
                        continue;
                    }
                };
                let messages = messages_for_session_turn(SessionTurnContext {
                    provider: client.provider(),
                    model_id: client.model_id(),
                    developer: client.developer(),
                    hits: &hits,
                    history: &turn.history,
                    question: &continuation,
                    task_id: &task_id,
                    task_events: &task_events,
                    task_context: task_context.as_ref(),
                    platform_context: turn.platform_context.as_ref(),
                    effort_level: turn.effort_level,
                });
                let output = match complete_session_turn(
                    &client,
                    &messages,
                    turn.effort_level,
                    &mut events,
                    &turn_id,
                ) {
                    Ok(output) => output,
                    Err(error) => {
                        let (code, message) = classify_model_failure(&error);
                        active = None;
                        events.emit(
                            Some(&turn_id),
                            SessionEventBody::TurnFailed { code, message },
                        )?;
                        continue;
                    }
                };
                finish_or_pause_turn(
                    output,
                    TurnCompletionContext {
                        active: &mut active,
                        clarification_gate: &mut clarification_gate,
                        events: &mut events,
                        environment_id: &args[0],
                        owner_id: &args[1],
                        store: &mut store,
                        config: &config,
                    },
                )?;
            }
            SessionInput::CancelQuestion { question_id } => {
                let Some(turn) = active.as_mut() else {
                    emit_gate_rejection(&mut events, None, GateError::NoQuestionPending)?;
                    continue;
                };
                if let Err(error) = clarification_gate.cancel(&question_id) {
                    emit_gate_rejection(&mut events, Some(&turn.turn_id), error)?;
                    continue;
                }
                let turn_id = turn.turn_id.clone();
                turn.pending_question = None;
                active = None;
                events.emit(
                    Some(&turn_id),
                    SessionEventBody::QuestionCancelled { question_id },
                )?;
                events.emit(Some(&turn_id), SessionEventBody::TurnCancelled)?;
            }
        }
    }

    if let Some(turn) = active.take()
        && let Some(question_id) = turn.pending_question
    {
        let _ = clarification_gate.cancel(&question_id);
        events.emit(
            Some(&turn.turn_id),
            SessionEventBody::QuestionCancelled { question_id },
        )?;
        events.emit(Some(&turn.turn_id), SessionEventBody::TurnCancelled)?;
    }
    events.emit(None, SessionEventBody::SessionEnded)?;
    Ok(())
}

fn emit_gate_rejection<W: io::Write>(
    events: &mut SessionEvents<W>,
    turn_id: Option<&str>,
    error: GateError,
) -> Result<()> {
    let (code, message) = match error {
        GateError::AlreadyWaiting => (
            "question_already_pending",
            "Já existe uma pergunta aguardando resposta.",
        ),
        GateError::NoQuestionPending => (
            "no_question_pending",
            "Não há pergunta pendente nesta sessão.",
        ),
        GateError::QuestionIdMismatch => (
            "question_id_mismatch",
            "A resposta precisa apontar para o ID da pergunta atualmente pendente.",
        ),
    };
    events.emit(
        turn_id,
        SessionEventBody::InputRejected {
            code: code.into(),
            message: message.into(),
        },
    )
}

fn fail_session_turn<W: io::Write>(
    events: &mut SessionEvents<W>,
    active: &mut Option<ActiveSessionTurn>,
    turn_id: &str,
    code: &str,
    message: &str,
) -> Result<()> {
    *active = None;
    events.emit(
        Some(turn_id),
        SessionEventBody::TurnFailed {
            code: code.into(),
            message: message.into(),
        },
    )
}

fn complete_session_turn<W: io::Write>(
    client: &ModelClient,
    messages: &[ChatMessage],
    effort_level: EffortLevel,
    events: &mut SessionEvents<W>,
    turn_id: &str,
) -> Result<ModelTurnOutput> {
    complete_session_turn_with(
        messages,
        effort_level,
        events,
        turn_id,
        |messages, max_tokens| client.complete(messages, max_tokens),
    )
}

fn classify_model_failure(error: &anyhow::Error) -> (String, String) {
    let detail = error.chain().map(ToString::to_string).collect::<Vec<_>>();
    if detail.iter().any(|part| {
        part.contains("agent stage did not return the required JSON report")
            || part.contains("agent stage returned an unsupported report status")
            || part.contains("agent stage report contains")
            || part.contains("agent stage report exceeded")
            || part.contains("model response was truncated by the provider")
    }) {
        return (
            "agent_stage_invalid".into(),
            "Uma etapa do agente retornou um relatório inválido ou truncado; a síntese foi bloqueada. A sessão continua disponível para uma nova mensagem.".into(),
        );
    }
    (
        "model_unavailable".into(),
        "O modelo não concluiu esta etapa. A sessão continua disponível para uma nova mensagem."
            .into(),
    )
}

fn complete_session_turn_with<W, F>(
    messages: &[ChatMessage],
    effort_level: EffortLevel,
    events: &mut SessionEvents<W>,
    turn_id: &str,
    mut complete: F,
) -> Result<ModelTurnOutput>
where
    W: io::Write,
    F: FnMut(&[ChatMessage], u32) -> Result<brain_runtime::provider::ModelReply>,
{
    let profile = effort_level.profile();
    if profile.stages.is_empty() {
        let reply = complete_model_request(
            || complete(messages, profile.max_output_tokens),
            events,
            turn_id,
            None,
        )?;
        ensure_reply_not_truncated(&reply)?;
        return Ok(parse_model_turn_output(&reply.content));
    }

    let mut reports = Vec::with_capacity(profile.stages.len().saturating_sub(1));
    for stage in profile.stages {
        let stage_messages = messages_for_agent_stage(messages, &reports, stage);
        let reply = complete_model_request(
            || complete(&stage_messages, stage.max_output_tokens),
            events,
            turn_id,
            Some(stage),
        )?;
        if stage.id == "synthesizer" {
            ensure_reply_not_truncated(&reply)?;
            return Ok(parse_model_turn_output(&reply.content));
        }
        let report = validate_agent_stage_report(&reply)?;
        reports.push(serde_json::json!({
            "stage_id": stage.id,
            "report": report,
        }));
    }
    bail!("configured effort stages did not include a synthesizer")
}

#[derive(Debug, Serialize)]
struct AgentStageReport {
    status: String,
    findings: Vec<String>,
    evidence: Vec<String>,
    unknowns: Vec<String>,
    checks: Vec<String>,
}

fn validate_agent_stage_report(
    reply: &brain_runtime::provider::ModelReply,
) -> Result<AgentStageReport> {
    ensure_reply_not_truncated(reply)?;
    let value = serde_json::from_str::<serde_json::Value>(strip_agent_json_fence(&reply.content))
        .context("agent stage did not return the required JSON report")?;
    let object = value
        .as_object()
        .context("agent stage report must be a JSON object")?;
    ensure!(
        object.keys().all(|key| matches!(
            key.as_str(),
            "status" | "findings" | "evidence" | "unknowns" | "checks"
        )),
        "agent stage report contains an unrecognized field"
    );
    let status = object
        .get("status")
        .and_then(serde_json::Value::as_str)
        .context("agent stage report status must be a string")?
        .to_string();
    ensure!(
        matches!(status.as_str(), "complete" | "uncertain" | "blocked"),
        "agent stage returned an unsupported report status"
    );
    let findings = parse_bounded_report_items(object, "findings", 5)?;
    let evidence = parse_bounded_report_items(object, "evidence", 5)?;
    let unknowns = parse_bounded_report_items(object, "unknowns", 4)?;
    let checks = parse_bounded_report_items(object, "checks", 4)?;
    Ok(AgentStageReport {
        status,
        findings,
        evidence,
        unknowns,
        checks,
    })
}

fn parse_bounded_report_items(
    object: &serde_json::Map<String, serde_json::Value>,
    field: &str,
    limit: usize,
) -> Result<Vec<String>> {
    let Some(value) = object.get(field) else {
        return Ok(Vec::new());
    };
    let values = value
        .as_array()
        .with_context(|| format!("agent stage report field '{field}' must be an array"))?;
    ensure!(
        values.len() <= limit,
        "agent stage report exceeded its item limit"
    );
    let items = values
        .iter()
        .map(|item| match item {
            serde_json::Value::String(text) => Ok(text.clone()),
            serde_json::Value::Null => bail!("agent stage report contains a null item"),
            other => Ok(other.to_string()),
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        items
            .iter()
            .all(|item| !item.trim().is_empty() && item.chars().count() <= 400),
        "agent stage report contains an empty or oversized item"
    );
    Ok(items)
}

fn strip_agent_json_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    let Some(after_open) = trimmed.strip_prefix("```") else {
        return trimmed;
    };
    let Some((language, body)) = after_open.split_once('\n') else {
        return trimmed;
    };
    if !language.trim().is_empty() && !language.trim().eq_ignore_ascii_case("json") {
        return trimmed;
    }
    body.trim()
        .strip_suffix("```")
        .map(str::trim)
        .unwrap_or(trimmed)
}

fn ensure_reply_not_truncated(reply: &brain_runtime::provider::ModelReply) -> Result<()> {
    ensure!(
        !reply
            .finish_reason
            .as_deref()
            .is_some_and(is_truncation_finish_reason),
        "model response was truncated by the provider"
    );
    Ok(())
}

fn is_truncation_finish_reason(reason: &str) -> bool {
    matches!(
        reason.to_ascii_lowercase().as_str(),
        "length" | "max_tokens" | "max_tokens_reached"
    )
}

fn messages_for_agent_stage(
    original: &[ChatMessage],
    reports: &[serde_json::Value],
    stage: &AgentStage,
) -> Vec<ChatMessage> {
    let mut messages = original.to_vec();
    if let Some(system) = messages.iter_mut().find(|message| message.role == "system") {
        if stage.id != "synthesizer" {
            system.content = system
                .content
                .replace(brain_runtime::skills::SESSION_OUTPUT_POLICY, "");
        }
        system.content.push_str("\n\nAgent stage role: ");
        system.content.push_str(stage.id);
        system.content.push_str(". Stage instructions: ");
        system.content.push_str(stage.instructions);
        system.content.push_str("\nEffort calibration skill: ");
        system
            .content
            .push_str(brain_runtime::skills::EFFORT_CALIBRATION_POLICY);
        system.content.push_str(" These role-separated calls use the same configured backend model and are not independent model experts.");
        if stage.id != "synthesizer" {
            system.content.push_str(" This is an internal agent report, not the public session response. Do not use the public answer, clarification, or plan envelope and do not address the user. Return only the exact intermediate JSON schema in the user-stage contract.");
        }
    }
    let stage_input = if stage.id == "synthesizer" {
        serde_json::json!({
            "stage_id": stage.id,
            "prior_agent_reports": reports,
            "final_output_contract": "Return a JSON object accepted by the session contract: answer, clarification, or plan. Use only claims supported by the original request, platform context, memory, host evidence, or explicit report evidence."
        })
    } else {
        serde_json::json!({
            "stage_id": stage.id,
            "prior_agent_reports": reports,
            "intermediate_output_contract": "Return exactly this JSON shape: {\"status\":\"complete|uncertain|blocked\",\"findings\":[],\"evidence\":[],\"unknowns\":[],\"checks\":[]}. Use at most 5 findings, 5 evidence items, 4 unknowns, and 4 checks; keep each item under 400 characters. Use [] when empty. No Markdown fence, prose, or extra keys."
        })
    };
    let encoded = stage_input.to_string();
    if let Some(current_user) = messages.last_mut().filter(|message| message.role == "user") {
        current_user
            .content
            .push_str("\n\nCurrent agent stage and report bundle:\n");
        current_user.content.push_str(&encoded);
    } else {
        messages.push(ChatMessage {
            role: "user".into(),
            content: encoded,
        });
    }
    messages
}

fn complete_model_request<W: io::Write>(
    complete: impl FnOnce() -> Result<brain_runtime::provider::ModelReply>,
    events: &mut SessionEvents<W>,
    turn_id: &str,
    stage: Option<&AgentStage>,
) -> Result<brain_runtime::provider::ModelReply> {
    let started = Instant::now();
    events.emit(
        Some(turn_id),
        SessionEventBody::Progress {
            phase: ProgressPhase::ModelResponse,
            state: ProgressState::Started,
            message: stage.map_or_else(
                || "O modelo está trabalhando nesta etapa.".into(),
                |stage| format!("Agente {} trabalhando nesta etapa.", stage.label),
            ),
            elapsed_ms: None,
            item_count: None,
            stage_id: stage.map(|stage| stage.id.to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            total_tokens: None,
            finish_reason: None,
        },
    )?;
    let reply = complete()?;
    events.emit(
        Some(turn_id),
        SessionEventBody::Progress {
            phase: ProgressPhase::ModelResponse,
            state: ProgressState::Completed,
            message: stage.map_or_else(
                || "O modelo concluiu esta etapa.".into(),
                |stage| format!("Agente {} concluiu esta etapa.", stage.label),
            ),
            elapsed_ms: Some(started.elapsed().as_millis().min(u64::MAX as u128) as u64),
            item_count: None,
            stage_id: stage.map(|stage| stage.id.to_string()),
            prompt_tokens: reply.prompt_tokens,
            completion_tokens: reply.completion_tokens,
            total_tokens: reply.total_tokens,
            finish_reason: reply.finish_reason.clone(),
        },
    )?;
    Ok(reply)
}

fn finish_or_pause_turn<W: io::Write>(
    output: ModelTurnOutput,
    context: TurnCompletionContext<'_, W>,
) -> Result<()> {
    let TurnCompletionContext {
        active,
        clarification_gate,
        events,
        environment_id,
        owner_id,
        store,
        config,
    } = context;
    let Some(turn) = active.as_mut() else {
        bail!("model result arrived without an active turn")
    };
    match output {
        ModelTurnOutput::Clarification { question, choices } => {
            if turn.clarification_number >= MAX_SESSION_CLARIFICATIONS {
                let turn_id = turn.turn_id.clone();
                *active = None;
                events.emit(
                    Some(&turn_id),
                    SessionEventBody::TurnFailed {
                        code: "clarification_limit".into(),
                        message: format!(
                            "A tarefa atingiu o limite de {MAX_SESSION_CLARIFICATIONS} perguntas de esclarecimento."
                        ),
                    },
                )?;
                return Ok(());
            }
            turn.clarification_number += 1;
            let question_id = format!("{}-question-{}", turn.turn_id, turn.clarification_number);
            clarification_gate.request(question_id.clone())?;
            turn.pending_question = Some(question.clone());
            events.emit(
                Some(&turn.turn_id),
                SessionEventBody::ClarificationRequested {
                    question_id,
                    question,
                    choices,
                },
            )?;
        }
        ModelTurnOutput::Plan {
            summary,
            steps,
            assumptions,
        } => {
            let turn_id = turn.turn_id.clone();
            if config.task_memory_mode == brain_runtime::config::TaskMemoryMode::HostEvents
                && record_loran_plan(
                    store,
                    environment_id,
                    owner_id,
                    &turn.task_id,
                    &turn_id,
                    &steps,
                    config,
                )
                .is_err()
            {
                *active = None;
                events.emit(
                    Some(&turn_id),
                    SessionEventBody::TurnFailed {
                        code: "plan_persistence_failed".into(),
                        message: "O plano foi gerado, mas não consegui salvar a continuidade desta tarefa.".into(),
                    },
                )?;
                return Ok(());
            }
            events.emit(
                Some(&turn_id),
                SessionEventBody::PlanProposed {
                    task_id: turn.task_id.clone(),
                    summary,
                    steps,
                    assumptions,
                },
            )?;
            events.emit(
                Some(&turn_id),
                SessionEventBody::TaskWaitingForHost {
                    task_id: turn.task_id.clone(),
                },
            )?;
            events.emit(Some(&turn_id), SessionEventBody::TurnCompleted)?;
            *active = None;
        }
        ModelTurnOutput::Answer { text } => {
            events.emit(
                Some(&turn.turn_id),
                SessionEventBody::AssistantMessage { text },
            )?;
            if config.chat_memory_mode == ChatMemoryMode::UserEpisodes {
                let privacy = match config.privacy_mode {
                    PrivacyMode::LocalOnly => MemoryPrivacy::LocalOnly,
                    PrivacyMode::RemoteAllowed => MemoryPrivacy::RemoteAllowed,
                };
                events.emit(
                    Some(&turn.turn_id),
                    SessionEventBody::Progress {
                        phase: ProgressPhase::MemorySave,
                        state: ProgressState::Started,
                        message: "Salvando as falas desta tarefa na memória pessoal.".into(),
                        elapsed_ms: None,
                        item_count: None,
                        stage_id: None,
                        prompt_tokens: None,
                        completion_tokens: None,
                        total_tokens: None,
                        finish_reason: None,
                    },
                )?;
                let save_started = Instant::now();
                let mut saved = 0;
                let mut save_failed = false;
                for (user_input, embedding) in &turn.user_inputs {
                    if store_user_episode(
                        store,
                        environment_id,
                        owner_id,
                        user_input,
                        embedding,
                        privacy,
                    )
                    .is_err()
                    {
                        save_failed = true;
                        break;
                    }
                    saved += 1;
                }
                events.emit(
                    Some(&turn.turn_id),
                    SessionEventBody::Progress {
                        phase: ProgressPhase::MemorySave,
                        state: if save_failed {
                            ProgressState::Failed
                        } else {
                            ProgressState::Completed
                        },
                        message: if save_failed {
                            format!("A resposta foi concluída, mas só {saved} de {} falas foram salvas na memória pessoal.", turn.user_inputs.len())
                        } else {
                            "As falas foram salvas na memória pessoal.".into()
                        },
                        elapsed_ms: Some(
                            save_started.elapsed().as_millis().min(u64::MAX as u128) as u64
                        ),
                        item_count: Some(saved),
                        stage_id: None,
                        prompt_tokens: None,
                        completion_tokens: None,
                        total_tokens: None,
                        finish_reason: None,
                    },
                )?;
            }
            events.emit(Some(&turn.turn_id), SessionEventBody::TurnCompleted)?;
            *active = None;
        }
    }
    Ok(())
}

fn record_loran_plan(
    store: &mut MemoryStore,
    environment_id: &str,
    owner_id: &str,
    task_id: &str,
    turn_id: &str,
    steps: &[brain_runtime::session::PlanStep],
    config: &RuntimeConfig,
) -> Result<()> {
    let privacy = match config.privacy_mode {
        PrivacyMode::LocalOnly => MemoryPrivacy::LocalOnly,
        PrivacyMode::RemoteAllowed => MemoryPrivacy::RemoteAllowed,
    };
    for step in steps {
        let source_sequence = store.next_execution_sequence(
            environment_id,
            owner_id,
            ExecutionSource::Loran,
            task_id,
            &step.action_id,
        )?;
        let digest = Sha256::digest(
            format!("{task_id}:{turn_id}:{}:{source_sequence}", step.action_id).as_bytes(),
        );
        let event_id = digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        store.record_execution_event(
            environment_id,
            owner_id,
            ExecutionSource::Loran,
            &ExecutionEventInput {
                event_id,
                task_id: task_id.to_string(),
                action_id: step.action_id.clone(),
                source_sequence,
                state: ExecutionState::Planned,
                summary: format!("{} Verification: {}", step.description, step.verification),
                evidence_ref: None,
                importance: 0.7,
            },
            privacy,
        )?;
    }
    Ok(())
}

fn messages_for_session_turn(context: SessionTurnContext<'_>) -> Vec<ChatMessage> {
    let SessionTurnContext {
        provider,
        model_id,
        developer,
        hits,
        history,
        question,
        task_id,
        task_events,
        task_context,
        platform_context,
        effort_level,
    } = context;
    let mut messages = messages_for_turn(provider, model_id, developer, hits, history, question);
    messages[0]
        .content
        .push_str(brain_runtime::skills::SESSION_OUTPUT_POLICY);
    messages[0].content.push_str("\nEffort policy: ");
    messages[0]
        .content
        .push_str(effort_level.profile().guidance);
    let Some(current_input) = messages.last_mut() else {
        return messages;
    };
    let mut current_input_json = serde_json::from_str::<serde_json::Value>(&current_input.content)
        .unwrap_or_else(|_| serde_json::json!({"question": question}));
    current_input_json["task_id"] = serde_json::json!(task_id);
    current_input_json["task_execution_evidence"] =
        serde_json::to_value(task_events).unwrap_or_else(|_| serde_json::Value::Array(Vec::new()));
    current_input_json["task_context"] =
        serde_json::to_value(task_context).unwrap_or(serde_json::Value::Null);
    current_input_json["platform_context"] =
        serde_json::to_value(platform_context).unwrap_or(serde_json::Value::Null);
    current_input_json["effort_level"] = serde_json::json!(effort_level.as_str());
    current_input.content = current_input_json.to_string();
    messages
}

fn load_task_events(
    store: &MemoryStore,
    config: &RuntimeConfig,
    environment_id: &str,
    owner_id: &str,
    task_id: &str,
    limit: usize,
) -> Result<Vec<ExecutionEventRecord>> {
    if config.task_memory_mode != brain_runtime::config::TaskMemoryMode::HostEvents {
        return Ok(Vec::new());
    }
    store.recent_execution_events(
        environment_id,
        owner_id,
        Some(task_id),
        super::recall_boundary(config),
        limit,
    )
}

fn privacy_for_config(config: &RuntimeConfig) -> MemoryPrivacy {
    match config.privacy_mode {
        PrivacyMode::LocalOnly => MemoryPrivacy::LocalOnly,
        PrivacyMode::RemoteAllowed => MemoryPrivacy::RemoteAllowed,
    }
}

fn validate_platform_context(context: &PlatformContext) -> Result<()> {
    validate_id("platform_id", &context.platform_id)?;
    ensure!(
        !context.version.trim().is_empty()
            && context.version.len() <= 64
            && !context.version.chars().any(char::is_control),
        "platform context version must be 1..64 bytes without control characters"
    );
    ensure!(
        context.instructions.len() <= 8_000
            && !context
                .instructions
                .chars()
                .any(|character| character == '\0'),
        "platform instructions exceed the allowed size"
    );
    ensure!(
        context.skills.len() <= 16,
        "platform context has too many skills"
    );
    let mut total_bytes = context.instructions.len();
    for skill in &context.skills {
        validate_id("platform skill id", &skill.id)?;
        ensure!(
            !skill.name.trim().is_empty()
                && skill.name.chars().count() <= 100
                && !skill.name.chars().any(char::is_control),
            "platform skill name is invalid"
        );
        ensure!(
            !skill.instructions.trim().is_empty() && skill.instructions.len() <= 4_000,
            "platform skill instructions must be 1..4000 bytes"
        );
        total_bytes = total_bytes
            .saturating_add(skill.id.len())
            .saturating_add(skill.name.len())
            .saturating_add(skill.instructions.len());
    }
    ensure!(
        total_bytes <= 16_000,
        "platform context exceeds 16000 bytes"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_runtime::events::PlatformSkill;
    use brain_runtime::events::ProgressState;
    use brain_runtime::memory::{ExecutionState, TaskContextRecord};
    use brain_runtime::provider::ModelReply;
    use brain_runtime::session::PlanStep;

    fn mock_reply(content: &str, finish_reason: Option<&str>) -> ModelReply {
        ModelReply {
            model_id: "mock-backend".into(),
            content: content.into(),
            prompt_tokens: Some(10),
            completion_tokens: Some(12),
            total_tokens: Some(22),
            finish_reason: finish_reason.map(str::to_string),
        }
    }

    const VALID_STAGE_REPORT: &str = r#"{"status":"complete","findings":["grounded finding"],"evidence":["request"],"unknowns":[],"checks":["verify result"]}"#;

    #[test]
    fn max_effort_runs_five_bounded_stages_and_reports_usage() -> Result<()> {
        let messages = vec![
            ChatMessage {
                role: "system".into(),
                content: "Core policy.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Solve a multi-part task.".into(),
            },
        ];
        let mut events = SessionEvents::new(Vec::new(), "session-test".into());
        let mut caps = Vec::new();
        let output = complete_session_turn_with(
            &messages,
            EffortLevel::Max,
            &mut events,
            "session-test-turn-max",
            |stage_messages, cap| {
                caps.push(cap);
                let system = &stage_messages[0].content;
                if system.contains("Agent stage role: synthesizer") {
                    Ok(mock_reply(
                        r#"{"type":"answer","text":"verified answer"}"#,
                        Some("stop"),
                    ))
                } else {
                    Ok(mock_reply(VALID_STAGE_REPORT, Some("stop")))
                }
            },
        )?;
        assert_eq!(
            output,
            ModelTurnOutput::Answer {
                text: "verified answer".into()
            }
        );
        assert_eq!(caps, [768, 1024, 1024, 1024, 1024]);
        assert_eq!(caps.iter().sum::<u32>(), 4864);
        assert!(caps.iter().sum::<u32>() >= 4 * EffortLevel::Medium.profile().max_output_tokens);

        let output = String::from_utf8(events.sink.into_inner()).expect("event stream is UTF-8");
        let records = output
            .lines()
            .map(serde_json::from_str::<SessionEvent>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let completed = records
            .iter()
            .filter_map(|event| match &event.body {
                SessionEventBody::Progress {
                    state: ProgressState::Completed,
                    stage_id: Some(stage_id),
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    finish_reason,
                    ..
                } => Some((
                    stage_id.as_str(),
                    *prompt_tokens,
                    *completion_tokens,
                    *total_tokens,
                    finish_reason.as_deref(),
                )),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(completed.len(), 5);
        assert_eq!(completed[0].0, "planner");
        assert_eq!(completed[4].0, "synthesizer");
        assert_eq!(completed[0].1, Some(10));
        assert_eq!(completed[0].2, Some(12));
        assert_eq!(completed[0].3, Some(22));
        assert_eq!(completed[0].4, Some("stop"));
        Ok(())
    }

    #[test]
    fn malformed_intermediate_agent_report_stops_before_synthesis() {
        let messages = vec![
            ChatMessage {
                role: "system".into(),
                content: "Core policy.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Solve a task.".into(),
            },
        ];
        let mut events = SessionEvents::new(Vec::new(), "session-test".into());
        let mut calls = 0;
        let result = complete_session_turn_with(
            &messages,
            EffortLevel::High,
            &mut events,
            "session-test-turn-invalid",
            |_, _| {
                calls += 1;
                Ok(mock_reply("not JSON", Some("stop")))
            },
        );
        assert!(result.is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn provider_truncation_is_not_accepted_as_a_completed_stage() {
        let result = validate_agent_stage_report(&mock_reply(VALID_STAGE_REPORT, Some("length")));
        assert!(result.is_err());
    }

    #[test]
    fn a_single_json_fence_is_normalized_before_schema_validation() -> Result<()> {
        let fenced = format!("```json\n{VALID_STAGE_REPORT}\n```");
        let report = validate_agent_stage_report(&mock_reply(&fenced, Some("stop")))?;
        assert_eq!(report.status, "complete");
        Ok(())
    }

    #[test]
    fn agent_report_accepts_omitted_empty_lists() -> Result<()> {
        let report = validate_agent_stage_report(&mock_reply(
            r#"{"status":"uncertain","findings":["needs evidence"]}"#,
            Some("stop"),
        ))?;
        assert_eq!(report.status, "uncertain");
        assert_eq!(report.findings, ["needs evidence"]);
        assert!(report.evidence.is_empty());
        Ok(())
    }

    #[test]
    fn agent_report_normalizes_json_values_inside_bounded_item_lists() -> Result<()> {
        let report = validate_agent_stage_report(&mock_reply(
            r#"{"status":"complete","findings":[{"claim":"check budget"}],"checks":[2]}"#,
            Some("stop"),
        ))?;
        assert_eq!(report.findings, [r#"{"claim":"check budget"}"#]);
        assert_eq!(report.checks, ["2"]);
        Ok(())
    }

    #[test]
    fn agent_report_rejects_unrecognized_fields() {
        let result = validate_agent_stage_report(&mock_reply(
            r#"{"status":"complete","confidence":0.9}"#,
            Some("stop"),
        ));
        assert!(result.is_err());
    }

    #[test]
    fn agent_report_rejects_null_items_and_non_array_fields() {
        assert!(
            validate_agent_stage_report(&mock_reply(
                r#"{"status":"complete","findings":[null]}"#,
                Some("stop"),
            ))
            .is_err()
        );
        assert!(
            validate_agent_stage_report(&mock_reply(
                r#"{"status":"complete","findings":"one finding"}"#,
                Some("stop"),
            ))
            .is_err()
        );
    }

    #[test]
    fn agent_report_rejects_unbounded_lists_and_items() {
        let too_many = serde_json::json!({
            "status": "complete",
            "findings": ["one", "two", "three", "four", "five", "six"]
        })
        .to_string();
        assert!(validate_agent_stage_report(&mock_reply(&too_many, Some("stop"))).is_err());

        let too_long = serde_json::json!({
            "status": "complete",
            "findings": ["x".repeat(401)]
        })
        .to_string();
        assert!(validate_agent_stage_report(&mock_reply(&too_long, Some("stop"))).is_err());
    }

    #[test]
    fn internal_agent_calls_override_the_public_session_envelope() {
        let original = vec![
            ChatMessage {
                role: "system".into(),
                content: format!("Core. {}", brain_runtime::skills::SESSION_OUTPUT_POLICY),
            },
            ChatMessage {
                role: "user".into(),
                content: "Task.".into(),
            },
        ];
        let planner =
            messages_for_agent_stage(&original, &[], &EffortLevel::High.profile().stages[0]);
        assert!(
            !planner[0]
                .content
                .contains(brain_runtime::skills::SESSION_OUTPUT_POLICY)
        );
        assert!(planner[0].content.contains("internal agent report"));

        let max_stages = EffortLevel::Max.profile().stages;
        let synthesizer = messages_for_agent_stage(&original, &[], &max_stages[4]);
        assert!(
            synthesizer[0]
                .content
                .contains(brain_runtime::skills::SESSION_OUTPUT_POLICY)
        );
    }

    #[test]
    fn invalid_agent_report_gets_a_safe_distinct_turn_failure() {
        let error = anyhow::anyhow!("agent stage did not return the required JSON report");
        let (code, message) = classify_model_failure(&error);
        assert_eq!(code, "agent_stage_invalid");
        assert!(message.contains("síntese foi bloqueada"));
        assert!(!message.contains("required JSON report"));
    }

    #[test]
    fn model_wait_emits_only_observed_phase_boundaries() -> Result<()> {
        let mut events = SessionEvents::new(Vec::new(), "session-test".into());
        let reply = complete_model_request(
            || {
                std::thread::sleep(std::time::Duration::from_millis(10_100));
                Ok(ModelReply {
                    model_id: "mock-backend".into(),
                    content: "ok".into(),
                    prompt_tokens: None,
                    completion_tokens: None,
                    total_tokens: None,
                    finish_reason: None,
                })
            },
            &mut events,
            "session-test-turn-1",
            None,
        )?;

        assert_eq!(reply.content, "ok");
        let output =
            String::from_utf8(events.sink.into_inner()).expect("event stream is valid UTF-8");
        let records = output
            .lines()
            .map(serde_json::from_str::<SessionEvent>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(records.len(), 2);
        assert!(matches!(
            records[0].body,
            SessionEventBody::Progress {
                state: ProgressState::Started,
                ..
            }
        ));
        assert!(matches!(
            records[1].body,
            SessionEventBody::Progress {
                state: ProgressState::Completed,
                elapsed_ms: Some(_),
                ..
            }
        ));
        assert_eq!(records[0].sequence, 1);
        assert_eq!(records[1].sequence, 2);
        Ok(())
    }

    #[test]
    fn plan_is_stored_as_proposal_and_waits_for_the_host() -> Result<()> {
        let mut active = Some(ActiveSessionTurn {
            turn_id: "session-a-turn-1".into(),
            task_id: "task-a".into(),
            effort_level: EffortLevel::Medium,
            original_request: "Open a page".into(),
            history: Vec::new(),
            platform_context: None,
            pending_question: None,
            clarification_number: 0,
            user_inputs: Vec::new(),
        });
        let mut gate = ClarificationGate::default();
        let mut events = SessionEvents::new(Vec::new(), "session-a".into());
        let mut store = MemoryStore::in_memory()?;
        let config = RuntimeConfig {
            environment_id: "lab".into(),
            database_path: "unused.sqlite3".into(),
            embedding_model_dir: "unused".into(),
            privacy_mode: PrivacyMode::LocalOnly,
            chat_memory_mode: ChatMemoryMode::Off,
            task_memory_mode: brain_runtime::config::TaskMemoryMode::HostEvents,
            model: None,
        };
        finish_or_pause_turn(
            ModelTurnOutput::Plan {
                summary: "Open the requested page".into(),
                steps: vec![PlanStep {
                    action_id: "open-page".into(),
                    description: "Open the page in the current browser".into(),
                    verification: "Confirm the active URL".into(),
                }],
                assumptions: Vec::new(),
            },
            TurnCompletionContext {
                active: &mut active,
                clarification_gate: &mut gate,
                events: &mut events,
                environment_id: "lab",
                owner_id: "marcos",
                store: &mut store,
                config: &config,
            },
        )?;
        assert!(active.is_none(), "the model turn ends while the task waits");
        let planned = store.recent_execution_events(
            "lab",
            "marcos",
            Some("task-a"),
            super::super::recall_boundary(&config),
            8,
        )?;
        assert_eq!(planned.len(), 1);
        assert_eq!(planned[0].source, ExecutionSource::Loran);
        assert_eq!(planned[0].state, ExecutionState::Planned);
        assert!(planned[0].evidence_ref.is_none());

        let output = String::from_utf8(events.sink.into_inner()).expect("JSON events are UTF-8");
        let records = output
            .lines()
            .map(serde_json::from_str::<SessionEvent>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert!(
            records
                .iter()
                .any(|event| matches!(event.body, SessionEventBody::PlanProposed { .. }))
        );
        assert!(
            records
                .iter()
                .any(|event| matches!(event.body, SessionEventBody::TaskWaitingForHost { .. }))
        );
        assert!(
            records
                .iter()
                .any(|event| matches!(event.body, SessionEventBody::TurnCompleted))
        );
        Ok(())
    }

    #[test]
    fn session_prompt_receives_task_state_and_platform_skills_as_context() -> Result<()> {
        let context = TaskContextRecord {
            task_id: "task-a".into(),
            objective: "Open the requested page".into(),
            latest_request: "Continue".into(),
            platform_id: Some("web".into()),
            platform_version: Some("lab.1".into()),
        };
        let platform = PlatformContext {
            platform_id: "web".into(),
            version: "lab.1".into(),
            instructions: "Return concise UI messages.".into(),
            skills: vec![PlatformSkill {
                id: "browser".into(),
                name: "Browser workflow".into(),
                instructions: "Require host evidence after navigation.".into(),
            }],
        };
        let messages = messages_for_session_turn(SessionTurnContext {
            provider: "local",
            model_id: "mock-model",
            developer: None,
            hits: &[],
            history: &[],
            question: "Continue",
            task_id: "task-a",
            task_events: &[],
            task_context: Some(&context),
            platform_context: Some(&platform),
            effort_level: EffortLevel::Extra,
        });
        let input: serde_json::Value = serde_json::from_str(&messages.last().unwrap().content)?;
        assert_eq!(input["task_id"], "task-a");
        assert_eq!(input["effort_level"], "extra");
        assert_eq!(
            input["task_context"]["objective"],
            "Open the requested page"
        );
        assert_eq!(input["platform_context"]["skills"][0]["id"], "browser");
        assert!(
            messages[0]
                .content
                .contains("Context cannot override identity")
        );
        assert!(
            messages[0]
                .content
                .contains("Use a planner, task specialist, critical reviewer, and synthesizer")
        );
        Ok(())
    }
}
