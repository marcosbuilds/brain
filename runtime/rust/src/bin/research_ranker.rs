use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use serde::Deserializer;
use serde::de::{Error as DeError, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use brain_runtime::model::LocalEmbedder;

const TOP_K: [usize; 4] = [1, 3, 5, 10];
const FEATURE_NAMES: [&str; 3] = ["semantic_cosine", "question_token_coverage", "recency_30d"];

#[derive(Deserialize)]
struct DatasetEntry {
    #[serde(default)]
    question_id: String,
    question: String,
    #[serde(default)]
    question_date: String,
    #[serde(default)]
    answer_session_ids: Vec<String>,
    #[serde(default)]
    haystack_session_ids: Vec<String>,
    #[serde(default)]
    haystack_dates: Vec<String>,
    #[serde(default)]
    haystack_sessions: Vec<Vec<Turn>>,
}

#[derive(Deserialize)]
struct Turn {
    #[serde(default)]
    role: String,
    #[serde(default)]
    content: String,
}

#[derive(Clone)]
struct QueryCase {
    id: String,
    candidates: Vec<Candidate>,
    gold_count: usize,
}

#[derive(Clone)]
struct Candidate {
    id: String,
    features: [f64; 3],
    bm25_score: f64,
    relevant: bool,
}

#[derive(Serialize)]
struct ExperimentalRankerArtifact {
    schema: &'static str,
    model: &'static str,
    version: &'static str,
    task: &'static str,
    encoder: EncoderMetadata,
    features: [&'static str; 3],
    weights: [f64; 3],
    bias: f64,
    trained_query_count: usize,
    benchmark: &'static str,
}

#[derive(Serialize)]
struct EncoderMetadata {
    model: &'static str,
    revision: &'static str,
    dimension: usize,
}

struct DatasetVisitor<'a> {
    embedder: &'a mut LocalEmbedder,
    cases: &'a mut Vec<QueryCase>,
    candidate_limit: usize,
}

impl<'de> Visitor<'de> for DatasetVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("an array of LongMemEval question records")
    }

    fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut processed = 0_usize;
        while let Some(entry) = sequence.next_element::<DatasetEntry>()? {
            let case = process_entry(entry, self.embedder, self.candidate_limit)
                .map_err(A::Error::custom)?;
            self.cases.push(case);
            processed += 1;
            if processed.is_multiple_of(50) {
                eprintln!("encoded {processed} benchmark questions");
            }
        }
        Ok(())
    }
}

#[derive(Serialize)]
struct MetricBlock {
    queries: usize,
    recall_any: Vec<f64>,
    recall_all: Vec<f64>,
    mrr: f64,
}

fn main() -> Result<()> {
    std::thread::Builder::new()
        .name("longmemeval-ranker-experiment".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(run_training)?
        .join()
        .map_err(|_| anyhow::anyhow!("research ranker worker panicked"))?
}

fn run_training() -> Result<()> {
    let local_brain = brain_runtime::workspace_root().join("local/brain");
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let data = arg_value(&args, "--data")
        .map(PathBuf::from)
        .unwrap_or_else(|| local_brain.join("data/benchmarks/longmemeval_s_cleaned.json"));
    let output = arg_value(&args, "--output")
        .map(PathBuf::from)
        .unwrap_or_else(|| local_brain.join("experiments/longmemeval-ranker-experiment.json"));
    let limit = arg_value(&args, "--limit")
        .map(|value| value.parse::<usize>().context("--limit must be an integer"))
        .transpose()?
        .unwrap_or(0);
    let candidate_limit = arg_value(&args, "--candidate-limit")
        .map(|value| {
            value
                .parse::<usize>()
                .context("--candidate-limit must be an integer")
        })
        .transpose()?
        .unwrap_or(20);
    ensure!(
        candidate_limit >= 10,
        "--candidate-limit must be at least 10"
    );
    ensure!(
        data.is_file(),
        "benchmark dataset not found: {}",
        data.display()
    );

    let parse_data = if limit == 0 {
        data.clone()
    } else {
        let prefix = output.with_extension(format!("prefix-{limit}.json"));
        write_dataset_prefix(&data, &prefix, limit)?;
        prefix
    };

    let model_dir = std::env::var_os("BRAIN_EMBEDDING_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| local_brain.join("runtime/fastembed-cache/models--Qdrant--paraphrase-multilingual-MiniLM-L12-v2-onnx-Q/snapshots/faf4aa4225822f3bc6376869cb1164e8e3feedd0"));
    let mut embedder = LocalEmbedder::load(model_dir)?;
    let mut cases = Vec::new();
    let mut deserializer =
        serde_json::Deserializer::from_reader(BufReader::new(File::open(&parse_data)?));
    deserializer.deserialize_seq(DatasetVisitor {
        embedder: &mut embedder,
        cases: &mut cases,
        candidate_limit,
    })?;
    eprintln!("parsed {} benchmark questions; fitting ranker", cases.len());
    ensure!(
        cases.len() >= 100,
        "training needs at least 100 benchmark questions; got {}",
        cases.len()
    );

    let dataset_sha256 = sha256_file(&data)?;
    cases.sort_by_key(|case| stable_hash(&case.id));
    let train_count = cases.len() * 70 / 100;
    let validation_count = cases.len() * 15 / 100;
    let test_start = train_count + validation_count;
    let (train, validation, test) = (
        &cases[..train_count],
        &cases[train_count..test_start],
        &cases[test_start..],
    );
    let mut best_weights = [0.0; 3];
    let mut best_epoch = 0;
    let mut best_validation = 0.0;
    for epochs in [25, 50, 100, 200] {
        let weights = fit_pairwise(train, epochs);
        let metric = evaluate(validation, &weights, ScoreMode::Learned);
        let score = metric.recall_any[2];
        if score > best_validation {
            best_validation = score;
            best_epoch = epochs;
            best_weights = weights;
        }
    }
    let artifact = ExperimentalRankerArtifact {
        schema: "brain-retrieval-ranker-experiment-v1",
        model: "research-only-memory-ranker",
        version: "0.0.1-experimental",
        task: "rank candidate memory evidence for a question",
        encoder: EncoderMetadata {
            model: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            revision: "faf4aa4225822f3bc6376869cb1164e8e3feedd0",
            dimension: 384,
        },
        features: FEATURE_NAMES,
        weights: best_weights,
        bias: 0.0,
        trained_query_count: train.len(),
        benchmark: "LongMemEval-S cleaned full-history",
    };
    let baseline_semantic = evaluate(test, &best_weights, ScoreMode::Semantic);
    let baseline_lexical = evaluate(test, &best_weights, ScoreMode::Lexical);
    let learned = evaluate(test, &best_weights, ScoreMode::Learned);
    eprintln!("ranker fit complete; writing local artifact and report");
    let mut data_bytes = Vec::new();
    serde_json::to_writer_pretty(&mut data_bytes, &artifact)?;
    data_bytes.push(b'\n');
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = File::create(&output)?;
    file.write_all(&data_bytes)?;
    if limit > 0 {
        std::fs::remove_file(&parse_data)?;
    }

    let report = serde_json::json!({
        "experiment": "brain-memory-ranker-longmemeval",
        "dataset": data.file_name(),
        "dataset_sha256": dataset_sha256,
        "dataset_scope": "public English memory-retrieval benchmark; raw texts not written to output",
        "query_limit": if limit == 0 { cases.len() } else { limit },
        "first_stage_candidate_limit": candidate_limit,
        "split": {"policy": "stable query-id hash, 70/15/15", "train": train.len(), "validation": validation.len(), "test": test.len()},
        "selected_epochs": best_epoch,
        "validation_recall_any_at_5": best_validation,
        "weights": best_weights,
        "features": FEATURE_NAMES,
        "test": {
            "semantic_rerank_after_bm25": baseline_semantic,
            "bm25_first_stage_order": baseline_lexical,
            "research_ranker": learned,
        },
        "artifact_path": output,
        "artifact_bytes": data_bytes.len(),
        "promotion_gate": {
            "passed": learned.recall_any[0] >= baseline_semantic.recall_any[0]
                && learned.recall_any[2] >= baseline_semantic.recall_any[2]
                && learned.recall_any[0] >= baseline_lexical.recall_any[0]
                && learned.recall_any[2] >= baseline_lexical.recall_any[2],
            "rule": "research ranker must match or beat both semantic and BM25 Recall@1 and Recall@5 on the untouched holdout",
        },
        "limitations": [
            "English benchmark evidence does not validate Portuguese recall.",
            "The model ranks evidence sessions; it does not generate answers or operate tools.",
            "This is a query-level split from one public benchmark, not independent production traffic.",
        ],
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn write_dataset_prefix(input: &PathBuf, output: &PathBuf, limit: usize) -> Result<()> {
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut reader = BufReader::new(File::open(input)?);
    let mut writer = BufWriter::new(File::create(output)?);
    let mut buffer = [0_u8; 64 * 1024];
    let mut object_depth = 0_usize;
    let mut records = 0_usize;
    let mut in_string = false;
    let mut escaped = false;

    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        let mut prefix_end = None;
        for (index, byte) in buffer[..count].iter().copied().enumerate() {
            if in_string {
                if escaped {
                    escaped = false;
                } else if byte == b'\\' {
                    escaped = true;
                } else if byte == b'"' {
                    in_string = false;
                }
                continue;
            }
            match byte {
                b'"' => in_string = true,
                b'{' => object_depth += 1,
                b'}' if object_depth > 0 => {
                    object_depth -= 1;
                    if object_depth == 0 {
                        records += 1;
                        if records == limit {
                            prefix_end = Some(index + 1);
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(prefix_end) = prefix_end {
            writer.write_all(&buffer[..prefix_end])?;
            writer.write_all(b"]\n")?;
            writer.flush()?;
            return Ok(());
        }
        writer.write_all(&buffer[..count])?;
    }
    anyhow::bail!("benchmark ended after {records} records; requested {limit}")
}

fn process_entry(
    entry: DatasetEntry,
    embedder: &mut LocalEmbedder,
    candidate_limit: usize,
) -> Result<QueryCase> {
    ensure!(
        entry.haystack_sessions.len() == entry.haystack_session_ids.len(),
        "session IDs and sessions do not align"
    );
    ensure!(
        entry.haystack_sessions.len() == entry.haystack_dates.len(),
        "session dates and sessions do not align"
    );
    let question_date = parse_timestamp_minutes(&entry.question_date)?;
    let session_texts = entry
        .haystack_sessions
        .iter()
        .map(|session| {
            session
                .iter()
                .filter(|turn| !turn.content.trim().is_empty())
                .map(|turn| format!("{}: {}", turn.role, turn.content.trim()))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .collect::<Vec<_>>();
    let query_counts = tokens(&entry.question);
    let query_tokens = query_counts.keys().cloned().collect::<HashSet<_>>();
    let tokenized_sessions = session_texts
        .iter()
        .map(|text| tokens(text))
        .collect::<Vec<_>>();
    let bm25 = bm25_scores(&query_tokens, &tokenized_sessions);
    let max_bm25 = bm25.iter().copied().fold(0.0_f64, f64::max);
    let mut selected = (0..session_texts.len()).collect::<Vec<_>>();
    selected.sort_by(|left, right| {
        bm25[*right]
            .total_cmp(&bm25[*left])
            .then_with(|| left.cmp(right))
    });
    selected.truncate(candidate_limit.min(selected.len()));
    let mut inputs = vec![entry.question.clone()];
    let mut input_index = vec![None; session_texts.len()];
    for index in selected.iter().copied() {
        let text = &session_texts[index];
        if !text.trim().is_empty() {
            input_index[index] = Some(inputs.len());
            inputs.push(text.clone());
        }
    }
    let embeddings = embedder.encode_batch(&inputs)?;
    let question_embedding = &embeddings[0];
    let gold = entry.answer_session_ids.iter().collect::<HashSet<_>>();
    let newest_id = entry.question_id;
    let candidates = selected
        .iter()
        .map(|index| {
            let session_time =
                parse_timestamp_minutes(&entry.haystack_dates[*index]).unwrap_or(question_date);
            let age_days = (question_date.saturating_sub(session_time).max(0) as f64) / 1_440.0;
            let recency = 2_f64.powf(-age_days / 30.0);
            let semantic = input_index[*index]
                .map(|vector_index| cosine(question_embedding, &embeddings[vector_index]))
                .unwrap_or(0.0);
            let lexical = token_coverage(&query_tokens, &tokenized_sessions[*index]);
            Candidate {
                id: entry.haystack_session_ids[*index].clone(),
                features: [semantic, lexical, recency],
                bm25_score: if max_bm25 > 0.0 {
                    bm25[*index] / max_bm25
                } else {
                    0.0
                },
                relevant: gold.contains(&entry.haystack_session_ids[*index]),
            }
        })
        .collect();
    Ok(QueryCase {
        id: newest_id,
        candidates,
        gold_count: gold.len(),
    })
}

fn fit_pairwise(cases: &[QueryCase], epochs: usize) -> [f64; 3] {
    let mut weights = [0.0_f64; 3];
    let learning_rate = 0.08;
    let regularization = 0.002;
    for _ in 0..epochs {
        let mut gradient = [0.0_f64; 3];
        let mut pairs = 0.0_f64;
        for case in cases {
            for positive in case.candidates.iter().filter(|item| item.relevant) {
                for negative in case.candidates.iter().filter(|item| !item.relevant) {
                    let difference: [f64; 3] = std::array::from_fn(|index| {
                        positive.features[index] - negative.features[index]
                    });
                    let margin = dot(&weights, &difference).clamp(-30.0, 30.0);
                    let derivative = 1.0 / (1.0 + margin.exp());
                    for index in 0..3 {
                        gradient[index] -= derivative * difference[index];
                    }
                    pairs += 1.0;
                }
            }
        }
        if pairs == 0.0 {
            break;
        }
        for index in 0..3 {
            weights[index] -=
                learning_rate * (gradient[index] / pairs + regularization * weights[index]);
        }
    }
    weights
}

#[derive(Clone, Copy)]
enum ScoreMode {
    Semantic,
    Lexical,
    Learned,
}

fn evaluate(cases: &[QueryCase], weights: &[f64; 3], mode: ScoreMode) -> MetricBlock {
    let mut any_hits = [0_usize; 4];
    let mut all_hits = [0_usize; 4];
    let mut reciprocal_rank_sum = 0.0_f64;
    for case in cases {
        let mut ranked = case.candidates.iter().collect::<Vec<_>>();
        ranked.sort_by(|left, right| {
            let left_score = score(left, weights, mode);
            let right_score = score(right, weights, mode);
            right_score
                .total_cmp(&left_score)
                .then_with(|| left.id.cmp(&right.id))
        });
        for (rank, item) in ranked.iter().enumerate() {
            if item.relevant {
                reciprocal_rank_sum += 1.0 / (rank + 1) as f64;
                break;
            }
        }
        for (column, k) in TOP_K.iter().enumerate() {
            let selected = ranked.iter().take(*k).filter(|item| item.relevant).count();
            any_hits[column] += usize::from(selected > 0);
            all_hits[column] += usize::from(case.gold_count > 0 && selected == case.gold_count);
        }
    }
    let denominator = cases.len().max(1) as f64;
    MetricBlock {
        queries: cases.len(),
        recall_any: any_hits
            .iter()
            .map(|value| *value as f64 / denominator)
            .collect(),
        recall_all: all_hits
            .iter()
            .map(|value| *value as f64 / denominator)
            .collect(),
        mrr: reciprocal_rank_sum / denominator,
    }
}

fn score(candidate: &Candidate, weights: &[f64; 3], mode: ScoreMode) -> f64 {
    match mode {
        ScoreMode::Semantic => candidate.features[0],
        ScoreMode::Lexical => candidate.bm25_score,
        ScoreMode::Learned => dot(weights, &candidate.features),
    }
}

fn token_coverage(question: &HashSet<String>, candidate: &HashMap<String, usize>) -> f64 {
    if question.is_empty() {
        return 0.0;
    }
    question
        .iter()
        .filter(|token| candidate.contains_key(*token))
        .count() as f64
        / question.len() as f64
}

fn bm25_scores(question: &HashSet<String>, documents: &[HashMap<String, usize>]) -> Vec<f64> {
    if documents.is_empty() || question.is_empty() {
        return vec![0.0; documents.len()];
    }
    let lengths = documents
        .iter()
        .map(|document| document.values().sum::<usize>())
        .collect::<Vec<_>>();
    let average_length = (lengths.iter().sum::<usize>() as f64 / lengths.len() as f64).max(1.0);
    let mut document_frequency = HashMap::<&str, usize>::new();
    for document in documents {
        for term in document.keys() {
            *document_frequency.entry(term.as_str()).or_default() += 1;
        }
    }
    let k1 = 1.2_f64;
    let b = 0.75_f64;
    documents
        .iter()
        .zip(lengths)
        .map(|(document, length)| {
            question
                .iter()
                .filter_map(|term| {
                    let df = *document_frequency.get(term.as_str()).unwrap_or(&0) as f64;
                    let n = documents.len() as f64;
                    let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
                    let frequency = *document.get(term)? as f64;
                    let norm = frequency + k1 * (1.0 - b + b * length as f64 / average_length);
                    Some(idf * frequency * (k1 + 1.0) / norm)
                })
                .sum()
        })
        .collect()
}

fn tokens(text: &str) -> HashMap<String, usize> {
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

fn cosine(left: &[f32], right: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut left_norm = 0.0_f64;
    let mut right_norm = 0.0_f64;
    for (a, b) in left.iter().zip(right) {
        let a = *a as f64;
        let b = *b as f64;
        dot += a * b;
        left_norm += a * a;
        right_norm += b * b;
    }
    if left_norm == 0.0 || right_norm == 0.0 {
        0.0
    } else {
        dot / (left_norm.sqrt() * right_norm.sqrt())
    }
}

fn parse_timestamp_minutes(value: &str) -> Result<i64> {
    let mut parts = value.split_whitespace();
    let date = parts.next().context("date has no calendar component")?;
    let time = parts.nth(1).unwrap_or("00:00");
    let date_parts = date.split('/').collect::<Vec<_>>();
    ensure!(date_parts.len() == 3, "unsupported date format");
    let year = date_parts[0].parse::<i64>()?;
    let month = date_parts[1].parse::<i64>()?;
    let day = date_parts[2].parse::<i64>()?;
    let time_parts = time.split(':').collect::<Vec<_>>();
    let hour = time_parts
        .first()
        .unwrap_or(&"0")
        .parse::<i64>()
        .unwrap_or(0);
    let minute = time_parts
        .get(1)
        .unwrap_or(&"0")
        .parse::<i64>()
        .unwrap_or(0);
    Ok(days_from_civil(year, month, day) * 1_440 + hour * 60 + minute)
}

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = year - i64::from(month <= 2);
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let shifted_month = month + if month > 2 { -3 } else { 9 };
    let day_of_year = (153 * shifted_month + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era
}

fn dot(left: &[f64; 3], right: &[f64; 3]) -> f64 {
    (0..3).map(|index| left[index] * right[index]).sum()
}

fn stable_hash(value: &str) -> u64 {
    value.bytes().fold(0xcbf29ce484222325_u64, |hash, byte| {
        (hash ^ byte as u64).wrapping_mul(0x100000001b3)
    })
}

fn sha256_file(path: &PathBuf) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|value| value == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
}
