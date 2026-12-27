use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::Deserializer;
use serde::de::{Error as DeError, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use brain_runtime::memory::{
    HybridRecallCandidateDiagnostic, MemoryInput, MemoryKind, MemoryPrivacy, MemoryScope,
    MemoryStore, RecallBoundary,
};
use brain_runtime::model::LocalEmbedder;

const TOP_K: [usize; 4] = [1, 3, 5, 10];
const BOOTSTRAP_REPLICATES: usize = 1_000;

#[derive(Deserialize)]
struct DatasetEntry {
    #[serde(default)]
    question_id: String,
    question: String,
    #[serde(default)]
    question_type: String,
    #[serde(default)]
    answer_session_ids: Vec<String>,
    #[serde(default)]
    haystack_session_ids: Vec<String>,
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

#[derive(Clone, Serialize)]
struct TopTenRankings {
    semantic_exact: Vec<String>,
    semantic_hnsw: Vec<String>,
    bm25: Vec<String>,
    exact_semantic_plus_bm25_rrf: Vec<String>,
    hybrid_runtime: Vec<String>,
}

#[derive(Clone, Serialize)]
struct CandidateDiagnostic {
    memory_id: i64,
    source_ref: Option<String>,
    semantic_rank: Option<usize>,
    lexical_rank: Option<usize>,
    fused_rank: usize,
    fused_score: f32,
    is_gold: bool,
}

#[derive(Clone)]
struct QueryMetrics {
    question_id: String,
    question_type: String,
    question: String,
    gold_session_ids: Vec<String>,
    rankings: TopTenRankings,
    diagnosis: &'static str,
    candidate_pool_size: usize,
    gold_in_candidate_pool: usize,
    candidate_diagnostics: Vec<CandidateDiagnostic>,
    loran_any: [f64; 4],
    exact_any: [f64; 4],
    loran_all: [f64; 4],
    exact_all: [f64; 4],
    bm25_any: [f64; 4],
    bm25_all: [f64; 4],
    rrf_any: [f64; 4],
    rrf_all: [f64; 4],
    hybrid_any: [f64; 4],
    hybrid_all: [f64; 4],
    loran_mrr: f64,
    exact_mrr: f64,
    bm25_mrr: f64,
    rrf_mrr: f64,
    hybrid_mrr: f64,
    used_exact_fallback: bool,
}

#[derive(Default)]
struct EvalAccumulator {
    queries: Vec<QueryMetrics>,
    total_memories: usize,
    dataset_entries_scanned: usize,
    selected_queries: usize,
    unanswerable_queries: usize,
}

struct DatasetVisitor<'a> {
    embedder: &'a mut LocalEmbedder,
    accumulator: &'a mut EvalAccumulator,
    limit: usize,
    sample_modulus: u64,
    sample_remainder: u64,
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
        let mut selected = 0;
        loop {
            let Some(entry) = sequence.next_element::<DatasetEntry>()? else {
                break;
            };
            self.accumulator.dataset_entries_scanned += 1;
            if self.limit > 0 && selected >= self.limit {
                continue;
            }
            if stable_hash(&entry.question_id) % self.sample_modulus != self.sample_remainder {
                continue;
            }
            self.accumulator.selected_queries += 1;
            evaluate_entry(entry, self.embedder, self.accumulator).map_err(A::Error::custom)?;
            selected += 1;
            if selected % 5 == 0 {
                eprintln!("evaluated {selected} selected LongMemEval questions");
            }
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let local_brain = brain_runtime::workspace_root().join("local/brain");
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let data = arg_value(&args, "--data")
        .map(PathBuf::from)
        .unwrap_or_else(|| local_brain.join("data/benchmarks/longmemeval_s_cleaned.json"));
    let output = arg_value(&args, "--output")
        .map(PathBuf::from)
        .unwrap_or_else(|| local_brain.join("experiments/loran-longmemeval.json"));
    let limit = arg_value(&args, "--limit")
        .map(|value| value.parse::<usize>().context("--limit must be an integer"))
        .transpose()?
        .unwrap_or(0);
    let sample_modulus = arg_value(&args, "--sample-modulus")
        .map(|value| {
            value
                .parse::<u64>()
                .context("--sample-modulus must be an integer")
        })
        .transpose()?
        .unwrap_or(1);
    let sample_remainder = arg_value(&args, "--sample-remainder")
        .map(|value| {
            value
                .parse::<u64>()
                .context("--sample-remainder must be an integer")
        })
        .transpose()?
        .unwrap_or(0);
    ensure!(sample_modulus > 0, "--sample-modulus must be at least 1");
    ensure!(
        sample_remainder < sample_modulus,
        "--sample-remainder must be less than --sample-modulus"
    );
    ensure!(
        data.is_file(),
        "benchmark dataset not found: {}",
        data.display()
    );

    let model_dir = std::env::var_os("BRAIN_EMBEDDING_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| local_brain.join("runtime/fastembed-cache/models--Qdrant--paraphrase-multilingual-MiniLM-L12-v2-onnx-Q/snapshots/faf4aa4225822f3bc6376869cb1164e8e3feedd0"));
    let mut embedder = LocalEmbedder::load(&model_dir)?;
    let mut accumulator = EvalAccumulator::default();
    let mut deserializer =
        serde_json::Deserializer::from_reader(BufReader::new(File::open(&data)?));
    deserializer.deserialize_seq(DatasetVisitor {
        embedder: &mut embedder,
        accumulator: &mut accumulator,
        limit,
        sample_modulus,
        sample_remainder,
    })?;
    drop(deserializer);
    ensure!(
        !accumulator.queries.is_empty(),
        "benchmark contained no evaluated questions"
    );

    let dataset_sha256 = sha256_file(&data).context("could not hash the benchmark dataset")?;
    let report = build_report(
        &accumulator,
        &data,
        &dataset_sha256,
        limit,
        sample_modulus,
        sample_remainder,
    );
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut writer = BufWriter::new(
        File::create(&output)
            .with_context(|| format!("could not create evaluation report {}", output.display()))?,
    );
    serde_json::to_writer_pretty(&mut writer, &report)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn evaluate_entry(
    entry: DatasetEntry,
    embedder: &mut LocalEmbedder,
    accumulator: &mut EvalAccumulator,
) -> Result<()> {
    ensure!(
        entry.haystack_sessions.len() == entry.haystack_session_ids.len(),
        "session IDs and sessions do not align"
    );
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
    let mut texts = Vec::with_capacity(session_texts.len() + 1);
    texts.push(entry.question.clone());
    texts.extend(session_texts.iter().cloned());
    let embeddings = embedder.encode_batch(&texts)?;
    let question_embedding = &embeddings[0];
    let gold = entry
        .answer_session_ids
        .iter()
        .cloned()
        .collect::<HashSet<_>>();
    accumulator.total_memories += session_texts.len();
    if gold.is_empty() {
        accumulator.unanswerable_queries += 1;
        return Ok(());
    }
    ensure!(
        gold.iter()
            .all(|id| entry.haystack_session_ids.contains(id)),
        "gold session ID is absent from the haystack"
    );

    let query_tokens = token_counts(&entry.question);
    let tokenized_sessions = session_texts
        .iter()
        .map(|text| token_counts(text))
        .collect::<Vec<_>>();
    let bm25 = bm25_scores(&query_tokens, &tokenized_sessions);
    let mut bm25_order = (0..session_texts.len()).collect::<Vec<_>>();
    bm25_order.sort_by(|left, right| {
        bm25[*right].total_cmp(&bm25[*left]).then_with(|| {
            entry.haystack_session_ids[*left].cmp(&entry.haystack_session_ids[*right])
        })
    });

    let mut store = MemoryStore::in_memory()?;
    let environment_id = if entry.question_id.is_empty() {
        format!("eval-{}", accumulator.queries.len())
    } else {
        format!("eval-{}", safe_id(&entry.question_id))
    };
    for (index, session_id) in entry.haystack_session_ids.iter().enumerate() {
        store.remember(
            MemoryScope::general(&environment_id),
            MemoryInput {
                kind: MemoryKind::Episode,
                content: session_texts[index].clone(),
                source_ref: Some(session_id.clone()),
                confidence: 1.0,
                importance: 0.5,
                privacy: MemoryPrivacy::RemoteAllowed,
            },
            &embeddings[index + 1],
        )?;
    }
    let exact_hits =
        store.recall_exact_remote(&environment_id, "benchmark", question_embedding, 100)?;
    let exact_ids = exact_hits
        .iter()
        .filter_map(|hit| hit.memory.source_ref.as_deref())
        .collect::<Vec<_>>();
    let bm25_ids = bm25_order
        .iter()
        .take(100)
        .map(|index| entry.haystack_session_ids[*index].as_str())
        .collect::<Vec<_>>();
    let mut rrf_scores = HashMap::<&str, f64>::new();
    for (rank, id) in exact_ids.iter().enumerate() {
        *rrf_scores.entry(id).or_default() += 1.0 / (60.0 + rank as f64 + 1.0);
    }
    for (rank, id) in bm25_ids.iter().enumerate() {
        *rrf_scores.entry(id).or_default() += 1.0 / (60.0 + rank as f64 + 1.0);
    }
    let mut rrf_order = rrf_scores.into_iter().collect::<Vec<_>>();
    rrf_order.sort_by(|left, right| right.1.total_cmp(&left.1).then_with(|| left.0.cmp(right.0)));
    let rrf_ids = rrf_order.iter().map(|(id, _)| *id).collect::<Vec<_>>();
    let loran_hits = store.recall(
        &environment_id,
        "benchmark",
        question_embedding,
        10,
        RecallBoundary::Remote,
    )?;
    let loran_ids = loran_hits
        .iter()
        .filter_map(|hit| hit.memory.source_ref.as_deref())
        .collect::<Vec<_>>();
    let (_, fallbacks_before_hybrid) = store.remote_recall_stats();
    let (hybrid_hits, hybrid_trace) = store.recall_hybrid_with_diagnostics(
        &environment_id,
        "benchmark",
        question_embedding,
        &entry.question,
        10,
        RecallBoundary::Remote,
    )?;
    let (_, fallbacks_after_hybrid) = store.remote_recall_stats();
    let hybrid_ids = hybrid_hits
        .iter()
        .filter_map(|hit| hit.memory.source_ref.as_deref())
        .collect::<Vec<_>>();

    let (loran_any, loran_all, loran_mrr) = metrics(&loran_ids, &gold);
    let (exact_any, exact_all, exact_mrr) = metrics(&exact_ids, &gold);
    let (bm25_any, bm25_all, bm25_mrr) = metrics(&bm25_ids, &gold);
    let (rrf_any, rrf_all, rrf_mrr) = metrics(&rrf_ids, &gold);
    let (hybrid_any, hybrid_all, hybrid_mrr) = metrics(&hybrid_ids, &gold);
    let diagnosis = classify_hybrid_recall(&gold, &hybrid_trace.candidates, &hybrid_ids);
    let all_gold_recalled = diagnosis == "complete_top10_recall";
    let mut gold_session_ids = entry.answer_session_ids.clone();
    gold_session_ids.sort();
    gold_session_ids.dedup();
    let candidate_diagnostics = hybrid_trace
        .candidates
        .iter()
        .filter_map(|candidate| {
            let is_gold = candidate
                .source_ref
                .as_deref()
                .is_some_and(|source_ref| gold.contains(source_ref));
            (is_gold || !all_gold_recalled).then(|| CandidateDiagnostic {
                memory_id: candidate.memory_id,
                source_ref: candidate.source_ref.clone(),
                semantic_rank: candidate.semantic_rank,
                lexical_rank: candidate.lexical_rank,
                fused_rank: candidate.fused_rank,
                fused_score: candidate.fused_score,
                is_gold,
            })
        })
        .collect();
    let question_type = if entry.question_type.trim().is_empty() {
        "unknown".to_string()
    } else {
        entry.question_type.clone()
    };
    accumulator.queries.push(QueryMetrics {
        question_id: entry.question_id,
        question_type,
        question: entry.question,
        gold_session_ids,
        rankings: TopTenRankings {
            semantic_exact: top_ten(&exact_ids),
            semantic_hnsw: top_ten(&loran_ids),
            bm25: top_ten(&bm25_ids),
            exact_semantic_plus_bm25_rrf: top_ten(&rrf_ids),
            hybrid_runtime: top_ten(&hybrid_ids),
        },
        diagnosis,
        candidate_pool_size: hybrid_trace.candidate_count,
        gold_in_candidate_pool: hybrid_trace
            .candidates
            .iter()
            .filter(|candidate| {
                candidate
                    .source_ref
                    .as_deref()
                    .is_some_and(|source_ref| gold.contains(source_ref))
            })
            .count(),
        candidate_diagnostics,
        loran_any,
        exact_any,
        loran_all,
        exact_all,
        bm25_any,
        bm25_all,
        rrf_any,
        rrf_all,
        hybrid_any,
        hybrid_all,
        loran_mrr,
        exact_mrr,
        bm25_mrr,
        rrf_mrr,
        hybrid_mrr,
        used_exact_fallback: fallbacks_after_hybrid > fallbacks_before_hybrid,
    });
    Ok(())
}

fn top_ten(ids: &[&str]) -> Vec<String> {
    ids.iter().take(10).map(|id| (*id).to_string()).collect()
}

fn classify_hybrid_recall(
    gold: &HashSet<String>,
    candidates: &[HybridRecallCandidateDiagnostic],
    hybrid_ids: &[&str],
) -> &'static str {
    if gold
        .iter()
        .all(|gold_id| hybrid_ids.iter().any(|hit_id| *hit_id == gold_id))
    {
        return "complete_top10_recall";
    }
    let gold_in_candidates = candidates
        .iter()
        .filter(|candidate| {
            candidate
                .source_ref
                .as_deref()
                .is_some_and(|source_ref| gold.contains(source_ref))
        })
        .count();
    if gold_in_candidates == 0 {
        "candidate_generation_miss"
    } else if gold_in_candidates < gold.len() {
        "candidate_pool_incomplete"
    } else {
        "fusion_or_top10_cutoff"
    }
}

fn metrics(hits: &[&str], gold: &HashSet<String>) -> ([f64; 4], [f64; 4], f64) {
    let any = std::array::from_fn(|index| {
        let visible = hits.iter().take(TOP_K[index]).any(|id| gold.contains(*id));
        if visible { 1.0 } else { 0.0 }
    });
    let all = std::array::from_fn(|index| {
        let visible = hits
            .iter()
            .take(TOP_K[index])
            .copied()
            .collect::<HashSet<_>>();
        if gold.iter().all(|id| visible.contains(id.as_str())) {
            1.0
        } else {
            0.0
        }
    });
    let mrr = hits
        .iter()
        .position(|id| gold.contains(*id))
        .map(|index| 1.0 / (index + 1) as f64)
        .unwrap_or(0.0);
    (any, all, mrr)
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

fn bm25_scores(
    question: &HashMap<String, usize>,
    documents: &[HashMap<String, usize>],
) -> Vec<f64> {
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
                .keys()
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

fn build_report(
    accumulator: &EvalAccumulator,
    data: &Path,
    dataset_sha256: &str,
    requested_limit: usize,
    sample_modulus: u64,
    sample_remainder: u64,
) -> serde_json::Value {
    let count = accumulator.queries.len();
    let mean = |selector: fn(&QueryMetrics) -> f64| {
        accumulator.queries.iter().map(selector).sum::<f64>() / count as f64
    };
    let mut loran_any = [0.0; 4];
    let mut exact_any = [0.0; 4];
    let mut loran_all = [0.0; 4];
    let mut exact_all = [0.0; 4];
    let mut bm25_any = [0.0; 4];
    let mut bm25_all = [0.0; 4];
    let mut rrf_any = [0.0; 4];
    let mut rrf_all = [0.0; 4];
    let mut hybrid_any = [0.0; 4];
    let mut hybrid_all = [0.0; 4];
    for query in &accumulator.queries {
        for index in 0..4 {
            loran_any[index] += query.loran_any[index];
            exact_any[index] += query.exact_any[index];
            loran_all[index] += query.loran_all[index];
            exact_all[index] += query.exact_all[index];
            bm25_any[index] += query.bm25_any[index];
            bm25_all[index] += query.bm25_all[index];
            rrf_any[index] += query.rrf_any[index];
            rrf_all[index] += query.rrf_all[index];
            hybrid_any[index] += query.hybrid_any[index];
            hybrid_all[index] += query.hybrid_all[index];
        }
    }
    for values in [
        &mut loran_any,
        &mut exact_any,
        &mut loran_all,
        &mut exact_all,
        &mut bm25_any,
        &mut bm25_all,
        &mut rrf_any,
        &mut rrf_all,
        &mut hybrid_any,
        &mut hybrid_all,
    ] {
        for value in values.iter_mut() {
            *value /= count as f64;
        }
    }
    let any_ci = std::array::from_fn::<_, 4, _>(|index| {
        paired_bootstrap_ci(
            &accumulator
                .queries
                .iter()
                .map(|query| query.loran_any[index] - query.exact_any[index])
                .collect::<Vec<_>>(),
        )
    });
    let all_ci = std::array::from_fn::<_, 4, _>(|index| {
        paired_bootstrap_ci(
            &accumulator
                .queries
                .iter()
                .map(|query| query.loran_all[index] - query.exact_all[index])
                .collect::<Vec<_>>(),
        )
    });
    let mrr_delta = mean(|query| query.loran_mrr - query.exact_mrr);
    let mrr_ci = paired_bootstrap_ci(
        &accumulator
            .queries
            .iter()
            .map(|query| query.loran_mrr - query.exact_mrr)
            .collect::<Vec<_>>(),
    );
    let rrf_mrr_delta = mean(|query| query.rrf_mrr - query.exact_mrr);
    let rrf_mrr_ci = paired_bootstrap_ci(
        &accumulator
            .queries
            .iter()
            .map(|query| query.rrf_mrr - query.exact_mrr)
            .collect::<Vec<_>>(),
    );
    let rrf_any_ci = std::array::from_fn::<_, 4, _>(|index| {
        paired_bootstrap_ci(
            &accumulator
                .queries
                .iter()
                .map(|query| query.rrf_any[index] - query.exact_any[index])
                .collect::<Vec<_>>(),
        )
    });
    let rrf_all_ci = std::array::from_fn::<_, 4, _>(|index| {
        paired_bootstrap_ci(
            &accumulator
                .queries
                .iter()
                .map(|query| query.rrf_all[index] - query.exact_all[index])
                .collect::<Vec<_>>(),
        )
    });
    let hybrid_mrr_delta = mean(|query| query.hybrid_mrr - query.exact_mrr);
    let hybrid_mrr_ci = paired_bootstrap_ci(
        &accumulator
            .queries
            .iter()
            .map(|query| query.hybrid_mrr - query.exact_mrr)
            .collect::<Vec<_>>(),
    );
    let hybrid_any_ci = std::array::from_fn::<_, 4, _>(|index| {
        paired_bootstrap_ci(
            &accumulator
                .queries
                .iter()
                .map(|query| query.hybrid_any[index] - query.exact_any[index])
                .collect::<Vec<_>>(),
        )
    });
    let hybrid_all_ci = std::array::from_fn::<_, 4, _>(|index| {
        paired_bootstrap_ci(
            &accumulator
                .queries
                .iter()
                .map(|query| query.hybrid_all[index] - query.exact_all[index])
                .collect::<Vec<_>>(),
        )
    });
    let hybrid_bm25_mrr_delta = mean(|query| query.hybrid_mrr - query.bm25_mrr);
    let hybrid_bm25_mrr_ci = paired_bootstrap_ci(
        &accumulator
            .queries
            .iter()
            .map(|query| query.hybrid_mrr - query.bm25_mrr)
            .collect::<Vec<_>>(),
    );
    let hybrid_bm25_any_ci = std::array::from_fn::<_, 4, _>(|index| {
        paired_bootstrap_ci(
            &accumulator
                .queries
                .iter()
                .map(|query| query.hybrid_any[index] - query.bm25_any[index])
                .collect::<Vec<_>>(),
        )
    });
    let hybrid_bm25_all_ci = std::array::from_fn::<_, 4, _>(|index| {
        paired_bootstrap_ci(
            &accumulator
                .queries
                .iter()
                .map(|query| query.hybrid_all[index] - query.bm25_all[index])
                .collect::<Vec<_>>(),
        )
    });
    let exact_fallback_queries = accumulator
        .queries
        .iter()
        .filter(|query| query.used_exact_fallback)
        .count();
    let mut queries_by_type = BTreeMap::<String, Vec<&QueryMetrics>>::new();
    for query in &accumulator.queries {
        queries_by_type
            .entry(query.question_type.clone())
            .or_default()
            .push(query);
    }
    let retrieval_by_question_type = queries_by_type
        .into_iter()
        .map(|(question_type, queries)| {
            let query_count = queries.len();
            let mut diagnoses = BTreeMap::<String, usize>::new();
            for query in &queries {
                *diagnoses.entry(query.diagnosis.to_string()).or_default() += 1;
            }
            serde_json::json!({
                "question_type": question_type,
                "query_count": query_count,
                "hybrid_recall_any_at_10": queries.iter().map(|query| query.hybrid_any[3]).sum::<f64>() / query_count as f64,
                "hybrid_recall_all_at_10": queries.iter().map(|query| query.hybrid_all[3]).sum::<f64>() / query_count as f64,
                "bm25_recall_any_at_10": queries.iter().map(|query| query.bm25_any[3]).sum::<f64>() / query_count as f64,
                "bm25_recall_all_at_10": queries.iter().map(|query| query.bm25_all[3]).sum::<f64>() / query_count as f64,
                "hybrid_mrr": queries.iter().map(|query| query.hybrid_mrr).sum::<f64>() / query_count as f64,
                "bm25_mrr": queries.iter().map(|query| query.bm25_mrr).sum::<f64>() / query_count as f64,
                "diagnosis_counts": diagnoses
            })
        })
        .collect::<Vec<_>>();
    let per_query_diagnostics = accumulator
        .queries
        .iter()
        .map(|query| {
            let present_gold = query
                .candidate_diagnostics
                .iter()
                .filter(|candidate| candidate.is_gold)
                .filter_map(|candidate| candidate.source_ref.as_ref())
                .cloned()
                .collect::<HashSet<_>>();
            let missing_gold = query
                .gold_session_ids
                .iter()
                .filter(|session_id| !present_gold.contains(*session_id))
                .collect::<Vec<_>>();
            let gold_candidate_ranks = query
                .candidate_diagnostics
                .iter()
                .filter(|candidate| candidate.is_gold)
                .collect::<Vec<_>>();
            serde_json::json!({
                "question_id": query.question_id,
                "question_type": query.question_type,
                "question": query.question,
                "gold_session_ids": query.gold_session_ids,
                "retrieval_top10": query.rankings,
                "hybrid_diagnosis": query.diagnosis,
                "hybrid_candidate_pool_size": query.candidate_pool_size,
                "gold_in_hybrid_candidate_pool": query.gold_in_candidate_pool,
                "gold_missing_from_hybrid_candidate_pool": missing_gold,
                "gold_candidate_ranks": gold_candidate_ranks,
                "hybrid_candidate_pool_on_failure": (query.diagnosis != "complete_top10_recall").then_some(&query.candidate_diagnostics),
                "metrics": {
                    "hybrid_recall_any_at_10": query.hybrid_any[3],
                    "hybrid_recall_all_at_10": query.hybrid_all[3],
                    "hybrid_mrr": query.hybrid_mrr,
                    "bm25_recall_any_at_10": query.bm25_any[3],
                    "bm25_recall_all_at_10": query.bm25_all[3],
                    "bm25_mrr": query.bm25_mrr
                }
            })
        })
        .collect::<Vec<_>>();
    serde_json::json!({
        "experiment": "loran-direct-retrieval-longmemeval",
        "diagnostics_schema": "loran-query-diagnostics-v1",
        "runtime_version": env!("CARGO_PKG_VERSION"),
        "dataset": data.file_name().and_then(|name| name.to_str()).unwrap_or("dataset"),
        "dataset_sha256": dataset_sha256,
        "dataset_scope": "public English long-term memory retrieval benchmark; no model generation",
        "dataset_entries_scanned": accumulator.dataset_entries_scanned,
        "selected_queries": accumulator.selected_queries,
        "answerable_queries": count,
        "unanswerable_queries_skipped": accumulator.unanswerable_queries,
        "stored_memory_count": accumulator.total_memories,
        "remote_exact_fallback_queries": exact_fallback_queries,
        "remote_exact_fallback_rate": exact_fallback_queries as f64 / count as f64,
        "retrieval_by_question_type": retrieval_by_question_type,
        "per_query_diagnostics": per_query_diagnostics,
        "metrics": {
            "recall_any_at_k": {
                "k": TOP_K,
                "loran_hnsw": loran_any,
                "exact_activation_baseline": exact_any,
                "bm25_lexical_experiment": bm25_any,
                "reciprocal_rank_fusion_experiment": rrf_any,
                "loran_hybrid_runtime": hybrid_any,
                "paired_loran_minus_exact_95_percent_ci": any_ci,
                "paired_rrf_minus_exact_95_percent_ci": rrf_any_ci,
                "paired_hybrid_minus_exact_95_percent_ci": hybrid_any_ci,
                "paired_hybrid_minus_bm25_95_percent_ci": hybrid_bm25_any_ci
            },
            "recall_all_at_k": {
                "k": TOP_K,
                "loran_hnsw": loran_all,
                "exact_activation_baseline": exact_all,
                "bm25_lexical_experiment": bm25_all,
                "reciprocal_rank_fusion_experiment": rrf_all,
                "loran_hybrid_runtime": hybrid_all,
                "paired_loran_minus_exact_95_percent_ci": all_ci,
                "paired_rrf_minus_exact_95_percent_ci": rrf_all_ci,
                "paired_hybrid_minus_exact_95_percent_ci": hybrid_all_ci,
                "paired_hybrid_minus_bm25_95_percent_ci": hybrid_bm25_all_ci
            },
            "mrr": {
                "loran_hnsw": mean(|query| query.loran_mrr),
                "exact_activation_baseline": mean(|query| query.exact_mrr),
                "difference": mrr_delta,
                "paired_95_percent_ci": mrr_ci,
                "bm25_lexical_experiment": mean(|query| query.bm25_mrr),
                "reciprocal_rank_fusion_experiment": mean(|query| query.rrf_mrr),
                "rrf_difference": rrf_mrr_delta,
                "paired_rrf_95_percent_ci": rrf_mrr_ci,
                "loran_hybrid_runtime": mean(|query| query.hybrid_mrr),
                "hybrid_difference": hybrid_mrr_delta,
                "paired_hybrid_95_percent_ci": hybrid_mrr_ci,
                "hybrid_minus_bm25_difference": hybrid_bm25_mrr_delta,
                "paired_hybrid_minus_bm25_95_percent_ci": hybrid_bm25_mrr_ci
            }
        },
        "method": {
            "retriever": "production MemoryStore::recall_hybrid path; per-scope HNSW and cached lexical index; reciprocal-rank fusion over up to max(8*k, 32) candidates, capped at 100; an exact scan of remote_allowed embeddings is used when HNSW underfills",
            "encoder": "pinned local multilingual MiniLM ONNX; no NVIDIA calls in retrieval benchmark",
            "exact_baseline": "same records, score weights, and timestamps; full exact cosine ranking without HNSW",
            "lexical_experiment": "BM25 over normalized whitespace-delimited alphanumeric tokens; research baseline, not deployed",
            "fusion_experiment": "reciprocal rank fusion of exact semantic and BM25 ranks with constant 60; research baseline, not deployed",
            "hybrid_runtime": "reciprocal rank fusion of production HNSW candidates and per-scope BM25 candidates; constant 60",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": 20261222,
            "requested_query_limit": requested_limit,
            "sample_selection": "stable FNV-1a hash of question_id modulo sample_modulus",
            "sample_modulus": sample_modulus,
            "sample_remainder": sample_remainder
        },
        "limits": [
            "This benchmark measures retrieval, not answer generation.",
            "The dataset is English; it does not establish Portuguese retrieval quality.",
            "No training or parameter tuning is performed by this runner."
        ]
    })
}

fn paired_bootstrap_ci(values: &[f64]) -> [f64; 2] {
    if values.is_empty() {
        return [0.0, 0.0];
    }
    let mut state = 20_261_222_u64;
    let mut samples = Vec::with_capacity(BOOTSTRAP_REPLICATES);
    for _ in 0..BOOTSTRAP_REPLICATES {
        let mut sum = 0.0;
        for _ in values {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let index = (state as usize) % values.len();
            sum += values[index];
        }
        samples.push(sum / values.len() as f64);
    }
    samples.sort_by(f64::total_cmp);
    [samples[24], samples[974]]
}

fn safe_id(value: &str) -> String {
    value
        .chars()
        .filter(|character| character.is_ascii_alphanumeric() || "._:/-".contains(*character))
        .take(100)
        .collect()
}

fn stable_hash(value: &str) -> u64 {
    value.bytes().fold(0xcbf2_9ce4_8422_2325, |state, byte| {
        (state ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn arg_value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|pair| pair[0] == name)
        .map(|pair| pair[1].as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_measure_first_relevant_rank_and_all_gold_coverage() {
        let gold = HashSet::from(["answer-a".to_string(), "answer-b".to_string()]);
        let (any, all, mrr) = metrics(&["wrong", "answer-a", "answer-b"], &gold);
        assert_eq!(any, [0.0, 1.0, 1.0, 1.0]);
        assert_eq!(all, [0.0, 1.0, 1.0, 1.0]);
        assert!((mrr - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn sample_hash_is_stable_for_benchmark_ids() {
        assert_eq!(stable_hash("question-1"), stable_hash("question-1"));
        assert_ne!(stable_hash("question-1"), stable_hash("question-2"));
    }

    #[test]
    fn bm25_ranks_a_document_with_question_terms_first() {
        let query = token_counts("Brazilian Portuguese recipe");
        let documents = vec![
            token_counts("The recipe uses fresh Brazilian ingredients"),
            token_counts("A conversation about mountain bicycles"),
        ];
        let scores = bm25_scores(&query, &documents);
        assert!(scores[0] > scores[1]);
    }

    #[test]
    fn hybrid_diagnosis_separates_candidate_and_ranking_failures() {
        let gold = HashSet::from(["answer-a".to_string(), "answer-b".to_string()]);
        let candidate = |session_id: &str, fused_rank| HybridRecallCandidateDiagnostic {
            memory_id: fused_rank as i64,
            source_ref: Some(session_id.to_string()),
            semantic_rank: None,
            lexical_rank: Some(fused_rank),
            fused_rank,
            fused_score: 1.0 / fused_rank as f32,
        };

        assert_eq!(
            classify_hybrid_recall(&gold, &[], &[]),
            "candidate_generation_miss"
        );
        assert_eq!(
            classify_hybrid_recall(&gold, &[candidate("answer-a", 1)], &["answer-a"]),
            "candidate_pool_incomplete"
        );
        assert_eq!(
            classify_hybrid_recall(
                &gold,
                &[candidate("answer-a", 1), candidate("answer-b", 11)],
                &["answer-a"]
            ),
            "fusion_or_top10_cutoff"
        );
        assert_eq!(
            classify_hybrid_recall(
                &gold,
                &[candidate("answer-a", 1), candidate("answer-b", 2)],
                &["answer-a", "answer-b"]
            ),
            "complete_top10_recall"
        );
    }
}
