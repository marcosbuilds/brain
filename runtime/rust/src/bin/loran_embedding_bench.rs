use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use brain_runtime::config::RuntimeConfig;
use brain_runtime::model::LocalEmbedder;
use serde::Serialize;

const SINGLE_RUNS: usize = 64;
const BATCH_SIZE: usize = 32;
const BATCH_RUNS: usize = 8;

#[derive(Serialize)]
struct Report {
    benchmark: &'static str,
    model: String,
    revision: String,
    execution: String,
    configured_threads: Option<String>,
    load_ms: u128,
    single: TimingSummary,
    batch: TimingSummary,
    batch_items_per_second: f64,
}

#[derive(Serialize)]
struct TimingSummary {
    runs: usize,
    p50_ms: f64,
    p95_ms: f64,
    mean_ms: f64,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("loran_embedding_bench: {error:#}");
        std::process::exit(2);
    }
}

fn run() -> Result<()> {
    let config = RuntimeConfig::from_env()?;
    let load_started = Instant::now();
    let mut embedder = LocalEmbedder::load(&config.embedding_model_dir)?;
    let load_ms = load_started.elapsed().as_millis();
    let identity = embedder.identity().clone();

    let items = (0..BATCH_SIZE)
        .map(|index| {
            format!(
                "Entrada sintética de memória {index}: reunião, preferência, projeto e recuperação contextual."
            )
        })
        .collect::<Vec<_>>();
    for item in items.iter().take(8) {
        embedder.encode(item)?;
    }
    for _ in 0..2 {
        let embeddings = embedder.encode_batch(&items)?;
        ensure!(
            embeddings.len() == BATCH_SIZE,
            "unexpected warmup batch size"
        );
    }

    let mut single_ms = Vec::with_capacity(SINGLE_RUNS);
    for index in 0..SINGLE_RUNS {
        let started = Instant::now();
        let embedding = embedder.encode(&items[index % items.len()])?;
        ensure!(
            embedding.len() == identity.dimensions,
            "unexpected vector size"
        );
        single_ms.push(started.elapsed());
    }

    let mut batch_ms = Vec::with_capacity(BATCH_RUNS);
    for _ in 0..BATCH_RUNS {
        let started = Instant::now();
        let embeddings = embedder.encode_batch(&items)?;
        ensure!(embeddings.len() == BATCH_SIZE, "unexpected batch size");
        batch_ms.push(started.elapsed());
    }

    let batch_total = batch_ms.iter().copied().sum::<Duration>();
    let batch_items = BATCH_SIZE * BATCH_RUNS;
    let report = Report {
        benchmark: "loran-local-embedding-v1",
        model: identity.model.into(),
        revision: identity.revision.into(),
        execution: identity.execution.into(),
        configured_threads: std::env::var("BRAIN_EMBEDDING_THREADS").ok(),
        load_ms,
        single: summarize(single_ms),
        batch: summarize(batch_ms),
        batch_items_per_second: batch_items as f64 / batch_total.as_secs_f64(),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn summarize(values: Vec<Duration>) -> TimingSummary {
    let mut milliseconds = values
        .iter()
        .map(Duration::as_secs_f64)
        .map(|seconds| seconds * 1000.0)
        .collect::<Vec<_>>();
    milliseconds.sort_by(f64::total_cmp);
    let total = milliseconds.iter().sum::<f64>();
    TimingSummary {
        runs: milliseconds.len(),
        p50_ms: percentile(&milliseconds, 0.50),
        p95_ms: percentile(&milliseconds, 0.95),
        mean_ms: total / milliseconds.len() as f64,
    }
}

fn percentile(values: &[f64], percentile: f64) -> f64 {
    let index = ((values.len().saturating_sub(1)) as f64 * percentile).round() as usize;
    values[index]
}
