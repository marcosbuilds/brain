"""E16: encoder + associative Brain retrieval versus lexical retrieval.

This experiment sends no network requests except the first local model download
performed by FastEmbed. It stores only aggregate metrics in the output file.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

from experiments.baselines.v04.brain.associative import AssociativeMemory, FastEmbedEncoder
from experiments.baselines.v04.brain.core import Budget, Scope, Store, lexical, pack


NOW = "2026-12-15T12:00:00Z"
RECORDS = [
    ("e01", "O software do caso usa SQLite para guardar conversas no protótipo."),
    ("e02", "O PC precisa aprovar um novo dispositivo antes de autorizar a conexão."),
    ("e03", "Uma memória pessoal só pode ser gravada depois de confirmação explícita."),
    ("e04", "O modelo remoto recebe a mensagem atual, sem histórico privado do usuário."),
    ("e05", "O Qwen local pode receber histórico e memórias confirmadas do usuário."),
    ("e06", "A sessão de um dispositivo expira depois de trinta dias."),
    ("e07", "Apagar a conversa não remove uma memória pessoal confirmada separadamente."),
    ("e08", "O sistema separa o instante em que um evento foi observado do instante em que ocorreu."),
    ("e09", "O PolicyIR escolhe a estratégia de recuperação a partir de estado simbólico."),
    ("d01", "O frontend usa uma superfície estática e assets de aquarela."),
    ("d02", "A marca usa dois acentos sobre um canvas preto."),
    ("d03", "O agente Windows mantém a aprovação final no computador pessoal."),
    ("d04", "O navegador pode carregar a lista paginada de conversas."),
    ("d05", "O gateway mantém sessões de dispositivos autorizados."),
    ("d06", "O calendário pode possuir ocorrências que atravessam a meia-noite."),
    ("d07", "A memória possui fontes habilitadas e revogáveis."),
    ("d08", "O sistema pode registrar uma tarefa sintética para uma pesquisa."),
    ("d09", "O pacote de evidências pode ter limite de itens e caracteres."),
    ("d10", "A interface apresenta estados de conexão honestos."),
]
CASES = [
    ("c01", "Qual banco guarda as conversas durante o protótipo?", {"e01"}),
    ("c02", "Quem dá o aval para um aparelho novo conectar?", {"e02"}),
    ("c03", "Em que momento uma lembrança pessoal pode ser persistida?", {"e03"}),
    ("c04", "Que parte do contexto privado não deve ir para o provedor externo?", {"e04"}),
    ("c05", "Qual modelo pode ler as memórias privadas confirmadas?", {"e05"}),
    ("c06", "Quando a autorização de um dispositivo perde a validade?", {"e06"}),
    ("c07", "Excluir uma conversa também apaga uma lembrança confirmada?", {"e07"}),
    ("c08", "Como diferenciar a descoberta de um evento da hora em que ele aconteceu?", {"e08"}),
    ("c09", "Qual mecanismo escolhe o braço de recuperação?", {"e09"}),
]


def _store() -> Store:
    store = Store()
    store.source("synthetic", "fixture")
    for index, (eid, text) in enumerate(RECORDS):
        store.put("synthetic", eid, "brain", "fact", text, "fixture", f"2026-12-15T10:{index:02d}:00Z")
    return store


def _lexical(store, scope, query, budget):
    rows = store.visible(scope, NOW)
    scores = lexical(query, rows)
    ordered = sorted(scores, key=lambda eid: (-scores[eid], eid))[: budget.items]
    return ordered, len(json.dumps(pack(rows, ordered, budget), ensure_ascii=False, separators=(",", ":")))


def _metrics(rows):
    total = len(rows)
    return {
        "cases": total,
        "hit_at_1": sum(row["hit_at_1"] for row in rows) / total,
        "hit_at_3": sum(row["hit_at_3"] for row in rows) / total,
        "macro_precision_at_3": sum(row["precision_at_3"] for row in rows) / total,
        "macro_recall_at_3": sum(row["recall_at_3"] for row in rows) / total,
        "mean_context_chars": sum(row["context_chars"] for row in rows) / total,
        "median_latency_ms": sorted(row["latency_ms"] for row in rows)[total // 2],
    }


def run(output: Path, cache_dir: Path):
    store = _store()
    scope = Scope("synthetic", frozenset({"brain"}), personal=False)
    budget = Budget(chars=900, steps=20, depth=2, items=3)

    methods = defaultdict(list)
    for case_id, query, gold in CASES:
        started = time.perf_counter()
        selected, chars = _lexical(store, scope, query, budget)
        latency_ms = (time.perf_counter() - started) * 1000
        methods["lexical"].append({
            "case": case_id, "selected": selected, "gold": sorted(gold),
            "hit_at_1": bool(selected and selected[0] in gold),
            "hit_at_3": bool(set(selected) & gold),
            "precision_at_3": len(set(selected) & gold) / max(len(selected), 1),
            "recall_at_3": len(set(selected) & gold) / len(gold),
            "context_chars": chars, "latency_ms": latency_ms,
        })

    encoder = FastEmbedEncoder(cache_dir=str(cache_dir))
    memory = AssociativeMemory(store, encoder)
    for case_id, query, gold in CASES:
        started = time.perf_counter()
        packet = memory.retrieve(scope, query, NOW, budget)
        latency_ms = (time.perf_counter() - started) * 1000
        selected = [item.id for item in packet.fragments]
        methods["hybrid_encoder"].append({
            "case": case_id, "selected": selected, "gold": sorted(gold),
            "hit_at_1": bool(selected and selected[0] in gold),
            "hit_at_3": bool(set(selected) & gold),
            "precision_at_3": len(set(selected) & gold) / max(len(selected), 1),
            "recall_at_3": len(set(selected) & gold) / len(gold),
            "context_chars": packet.context_chars, "latency_ms": latency_ms,
            "coherence": packet.coherence,
        })

    result = {
        "experiment": "E16-associative-memory",
        "status": "completed",
        "synthetic_only": True,
        "encoder": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "encoder_mode": "local_non_generative",
        "records": len(RECORDS),
        "cases": len(CASES),
        "budget": {"items": budget.items, "chars": budget.chars},
        "metrics": {name: _metrics(rows) for name, rows in methods.items()},
        "detail": {name: rows for name, rows in methods.items()},
        "llm_calls": 0,
        "llm_tokens": 0,
        "limitations": [
            "synthetic fixture, not a holdout benchmark",
            "retrieval quality is measured before answer generation",
            "embedding download/inference cost is not converted into LLM tokens",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    local_root = Path(__file__).resolve().parents[4] / "local"
    parser.add_argument("--output", type=Path, default=local_root / "experiments/e16-associative-memory.json")
    parser.add_argument("--cache-dir", type=Path, default=local_root / "cache/fastembed")
    args = parser.parse_args()
    result = run(args.output, args.cache_dir)
    print(json.dumps({"experiment": result["experiment"], "metrics": result["metrics"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
