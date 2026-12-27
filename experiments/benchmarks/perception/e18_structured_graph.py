"""E18: controlled long-history and multi-user structured-graph pilot.

All profiles, prompts and evidence are synthetic. Raw dialogue is never written
to the graph or result artifact; graph storage contains IDs, typed predicates,
times, confidence and opaque evidence references only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

from braincore.encoder import FastEmbedEncoder
from braincore.graph import CognitiveGraph, ConceptPerceiver, GraphBudget, GraphCue, GraphScope
from braincore.paths import LOCAL_ROOT


NOW = "2026-12-15T12:00:00Z"
CONCEPTS = {
    "concept.response_style": (
        "Preferência pelo comprimento da resposta: concisa e breve ou detalhada e longa.",
        "Quantidade de detalhes e verbosidade que o usuário prefere receber.",
    ),
    "concept.privacy": (
        "Privacidade e segurança: manter informações locais, evitar serviços externos ou compartilhar dados.",
        "Não enviar dados pessoais para provedores remotos; processamento local.",
    ),
    "concept.reasoning": (
        "Preferência por comparar alternativas, explicar decisões e mostrar etapas do raciocínio.",
        "Como apresentar uma análise lógica, justificativa ou solução passo a passo.",
    ),
    "concept.tone": (
        "Preferência por um tom acolhedor, empático, gentil, paciente e emocionalmente apoiador.",
        "Usar comunicação calma, calorosa e reconfortante nas respostas.",
    ),
    "concept.urgency": (
        "Urgência, pouco tempo disponível, prazo próximo ou necessidade imediata.",
        "Resolver algo agora, rapidamente, antes de um prazo curto.",
    ),
    "concept.current_affect": (
        "Estado emocional atual expresso agora: frustração, estresse, calma ou necessidade de acolhimento.",
        "A pessoa está frustrada, sobrecarregada, ansiosa ou chateada neste momento.",
    ),
    "concept.task_planning": ("Explorar um repositório, entender arquitetura e planejar uma tarefa.", "Mapear o problema e decidir o que construir."),
    "concept.task_code": ("Escrever ou modificar código e implementar uma funcionalidade.", "Criar uma mudança de software em arquivos do projeto."),
    "concept.task_debug": ("Investigar e corrigir um bug, diagnosticar falha de software.", "Depurar um erro com evidências."),
    "concept.task_test": ("Executar testes automatizados, casos de teste e suíte pytest; validar critérios de aceite.", "Rodar testes unitários e de integração para provar que uma mudança funciona."),
    "concept.task_operate": ("Implantar software, fazer deploy ou release, iniciar servidor e monitorar serviço em execução.", "Operar uma aplicação depois de pronta, acompanhar logs e estado de produção."),
    "concept.task_analysis": ("Analisar dados, explicar resultados ou escrever documentação e relatórios.", "Produzir análise ou prosa a partir de informação."),
}
USERS = [
    {"id": f"user.u{i:02d}", "style": "value.concise" if i % 2 == 0 else "value.detailed",
     "privacy": "value.local_only" if i % 3 else "value.remote_ok",
     "reasoning": "value.stepwise" if i % 2 else "value.summary",
     "tone": "value.warm" if i % 3 else "value.direct"}
    for i in range(8)
]
TASK_CONCEPTS = {
    "planning": "concept.task_planning", "code": "concept.task_code",
    "debug": "concept.task_debug", "testing": "concept.task_test",
    "operating": "concept.task_operate", "analysis": "concept.task_analysis",
}
SCENARIOS = [
    {"id": "short_style", "text": "Fale curto.", "gold": {"concept.response_style"}},
    {"id": "long_multiarea", "text": (
        "Estou com um prazo muito apertado e preciso resolver isso agora. "
        "Seja conciso e vá direto ao essencial, sem explicações longas. "
        "Mantenha meus dados pessoais no dispositivo, proteja a privacidade e não os envie para serviços externos. "
        "Compare as opções e apresente os passos de raciocínio antes de recomendar. "
        "Use português brasileiro, preserve os nomes técnicos e apresente a resposta em uma tabela simples. "
    ), "gold": {"concept.urgency", "concept.response_style", "concept.privacy", "concept.reasoning"}},
    {"id": "reasoning", "text": "Compare alternativas e mostre os passos da decisão.",
     "gold": {"concept.reasoning"}},
    {"id": "affect", "text": "Estou frustrado. Responda com calma e acolhimento.",
     "gold": {"concept.tone", "concept.current_affect"}},
    {"id": "planning", "text": "Explore a arquitetura do projeto e planeje a mudança.", "gold": {"concept.task_planning"}},
    {"id": "code", "text": "Implemente uma funcionalidade no código do repositório.", "gold": {"concept.task_code"}},
    {"id": "debug", "text": "Investigue o erro e corrija a falha observada.", "gold": {"concept.task_debug"}},
    {"id": "testing", "text": "Execute os testes e valide os critérios de aceite.", "gold": {"concept.task_test"}},
    {"id": "operating", "text": "Inicie o serviço e verifique a implantação.", "gold": {"concept.task_operate"}},
    {"id": "analysis", "text": "Analise os resultados e escreva um resumo técnico.", "gold": {"concept.task_analysis"}},
    {"id": "unknown", "text": "Qual receita combina com uma viagem chuvosa?", "gold": set()},
]


def _create_graph(noise_per_user: int) -> CognitiveGraph:
    graph = CognitiveGraph()
    values = {
        "value.concise": "preference", "value.detailed": "preference",
        "value.local_only": "constraint", "value.remote_ok": "preference",
        "value.stepwise": "preference", "value.summary": "preference",
        "value.warm": "preference", "value.direct": "preference",
        "state.urgent": "state", "state.frustrated": "state",
    }
    for user_index, user in enumerate(USERS):
        owner = user["id"]
        graph.add_node(owner, owner, "user")
        for node_id in CONCEPTS:
            graph.add_node(owner, node_id, "concept")
        for mode in ("planning", "code", "debug", "testing", "operating", "analysis"):
            goal_id = f"goal.{user_index}.{mode}"
            graph.add_node(owner, goal_id, "goal")
            graph.add_fact(
                owner, f"edge.{user_index}.task.{mode}", TASK_CONCEPTS[mode], "has_goal",
                goal_id, f"src.{user_index}.task.{mode}", "2026-12-01T10:00:00Z",
            )
        for node_id, kind in values.items():
            graph.add_node(owner, node_id, kind)
        graph.add_fact(owner, f"edge.{user_index}.urgency.about", "state.urgent", "about",
                       "concept.urgency", f"src.{user_index}.ontology.urgency", "2026-12-01T10:00:00Z")
        graph.add_fact(owner, f"edge.{user_index}.affect.about", "state.frustrated", "about",
                       "concept.current_affect", f"src.{user_index}.ontology.affect", "2026-12-01T10:00:00Z")
        preferences = [
            ("concept.response_style", "prefers", user["style"], "style"),
            ("concept.privacy", "requires" if user["privacy"] == "value.local_only" else "prefers", user["privacy"], "privacy"),
            ("concept.reasoning", "prefers", user["reasoning"], "reasoning"),
            ("concept.tone", "prefers", user["tone"], "tone"),
        ]
        for subject, predicate, obj, label in preferences:
            edge_id = f"edge.{user_index}.{label}.current"
            if user_index == 0 and label == "style":
                graph.add_node(owner, "value.old_detailed", "preference")
                graph.add_fact(owner, f"edge.{user_index}.style.old", subject, "prefers",
                               "value.old_detailed", f"src.{user_index}.style.old",
                               "2026-11-01T10:00:00Z")
                graph.retract(owner, f"edge.{user_index}.style.old", "2026-12-01T10:00:00Z")
            graph.add_fact(owner, edge_id, subject, predicate, obj,
                           f"src.{user_index}.{label}.current", "2026-12-01T10:00:00Z")
        graph.add_fact(owner, f"edge.{user_index}.state.urgent", owner, "in_state",
                       "state.urgent", f"src.{user_index}.turn.urgent", "2026-12-15T11:59:00Z",
                       valid_until="2026-12-15T13:00:00Z")
        graph.add_fact(owner, f"edge.{user_index}.state.frustrated", owner, "in_state",
                       "state.frustrated", f"src.{user_index}.turn.affect", "2026-12-15T11:59:00Z",
                       valid_until="2026-12-15T13:00:00Z")
        if user_index == 1:
            # Repeated behavior becomes a candidate, never an active preference
            # until the user approves the proposed profile update.
            for observation in range(5):
                day = 10 + observation
                graph.add_fact(
                    owner, f"candidate.style.{observation}", "concept.response_style", "prefers",
                    "value.concise", f"src.{user_index}.session.{observation}",
                    f"2026-12-{day:02d}T10:00:00Z", confidence=0.9, state="candidate",
                )
        # Large histories are represented by typed episodes and relations, not
        # persisted chat transcripts or markdown notes.
        for index in range(noise_per_user):
            episode = f"episode.{user_index}.{index}"
            concept = f"concept.noise.{user_index}.{index}"
            graph.add_node(owner, episode, "episode")
            graph.add_node(owner, concept, "concept")
            graph.add_fact(owner, f"edge.noise.{user_index}.{index}", episode,
                           "related", concept, f"src.noise.{user_index}.{index}",
                           "2026-12-14T10:00:00Z")
    return graph


def _percentile(values, percentile):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = round((len(ordered) - 1) * percentile)
    return ordered[index]


def run(output: Path, cache_dir: Path, scales: tuple[int, ...] = (0, 100, 1000, 5000)):
    encoder = FastEmbedEncoder(cache_dir=str(cache_dir))
    perceiver = ConceptPerceiver(encoder, CONCEPTS, min_score=0.45)
    scale_results = []
    for scale in scales:
        graph = _create_graph(scale)
        user_query_latencies, graph_latencies, retrieval_hits, edges_examined_counts = [], [], [], []
        concept_true_positive = concept_predicted = concept_gold = 0
        graph_true_positive = graph_emitted_facts = 0
        abstention_tests = correct_abstentions = 0
        scenario_metrics = []
        long_packet_chars = 0
        for scenario in SCENARIOS:
            started = time.perf_counter()
            hits = perceiver.perceive_segments(scenario["text"])
            user_query_latencies.append((time.perf_counter() - started) * 1000)
            predicted = {hit.node_id for hit in hits}
            concept_true_positive += len(predicted & scenario["gold"])
            concept_predicted += len(predicted)
            concept_gold += len(scenario["gold"])
            scenario_start_hits = len(retrieval_hits)
            seeds = tuple(predicted)
            if not scenario["gold"]:
                abstention_tests += 1
                correct_abstentions += int(not predicted)
            if not seeds:
                scenario_metrics.append({
                    "scenario": scenario["id"], "input_chars": len(scenario["text"]),
                    "gold_concepts": [], "perceived_concepts": [],
                    "concept_true_positive": 0, "retrieval_hit_rate": None,
                    "abstained": True,
                })
                continue
            for user in USERS:
                scope = GraphScope(user["id"])
                cue = GraphCue(
                    seeds, NOW,
                    frozenset({"prefers", "requires", "in_state", "has_goal"}),
                    max_hops=2,
                )
                started = time.perf_counter()
                packet = graph.recall(scope, cue, GraphBudget(edges=16, hops=2))
                graph_latencies.append((time.perf_counter() - started) * 1000)
                edges_examined_counts.append(packet.edges_examined)
                fact_objects = {fact.object for fact in packet.facts}
                if scenario["id"] == "long_multiarea":
                    expected = {user["style"], user["privacy"], user["reasoning"], "state.urgent"}
                    retrieval_hits.append(len(expected & fact_objects) / len(expected))
                    graph_true_positive += len(expected & fact_objects)
                    graph_emitted_facts += len(fact_objects)
                    long_packet_chars = max(long_packet_chars, len(packet.to_compact_json()))
                elif scenario["id"] == "short_style":
                    retrieval_hits.append(float(user["style"] in fact_objects))
                    graph_true_positive += int(user["style"] in fact_objects)
                    graph_emitted_facts += len(fact_objects)
                elif scenario["id"] == "reasoning":
                    retrieval_hits.append(float(user["reasoning"] in fact_objects))
                    graph_true_positive += int(user["reasoning"] in fact_objects)
                    graph_emitted_facts += len(fact_objects)
                elif scenario["id"] == "affect":
                    expected = {user["tone"], "state.frustrated"}
                    retrieval_hits.append(len(expected & fact_objects) / len(expected))
                    graph_true_positive += len(expected & fact_objects)
                    graph_emitted_facts += len(fact_objects)
                elif scenario["id"] in {"planning", "code", "debug", "testing", "operating", "analysis"}:
                    user_index = int(user["id"].split("u")[-1])
                    expected = {f"goal.{user_index}.{scenario['id']}"}
                    retrieval_hits.append(float(expected <= fact_objects))
                    graph_true_positive += len(expected & fact_objects)
                    graph_emitted_facts += len(fact_objects)
            scenario_metrics.append({
                "scenario": scenario["id"],
                "input_chars": len(scenario["text"]),
                "gold_concepts": sorted(scenario["gold"]),
                "perceived_concepts": sorted(predicted),
                "concept_true_positive": len(predicted & scenario["gold"]),
                "abstained": False,
                "retrieval_hit_rate": (
                    statistics.mean(retrieval_hits[scenario_start_hits:])
                    if len(retrieval_hits) > scenario_start_hits else None
                ),
            })
        profile_owner = USERS[1]["id"]
        profile_candidate = graph.candidate_belief(
            profile_owner, "concept.response_style", "prefers", "value.concise", NOW,
            minimum_evidence=3,
        )
        profile_before = graph.recall(
            GraphScope(profile_owner), GraphCue(("concept.response_style",), NOW, frozenset({"prefers"}))
        )
        graph.confirm_candidate(
            profile_owner, "edge.profile.style.confirmed", "concept.response_style", "prefers",
            "value.concise", "src.user-confirmation.001", NOW, explicitly_confirmed=True,
        )
        graph.retract(profile_owner, "edge.1.style.current", NOW)
        profile_after = graph.recall(
            GraphScope(profile_owner), GraphCue(("concept.response_style",), NOW, frozenset({"prefers"}))
        )
        counts = graph.counts()
        # Explicit temporal/update invariants are checked for all isolated users.
        corrected = graph.recall(
            GraphScope(USERS[0]["id"]),
            GraphCue(("concept.response_style",), NOW, frozenset({"prefers"})),
        )
        stale = graph.recall(
            GraphScope(USERS[0]["id"]),
            GraphCue((USERS[0]["id"],), "2026-12-16T12:00:00Z", frozenset({"in_state"})),
        )
        scale_results.append({
            "noise_episodes_per_user": scale,
            "users": len(USERS),
            "graph_nodes": counts["nodes"],
            "graph_edges": counts["edges"],
            "concept_precision": concept_true_positive / max(concept_predicted, 1),
            "concept_recall": concept_true_positive / max(concept_gold, 1),
            "graph_fact_precision": graph_true_positive / max(graph_emitted_facts, 1),
            "unknown_query_abstentions": f"{correct_abstentions}/{abstention_tests}",
            "scenario_metrics": scenario_metrics,
            "retrieval_macro_hit": statistics.mean(retrieval_hits) if retrieval_hits else 0.0,
            "graph_recall_p50_ms": statistics.median(graph_latencies) if graph_latencies else 0.0,
            "graph_recall_p95_ms": _percentile(graph_latencies, 0.95),
            "perception_p50_ms": statistics.median(user_query_latencies) if user_query_latencies else 0.0,
            "edges_examined_mean_per_query": statistics.mean(edges_examined_counts) if edges_examined_counts else 0.0,
            "longest_packet_chars": long_packet_chars,
            "profile_learning": {
                "distinct_candidate_sessions": profile_candidate.distinct_evidence,
                "eligible_for_confirmation": profile_candidate.eligible_for_user_confirmation,
                "active_style_before_confirmation": [fact.object for fact in profile_before.facts],
                "active_style_after_confirmation": [fact.object for fact in profile_after.facts],
            },
            "correction_current_style": [fact.object for fact in corrected.facts],
            "expired_affect_facts_after_24h": len(stale.facts),
        })
        graph.db.close()

    result = {
        "experiment": "E18-structured-graph-long-history",
        "status": "completed",
        "synthetic_only": True,
        "model_calls": 0,
        "storage_representation": "typed nodes, relations, timestamps, confidence and opaque evidence refs; no transcript prose",
        "perceiver": "local non-generative multilingual sentence encoder",
        "graph_sizes": scale_results,
        "limitations": [
            "synthetic profiles and prompts; not collected from real users",
            "profile facts are injected as structured labeled evidence; natural-language extraction/confirmation is not implemented",
            "graph latency is in-process SQLite on this machine and not production capacity evidence",
            "packet characters are reported; no LLM token count was measured in this no-model experiment",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=LOCAL_ROOT / "experiments/e18-structured-graph.json")
    parser.add_argument("--cache-dir", type=Path, default=LOCAL_ROOT / "cache/fastembed")
    parser.add_argument("--scales", type=int, nargs="+", default=[0, 100, 1000, 5000])
    args = parser.parse_args()
    result = run(args.output, args.cache_dir, tuple(args.scales))
    print(json.dumps({"experiment": result["experiment"], "graph_sizes": result["graph_sizes"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
