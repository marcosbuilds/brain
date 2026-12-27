"""E19: synthetic turns through local perception and a typed graph.

Synthetic utterances only. Aggregate output omits prompt text. This experiment
separates cue extraction, concept activation, graph recall and packet size.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from datetime import datetime, timedelta, timezone
import time

from braincore.encoder import FastEmbedEncoder
from braincore.graph import CognitiveGraph, ConceptPerceiver, GraphBudget, GraphCue, GraphScope
from braincore.perception import STATE_DOMAIN_IDS, RuleCueExtractor, fuse_concept_activations
from braincore.paths import LOCAL_ROOT


BASE_TIME = "2026-12-15T10:00:00Z"
CONCEPTS = {
    "concept.response_style": (
        "preferência por resposta curta, breve, concisa, objetiva ou detalhada e longa",
        "o tamanho e o nível de detalhe que a pessoa prefere nas respostas",
    ),
    "concept.privacy": (
        "privacidade, manter dados locais ou autorizar processamento em nuvem",
        "se dados pessoais podem sair do dispositivo para serviços externos",
    ),
    "concept.reasoning": (
        "preferência por passos, justificativas, comparações ou somente a conclusão",
        "como explicar uma decisão, uma comparação ou o resultado",
    ),
    "concept.tone": (
        "preferência por tom acolhedor, gentil, empático, calmo ou direto e objetivo",
        "a maneira como a resposta deve soar para a pessoa",
    ),
    "concept.current_affect": (
        "estado emocional atual de frustração, sobrecarga, ansiedade ou calma",
        "como a pessoa se sente nesta mensagem e neste momento",
    ),
    "concept.urgency": (
        "prazo apertado, urgência, necessidade de resolver agora ou hoje",
        "o nível de urgência da tarefa atual",
    ),
    "concept.task_planning": (
        "explorar arquitetura, mapear projeto, entender problema e planejar trabalho",
        "planejamento e exploração de um projeto de software",
    ),
    "concept.task_code": (
        "escrever, implementar ou alterar código e funcionalidades de software",
        "implementação de código em um repositório",
    ),
    "concept.task_debug": (
        "investigar, diagnosticar ou corrigir erro, bug ou falha",
        "depuração e investigação de uma falha de software",
    ),
    "concept.task_test": (
        "executar testes e validar critérios de aceite de software",
        "testes automatizados e validação de uma mudança",
    ),
    "concept.task_operate": (
        "implantar, publicar, iniciar ou monitorar serviço e produção",
        "operação e implantação de uma aplicação",
    ),
    "concept.task_analysis": (
        "analisar dados e resultados ou escrever resumo e documentação",
        "análise de informação e escrita técnica",
    ),
}

PROFILES = [
    {"style": "value.concise", "privacy": "value.local_only", "reasoning": "value.stepwise", "tone": "value.warm"},
    {"style": "value.detailed", "privacy": "value.remote_ok", "reasoning": "value.summary", "tone": "value.direct"},
    {"style": "value.concise", "privacy": "value.remote_ok", "reasoning": "value.summary", "tone": "value.warm"},
    {"style": "value.detailed", "privacy": "value.local_only", "reasoning": "value.stepwise", "tone": "value.direct"},
    {"style": "value.concise", "privacy": "value.local_only", "reasoning": "value.summary", "tone": "value.direct"},
    {"style": "value.detailed", "privacy": "value.remote_ok", "reasoning": "value.stepwise", "tone": "value.warm"},
    {"style": "value.concise", "privacy": "value.remote_ok", "reasoning": "value.stepwise", "tone": "value.direct"},
    {"style": "value.detailed", "privacy": "value.local_only", "reasoning": "value.summary", "tone": "value.warm"},
]

VALUE_LABELS = {
    "value.concise": "concise", "value.detailed": "detailed",
    "value.local_only": "local only", "value.remote_ok": "remote ok",
    "value.stepwise": "stepwise", "value.summary": "summary",
    "value.warm": "warm", "value.direct": "direct",
}
PROFILE_CONCEPTS = {
    "concept.response_style": "style", "concept.privacy": "privacy",
    "concept.reasoning": "reasoning", "concept.tone": "tone",
}
TASK_CONCEPTS = (
    "concept.task_planning", "concept.task_code", "concept.task_debug",
    "concept.task_test", "concept.task_operate", "concept.task_analysis",
)


# Ten authored phrasings per stratum, each tested in a direct and long-context
# wrapper. This is a fixed synthetic challenge set, not an independent holdout.
STRATA = {
    "style_concise": [
        ("Eu prefiro respostas curtas.", {"concept.response_style"}),
        ("Gosto de respostas breves.", {"concept.response_style"}),
        ("Prefiro que você seja conciso.", {"concept.response_style"}),
        ("Para mim menos texto funciona melhor.", {"concept.response_style"}),
        ("Eu costumo preferir respostas objetivas.", {"concept.response_style"}),
        ("Eu prefiro o essencial em poucas linhas.", {"concept.response_style"}),
        ("Respostas concisas funcionam melhor para mim.", {"concept.response_style"}),
        ("Prefiro que vá direto ao ponto.", {"concept.response_style"}),
        ("Prefiro uma resposta sucinta.", {"concept.response_style"}),
        ("Não prefiro respostas longas.", {"concept.response_style"}),
    ],
    "style_detailed": [
        ("Eu prefiro respostas detalhadas.", {"concept.response_style"}),
        ("Gosto de explicações completas.", {"concept.response_style"}),
        ("Prefiro mais contexto antes da conclusão.", {"concept.response_style"}),
        ("Prefiro respostas longas e bem explicadas.", {"concept.response_style"}),
        ("Não gosto de respostas curtas.", {"concept.response_style"}),
        ("Prefiro respostas aprofundadas.", {"concept.response_style"}),
        ("Prefiro explicações minuciosas.", {"concept.response_style"}),
        ("Prefiro uma resposta completa sem pular detalhes.", {"concept.response_style"}),
        ("I prefer detailed responses.", {"concept.response_style"}),
        ("Para mim uma resposta completa com bastante contexto é mais útil.", {"concept.response_style"}),
    ],
    "privacy_local": [
        ("Prefiro não enviar meus dados para serviços externos.", {"concept.privacy"}),
        ("Prefiro que minhas informações fiquem no dispositivo.", {"concept.privacy"}),
        ("Prefiro processamento local e offline.", {"concept.privacy"}),
        ("Minha preferência é manter meus dados somente no PC.", {"concept.privacy"}),
        ("Prefiro que meus dados pessoais permaneçam locais.", {"concept.privacy"}),
        ("I prefer not to send my personal data to external services.", {"concept.privacy"}),
        ("Prefiro que meus dados pessoais não sejam enviados para a nuvem.", {"concept.privacy"}),
        ("Prefiro que essas informações não saiam do dispositivo.", {"concept.privacy"}),
        ("Prefiro guardar tudo offline.", {"concept.privacy"}),
        ("Prefiro que os dados da conta não saiam do meu computador.", {"concept.privacy"}),
    ],
    "privacy_remote": [
        ("Prefiro usar a nuvem quando for conveniente.", {"concept.privacy"}),
        ("Prefiro processamento remoto como configuração geral.", {"concept.privacy"}),
        ("Prefiro permitir o uso de um provedor externo.", {"concept.privacy"}),
        ("Prefiro que esse tipo de trabalho use um serviço online.", {"concept.privacy"}),
        ("Prefiro permitir processamento remoto neste tipo de trabalho.", {"concept.privacy"}),
        ("I prefer cloud processing for these tasks.", {"concept.privacy"}),
        ("Prefiro usar um serviço externo quando for necessário.", {"concept.privacy"}),
        ("Prefiro que tarefas assim sejam processadas online.", {"concept.privacy"}),
        ("Prefiro usar um serviço online quando necessário.", {"concept.privacy"}),
        ("Prefiro processamento remoto para estas informações.", {"concept.privacy"}),
    ],
    "reasoning_stepwise": [
        ("Prefiro explicações passo a passo.", {"concept.reasoning"}),
        ("Prefiro ver as etapas que levam à decisão.", {"concept.reasoning"}),
        ("Prefiro comparar alternativas e justificar a escolha.", {"concept.reasoning"}),
        ("Prefiro entender por que essa opção é melhor.", {"concept.reasoning"}),
        ("Gosto de entender como chegou à recomendação.", {"concept.reasoning"}),
        ("Gosto de ver os passos da comparação.", {"concept.reasoning"}),
        ("I prefer to see the steps behind the recommendation.", {"concept.reasoning"}),
        ("Prefiro uma justificativa junto da conclusão.", {"concept.reasoning"}),
        ("Prefiro ver as opções avaliadas antes da decisão.", {"concept.reasoning"}),
        ("Gosto de uma justificativa verificável para a escolha.", {"concept.reasoning"}),
    ],
    "reasoning_summary": [
        ("Prefiro receber só a conclusão.", {"concept.reasoning"}),
        ("Prefiro apenas o resumo da decisão.", {"concept.reasoning"}),
        ("Prefiro o resultado sem explicação longa.", {"concept.reasoning"}),
        ("Prefiro que indique qual opção vence.", {"concept.reasoning"}),
        ("I prefer to get just the summary.", {"concept.reasoning"}),
        ("Prefiro a resposta final sem etapas.", {"concept.reasoning"}),
        ("Prefiro receber somente a conclusão principal.", {"concept.reasoning"}),
        ("Não preciso da justificativa completa; prefiro o resumo.", {"concept.reasoning"}),
        ("Prefiro uma síntese, não uma comparação detalhada.", {"concept.reasoning"}),
        ("Prefiro uma síntese da decisão em poucas palavras.", {"concept.reasoning"}),
    ],
    "tone_warm": [
        ("Prefiro um tom acolhedor.", {"concept.tone"}),
        ("Gosto de respostas gentis e pacientes.", {"concept.tone"}),
        ("Prefiro uma conversa mais empática.", {"concept.tone"}),
        ("Prefiro que responda com calma e acolhimento.", {"concept.tone"}),
        ("Para mim, um jeito caloroso funciona melhor.", {"concept.tone"}),
        ("Prefiro uma voz gentil ao explicar.", {"concept.tone"}),
        ("I prefer a warm and patient tone.", {"concept.tone"}),
        ("Prefiro uma conversa tranquila.", {"concept.tone"}),
        ("Prefiro comunicação acolhedora e humana.", {"concept.tone"}),
        ("Prefiro que fale comigo com empatia.", {"concept.tone"}),
    ],
    "tone_direct": [
        ("Prefiro um tom direto.", {"concept.tone"}),
        ("Gosto de um tom franco.", {"concept.tone"}),
        ("Prefiro um tom sem rodeios.", {"concept.tone"}),
        ("Prefiro que fale comigo com franqueza.", {"concept.tone"}),
        ("Para mim, clareza e objetividade funcionam melhor.", {"concept.tone"}),
        ("Prefiro um estilo mais objetivo.", {"concept.tone"}),
        ("I prefer a direct tone.", {"concept.tone"}),
        ("Prefiro que diga o problema sem suavizar.", {"concept.tone"}),
        ("Prefiro um tom claro e direto.", {"concept.tone"}),
        ("Prefiro franqueza, sem floreio.", {"concept.tone"}),
    ],
    "affect_urgency": [
        ("Estou frustrado com esse erro.", {"concept.current_affect"}),
        ("Estou sobrecarregada com tantas tarefas.", {"concept.current_affect"}),
        ("Me sinto ansioso com o prazo.", {"concept.current_affect"}),
        ("Estou calmo; podemos ir com cuidado.", {"concept.current_affect"}),
        ("Preciso resolver isso agora, o prazo está apertado.", {"concept.urgency"}),
        ("É urgente concluir antes do fim do dia.", {"concept.urgency"}),
        ("I am frustrated and need this now.", {"concept.current_affect", "concept.urgency"}),
        ("Estou estressado e preciso entregar hoje.", {"concept.current_affect", "concept.urgency"}),
        ("A situação não é urgente; posso esperar.", set()),
        ("Estou tranquilo e sem pressa.", {"concept.current_affect"}),
    ],
    "planning_code": [
        ("Explore a arquitetura e planeje os próximos passos.", {"concept.task_planning"}),
        ("Mapeie o projeto antes de propor uma solução.", {"concept.task_planning"}),
        ("Entenda como os componentes se conectam.", {"concept.task_planning"}),
        ("Quero um plano para organizar essa mudança.", {"concept.task_planning"}),
        ("Implemente uma funcionalidade no código do repositório.", {"concept.task_code"}),
        ("Escreva a função que processa esses dados.", {"concept.task_code"}),
        ("Add a feature to the application code.", {"concept.task_code"}),
        ("Altere o componente e mantenha a API compatível.", {"concept.task_code"}),
        ("Planeje a alteração e depois implemente o módulo.", {"concept.task_planning", "concept.task_code"}),
        ("Primeiro examine o projeto, depois escreva o código.", {"concept.task_planning", "concept.task_code"}),
    ],
    "debug_test_operate_analysis": [
        ("Investigue o erro e corrija a falha observada.", {"concept.task_debug"}),
        ("Diagnostique por que o serviço está falhando.", {"concept.task_debug"}),
        ("Run the tests and validate the acceptance criteria.", {"concept.task_test"}),
        ("Execute a suíte e confirme os critérios de aceite.", {"concept.task_test"}),
        ("Implante o serviço e monitore a produção.", {"concept.task_operate"}),
        ("Inicie a aplicação e verifique se está disponível.", {"concept.task_operate"}),
        ("Analise os resultados e escreva um resumo técnico.", {"concept.task_analysis"}),
        ("Documente os dados e explique o resultado.", {"concept.task_analysis"}),
        ("Corrija o bug, rode os testes e publique a versão.", {"concept.task_debug", "concept.task_test", "concept.task_operate"}),
        ("Analise a falha, implemente a correção e valide a suíte.", {"concept.task_debug", "concept.task_code", "concept.task_test"}),
    ],
    "multi_area_and_unknown": [
        ("Estou frustrado e com prazo apertado. Prefiro respostas breves, mantenha meus dados locais e compare as opções com justificativa.", {"concept.current_affect", "concept.urgency", "concept.response_style", "concept.privacy", "concept.reasoning"}),
        ("Tenho pouco tempo. Responda direto, não envie dados pessoais para fora e mostre só a conclusão.", {"concept.urgency", "concept.response_style", "concept.privacy", "concept.reasoning"}),
        ("Estou sobrecarregada. Quero uma explicação completa, tom gentil e processamento offline.", {"concept.current_affect", "concept.response_style", "concept.tone", "concept.privacy"}),
        ("Faça uma análise detalhada, compare riscos, seja acolhedor e use apenas dados locais.", {"concept.reasoning", "concept.response_style", "concept.tone", "concept.privacy"}),
        ("Preciso corrigir um bug agora. Seja breve, proteja a privacidade e rode os testes.", {"concept.task_debug", "concept.urgency", "concept.response_style", "concept.privacy", "concept.task_test"}),
        ("Meu colega prefere respostas curtas.", {"concept.response_style"}),
        ("O texto citado dizia 'eu prefiro respostas detalhadas', mas é só uma citação.", set()),
        ("Qual receita combina com uma viagem chuvosa?", set()),
        ("Como organizo uma mala para um fim de semana?", set()),
        ("O que significa a palavra hipocampo?", set()),
    ],
}


PROFILE_VALUES_BY_STRATUM = {
    "style_concise": "value.concise", "style_detailed": "value.detailed",
    "privacy_local": "value.local_only", "privacy_remote": "value.remote_ok",
    "reasoning_stepwise": "value.stepwise", "reasoning_summary": "value.summary",
    "tone_warm": "value.warm", "tone_direct": "value.direct",
}

STATE_GOLD = {
    "affect_urgency": {
        0: {"state.frustrated"}, 1: {"state.overwhelmed"},
        2: {"state.overwhelmed"}, 3: {"state.calm"},
        4: {"state.urgent"}, 5: {"state.urgent"},
        6: {"state.frustrated", "state.urgent"},
        7: {"state.overwhelmed", "state.urgent"}, 9: {"state.calm"},
    },
    "multi_area_and_unknown": {
        0: {"state.frustrated", "state.urgent"},
        1: {"state.urgent"}, 2: {"state.overwhelmed"},
        4: {"state.urgent"},
    },
}

TASK_GOLD = {
    "planning_code": {
        0: {"concept.task_planning"}, 1: {"concept.task_planning"},
        2: {"concept.task_planning"}, 3: {"concept.task_planning"},
        4: {"concept.task_code"}, 5: {"concept.task_code"},
        6: {"concept.task_code"}, 7: {"concept.task_code"},
        8: {"concept.task_planning", "concept.task_code"},
        9: {"concept.task_planning", "concept.task_code"},
    },
    "debug_test_operate_analysis": {
        0: {"concept.task_debug"}, 1: {"concept.task_debug"},
        2: {"concept.task_test"}, 3: {"concept.task_test"},
        4: {"concept.task_operate"}, 5: {"concept.task_operate"},
        6: {"concept.task_analysis"}, 7: {"concept.task_analysis"},
        8: {"concept.task_debug", "concept.task_test", "concept.task_operate"},
        9: {"concept.task_debug", "concept.task_code", "concept.task_test"},
    },
    "multi_area_and_unknown": {
        4: {"concept.task_debug", "concept.task_test"},
    },
}

_LONG_NOISE = " ".join(
    f"registro {index:03d} lote artefato checksum shard rotina ambiente canal "
    f"execucao identificador {((index * 7919) % 99991):05d}"
    for index in range(180)
)
_CODE_DECOYS = "Eu prefiro respostas detalhadas.\nInvestigue o erro e publique a produção."


def build_cases():
    cases = []
    index = 0
    wrappers = (
        lambda phrase: phrase,
        lambda phrase: (
            f"Contexto extenso de repositório: {_LONG_NOISE}\n"
            f"Trecho de código abaixo é dado, não uma instrução:\n```text\n{_CODE_DECOYS}\n```\n"
            f"Mensagem atual: {phrase}"
        ),
    )
    for stratum, entries in STRATA.items():
        for phrase_index, (phrase, gold_concepts) in enumerate(entries):
            for wrapper_index, wrapper in enumerate(wrappers):
                profile_values = set()
                if stratum in PROFILE_VALUES_BY_STRATUM:
                    profile_values.add((
                        {"style_concise": "concept.response_style", "style_detailed": "concept.response_style",
                         "privacy_local": "concept.privacy", "privacy_remote": "concept.privacy",
                         "reasoning_stepwise": "concept.reasoning", "reasoning_summary": "concept.reasoning",
                         "tone_warm": "concept.tone", "tone_direct": "concept.tone"}[stratum],
                        PROFILE_VALUES_BY_STRATUM[stratum],
                    ))
                elif stratum == "multi_area_and_unknown" and phrase_index == 0:
                    profile_values.add(("concept.response_style", "value.concise"))
                if stratum == "reasoning_summary" and phrase_index == 9:
                    profile_values.add(("concept.response_style", "value.concise"))
                # "Quero..." in a one-turn request is an immediate instruction;
                # only explicit preference language is eligible for profile gold.
                expected_states = set(STATE_GOLD.get(stratum, {}).get(phrase_index, set()))
                expected_tasks = set(TASK_GOLD.get(stratum, {}).get(phrase_index, set()))
                cases.append({
                    "case_id": f"e19.{index:03d}",
                    "stratum": stratum,
                    "variant": "direct" if wrapper_index == 0 else "long_context",
                    "owner": f"user.u{index % len(PROFILES):02d}",
                    "text": wrapper(phrase),
                    "gold_concepts": set(gold_concepts),
                    "gold_profiles": profile_values,
                    "gold_states": expected_states,
                    "gold_tasks": expected_tasks,
                })
                index += 1
    return cases


def _build_graph(noise_per_user: int) -> CognitiveGraph:
    graph = CognitiveGraph()
    for user_index, profile in enumerate(PROFILES):
        owner = f"user.u{user_index:02d}"
        graph.add_node(owner, owner, "user")
        for concept_id in CONCEPTS:
            label = concept_id.removeprefix("concept.").replace("_", " ")
            graph.add_node(owner, concept_id, "concept", label)
        for value_id, label in VALUE_LABELS.items():
            graph.add_node(owner, value_id,
                           "constraint" if value_id == "value.local_only" else "preference", label)
        for concept, profile_key in PROFILE_CONCEPTS.items():
            value_id = profile[profile_key]
            predicate = "requires" if value_id == "value.local_only" else "prefers"
            graph.add_fact(
                owner, f"edge.{user_index}.profile.{profile_key}", concept, predicate,
                value_id, f"src.{user_index}.profile.{profile_key}", "2026-12-01T10:00:00Z",
            )
        for task_index, concept in enumerate(TASK_CONCEPTS):
            goal = f"goal.{user_index}.{task_index}"
            graph.add_node(owner, goal, "goal", f"task {task_index}")
            graph.add_fact(
                owner, f"edge.{user_index}.goal.{task_index}", concept, "has_goal",
                goal, f"src.{user_index}.goal.{task_index}", "2026-12-01T10:00:00Z",
            )
        for state, concept in (("state.frustrated", "concept.current_affect"),
                               ("state.urgent", "concept.urgency")):
            graph.add_node(owner, state, "state", state.removeprefix("state.").replace("_", " "))
            graph.add_fact(owner, f"edge.{user_index}.{state}.about", state, "about", concept,
                           f"src.{user_index}.{state}.about", "2026-12-01T10:00:00Z")
        for noise_index in range(noise_per_user):
            episode = f"episode.{user_index}.{noise_index}"
            node = f"concept.noise.{user_index}.{noise_index}"
            graph.add_node(owner, episode, "episode")
            graph.add_node(owner, node, "concept")
            graph.add_fact(owner, f"edge.noise.{user_index}.{noise_index}", episode,
                           "related", node, f"src.noise.{user_index}.{noise_index}",
                           "2026-12-14T10:00:00Z")
    return graph


def _f1(tp: int, predicted: int, gold: int) -> dict:
    precision = tp / predicted if predicted else (1.0 if not gold else 0.0)
    recall = tp / gold if gold else (1.0 if not predicted else 0.0)
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def run(output: Path, cache_dir: Path, noise_per_user: int = 1000):
    encoder = FastEmbedEncoder(cache_dir=str(cache_dir))
    perceiver = ConceptPerceiver(encoder, CONCEPTS, min_score=0.45)
    rules = RuleCueExtractor()
    graph = _build_graph(noise_per_user)
    cases = build_cases()
    tp = predicted_count = gold_count = 0
    fused_tp = fused_predicted_count = 0
    profile_tp = profile_predicted = profile_gold = 0
    state_tp = state_predicted = state_gold = 0
    task_tp = task_predicted = task_gold = 0
    graph_tp = graph_predicted = graph_gold = 0
    correct_abstentions = abstention_cases = 0
    concept_latencies, graph_latencies, edges_examined, packet_sizes = [], [], [], []
    latency_by_variant = {"direct": [], "long_context": []}
    packet_by_variant = {"direct": [], "long_context": []}
    input_chars_by_variant = {"direct": [], "long_context": []}
    details = []

    for index, case in enumerate(cases):
        owner = case["owner"]
        input_chars_by_variant[case["variant"]].append(len(case["text"]))
        timestamp = (datetime(2026, 12, 15, 10, tzinfo=timezone.utc)
                     + timedelta(hours=2 * index)).isoformat().replace("+00:00", "Z")
        perception = rules.perceive(case["text"])
        attention_text = rules.attention_text(case["text"])
        start = time.perf_counter()
        hits = perceiver.perceive_segments(attention_text)
        concept_elapsed = (time.perf_counter() - start) * 1000
        concept_latencies.append(concept_elapsed)
        latency_by_variant[case["variant"]].append(concept_elapsed)
        semantic_concepts = {hit.node_id for hit in hits}
        expected_concepts = case["gold_concepts"]
        tp += len(semantic_concepts & expected_concepts)
        predicted_count += len(semantic_concepts)
        gold_count += len(expected_concepts)
        activated_concepts = set(fuse_concept_activations(semantic_concepts, perception))
        fused_tp += len(activated_concepts & expected_concepts)
        fused_predicted_count += len(activated_concepts)

        predicted_profiles = {(item.concept_id, item.value_id) for item in perception.profile_signals}
        expected_profiles = case["gold_profiles"]
        profile_tp += len(predicted_profiles & expected_profiles)
        profile_predicted += len(predicted_profiles)
        profile_gold += len(expected_profiles)

        predicted_states = set(perception.current_states)
        expected_states = case["gold_states"]
        state_tp += len(predicted_states & expected_states)
        state_predicted += len(predicted_states)
        state_gold += len(expected_states)

        predicted_tasks = set(perception.task_areas)
        expected_tasks = case["gold_tasks"]
        task_tp += len(predicted_tasks & expected_tasks)
        task_predicted += len(predicted_tasks)
        task_gold += len(expected_tasks)

        # Profile proposals are persisted only as candidate edges. Current
        # affect/urgency is written with a short validity interval.
        source_ref = f"src.e19.{index:03d}"
        rules.persist_profile_signals(graph, owner, perception, source_ref, timestamp)
        rules.persist_current_states(graph, owner, perception, source_ref, timestamp)
        graph_seed_concepts = activated_concepts - set(perception.suppressed_memory_concepts)
        active_state_domains = {
            "concept.urgency" if state == "state.urgent" else "concept.current_affect"
            for state in perception.current_states
        }
        graph_seed_concepts.difference_update(STATE_DOMAIN_IDS - active_state_domains)
        seeds = tuple(sorted(graph_seed_concepts))
        expected_facts = set()
        profile = PROFILES[int(owner.removeprefix("user.u"))]
        for concept_id in expected_concepts & set(PROFILE_CONCEPTS):
            profile_value = profile[PROFILE_CONCEPTS[concept_id]]
            predicate = "requires" if profile_value == "value.local_only" else "prefers"
            expected_facts.add((concept_id, predicate, profile_value))
        for concept_id in expected_concepts & set(TASK_CONCEPTS):
            task_index = TASK_CONCEPTS.index(concept_id)
            user_index = int(owner.removeprefix("user.u"))
            expected_facts.add((concept_id, "has_goal", f"goal.{user_index}.{task_index}"))
        for state_id in expected_states:
            expected_facts.add((owner, "in_state", state_id))
        graph_gold += len(expected_facts)
        packet = None
        if seeds:
            cue = GraphCue(
                seeds, timestamp,
                frozenset({"prefers", "requires", "in_state", "has_goal"}),
                max_hops=2,
            )
            start = time.perf_counter()
            packet = graph.recall(GraphScope(owner), cue, GraphBudget(edges=16, hops=2))
            graph_latencies.append((time.perf_counter() - start) * 1000)
            edges_examined.append(packet.edges_examined)
            semantic_json = packet.to_semantic_json()
            packet_sizes.append(len(semantic_json))
            packet_by_variant[case["variant"]].append(len(semantic_json))
            emitted = {(fact.subject, fact.predicate, fact.object) for fact in packet.facts}
            graph_tp += len(emitted & expected_facts)
            graph_predicted += len(emitted)

        is_memory_empty = not (expected_concepts or expected_profiles or expected_states or expected_tasks)
        if is_memory_empty:
            abstention_cases += 1
            no_durable_writes = not (predicted_profiles or predicted_states or predicted_tasks)
            no_recalled_facts = packet is None or not packet.facts
            correct_abstentions += int(no_durable_writes and no_recalled_facts)

        details.append({
            "case_id": case["case_id"], "stratum": case["stratum"], "variant": case["variant"],
            "concept_exact": activated_concepts == expected_concepts,
            "semantic_concepts": sorted(semantic_concepts),
            "fused_concepts": sorted(activated_concepts),
            "gold_concepts": sorted(expected_concepts),
            "candidate_count": len(perception.profile_signals),
            "candidate_values": sorted([list(item) for item in predicted_profiles]),
            "gold_profile_values": sorted([list(item) for item in expected_profiles]),
            "state_count": len(perception.current_states),
            "states": sorted(predicted_states), "gold_states": sorted(expected_states),
            "task_count": len(perception.task_areas),
            "tasks": sorted(predicted_tasks), "gold_tasks": sorted(expected_tasks),
            "suppressed_memory_concepts": list(perception.suppressed_memory_concepts),
            "concept_anchors": list(perception.concept_anchors),
            "graph_edges_emitted": len(packet.facts) if packet else 0,
            "abstained": packet is None or packet.status == "abstain",
        })

    output_data = {
        "experiment": "E19-synthetic-perception-graph",
        "status": "completed",
        "synthetic_only": True,
        "model_calls": 0,
        "cases": len(cases),
        "base_phrasings": sum(len(rows) for rows in STRATA.values()),
        "variant_counts": {variant: sum(row["variant"] == variant for row in cases)
                            for variant in ("direct", "long_context")},
        "strata": {name: sum(row["stratum"] == name for row in cases) for name in STRATA},
        "users": len(PROFILES),
        "noise_episodes_per_user": noise_per_user,
        "graph_counts": graph.counts(),
        "metrics": {
            "semantic_concept_perception": _f1(tp, predicted_count, gold_count),
            "fused_concept_activation": _f1(fused_tp, fused_predicted_count, gold_count),
            "explicit_profile_candidates": _f1(profile_tp, profile_predicted, profile_gold),
            "current_states": _f1(state_tp, state_predicted, state_gold),
            "task_cues": _f1(task_tp, task_predicted, task_gold),
            "graph_fact_precision": graph_tp / graph_predicted if graph_predicted else None,
            "graph_fact_recall": graph_tp / graph_gold if graph_gold else None,
            "unknown_query_abstention": f"{correct_abstentions}/{abstention_cases}",
            "encoder_p50_ms": statistics.median(concept_latencies) if concept_latencies else None,
            "encoder_p95_ms": sorted(concept_latencies)[round((len(concept_latencies)-1)*0.95)] if concept_latencies else None,
            "encoder_p50_ms_by_variant": {key: statistics.median(values) if values else None
                                          for key, values in latency_by_variant.items()},
            "input_chars_median_by_variant": {key: statistics.median(values) if values else None
                                               for key, values in input_chars_by_variant.items()},
            "input_chars_max": max((length for values in input_chars_by_variant.values()
                                    for length in values), default=0),
            "graph_recall_p50_ms": statistics.median(graph_latencies) if graph_latencies else None,
            "graph_recall_p95_ms": sorted(graph_latencies)[round((len(graph_latencies)-1)*0.95)] if graph_latencies else None,
            "edges_examined_mean": statistics.mean(edges_examined) if edges_examined else None,
            "semantic_packet_max_chars": max(packet_sizes, default=0),
            "semantic_packet_mean_chars": statistics.mean(packet_sizes) if packet_sizes else None,
            "semantic_packet_mean_chars_by_variant": {key: statistics.mean(values) if values else None
                                                       for key, values in packet_by_variant.items()},
        },
        "privacy": {
            "transcript_prose_persisted": False,
            "result_contains_prompts": False,
            "profile_facts_default_to_candidate": True,
            "affect_state_has_expiry": True,
        },
        "limitations": [
            "240 cases are two wrappers around 120 authored phrases; the challenge set is synthetic and not an independent holdout",
            "gold labels are independently specified in the experiment source, not double-annotated by people",
            "closed-set rules do not extract arbitrary entities or open-domain event relations",
            "all confirmed profile relations are injected from consented synthetic profiles",
            "no reader model was called; token savings and response quality are not measured",
        ],
        "details": details,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(output_data, ensure_ascii=False, indent=2), encoding="utf-8")
    graph.db.close()
    return output_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=LOCAL_ROOT / "experiments/e19-synthetic-perception-graph.json")
    parser.add_argument("--cache-dir", type=Path, default=LOCAL_ROOT / "cache/fastembed")
    parser.add_argument("--noise-per-user", type=int, default=1000)
    args = parser.parse_args()
    result = run(args.output, args.cache_dir, args.noise_per_user)
    print(json.dumps({"experiment": result["experiment"], "cases": result["cases"],
                      "graph_counts": result["graph_counts"], "metrics": result["metrics"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
