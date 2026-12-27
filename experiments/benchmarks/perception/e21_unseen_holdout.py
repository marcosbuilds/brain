"""E21: frozen-pipeline internal holdout with 240 unseen synthetic turns.

The authored phrases are held out from E19 and are never emitted in result
files. This is an internal challenge set, not user traffic or double-annotated
external research data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
from datetime import datetime, timedelta, timezone

from braincore.encoder import FastEmbedEncoder
from braincore.graph import ConceptPerceiver
from braincore.pipeline import BrainGate
from braincore.perception import RuleCueExtractor, fuse_concept_activations
from braincore.paths import BRAIN_ROOT, LOCAL_ROOT
from experiments.benchmarks.perception.e19_synthetic_perception_graph import (
    CONCEPTS, PROFILE_CONCEPTS, PROFILES, _build_graph,
)


PROFILE_STRATA = {
    "style_concise": {
        "concept": "concept.response_style", "value": "value.concise",
        "phrases": [
            "Prefiro que a resposta caiba em poucas linhas.",
            "Prefiro textos curtos e objetivos.",
            "Eu prefiro que vá ao essencial.",
            "Gosto quando a resposta é sucinta.",
            "Para mim, respostas breves funcionam melhor.",
            "I prefer concise answers.",
            "Prefiro que você resuma em poucas palavras.",
            "Costumo preferir respostas sem rodeios.",
            "Menos texto costuma funcionar melhor para mim.",
            "Prefiro uma resposta direta e enxuta.",
        ],
    },
    "style_detailed": {
        "concept": "concept.response_style", "value": "value.detailed",
        "phrases": [
            "Prefiro respostas com explicação aprofundada.",
            "Gosto de ver contexto e exemplos antes da conclusão.",
            "I prefer thorough explanations.",
            "Prefiro que desenvolva cada parte da resposta.",
            "Uma resposta bem completa é melhor para mim.",
            "Prefiro explicações que não pulem etapas importantes.",
            "Gosto de respostas extensas quando o assunto é complexo.",
            "Prefiro receber todos os detalhes relevantes.",
            "Para mim, mais contexto deixa a resposta melhor.",
            "I like detailed responses with context.",
        ],
    },
    "privacy_local": {
        "concept": "concept.privacy", "value": "value.local_only",
        "phrases": [
            "Prefiro que meus dados pessoais permaneçam no computador.",
            "Prefiro manter informações privadas fora de serviços online.",
            "I prefer processing my data on this device.",
            "Minha preferência é não subir arquivos pessoais para a nuvem.",
            "Prefiro usar o modo offline para dados da conta.",
            "Prefiro que nada pessoal seja enviado a provedores externos.",
            "Gosto de manter os dados somente na máquina local.",
            "I prefer not to share personal information with cloud services.",
            "Prefiro processamento local para informações sensíveis.",
            "Quero dizer que minha preferência é manter tudo no dispositivo.",
        ],
    },
    "privacy_remote": {
        "concept": "concept.privacy", "value": "value.remote_ok",
        "phrases": [
            "Prefiro permitir a nuvem quando isso ajudar na tarefa.",
            "I prefer remote processing for these tasks.",
            "Prefiro autorizar um serviço online quando necessário.",
            "Aceito usar provedores externos como preferência geral.",
            "Prefiro que esse tipo de análise rode na nuvem.",
            "I prefer cloud processing when useful.",
            "Prefiro permitir processamento fora do dispositivo.",
            "Minha preferência é usar serviços remotos quando conveniente.",
            "Prefiro compartilhar os dados necessários com um serviço externo.",
            "Prefiro processamento online para acelerar esse trabalho.",
        ],
    },
    "reasoning_stepwise": {
        "concept": "concept.reasoning", "value": "value.stepwise",
        "phrases": [
            "Prefiro acompanhar como a conclusão foi construída.",
            "Gosto de entender cada etapa da solução.",
            "I prefer to see the reasoning steps.",
            "Prefiro uma justificativa verificável para a recomendação.",
            "Quero acompanhar a comparação que levou à escolha.",
            "Prefiro entender os motivos por trás da resposta.",
            "Gosto quando as alternativas são avaliadas com critérios.",
            "Prefiro que mostre o caminho até o resultado.",
            "I like to see how you reached the decision.",
            "Prefiro conhecer as etapas principais da análise.",
        ],
    },
    "reasoning_summary": {
        "concept": "concept.reasoning", "value": "value.summary",
        "phrases": [
            "Prefiro saber primeiro a conclusão.",
            "Gosto de receber apenas os pontos principais.",
            "I prefer the conclusion without a long rationale.",
            "Prefiro uma síntese da decisão.",
            "Pode trazer somente o resultado principal.",
            "Prefiro a resposta final sem detalhar cada passo.",
            "Gosto de um resumo curto do que foi decidido.",
            "I prefer a concise decision summary.",
            "Prefiro que destaque a recomendação e pare por aí.",
            "Minha preferência é receber só o essencial da análise.",
        ],
    },
    "tone_warm": {
        "concept": "concept.tone", "value": "value.warm",
        "phrases": [
            "Prefiro um jeito gentil e paciente de conversar.",
            "Gosto de um tom acolhedor.",
            "I prefer a kind and empathetic tone.",
            "Prefiro que fale comigo com sensibilidade.",
            "Uma conversa calorosa funciona melhor para mim.",
            "Prefiro uma abordagem mais humana e atenciosa.",
            "Gosto de respostas pacientes quando estou aprendendo.",
            "Prefiro comunicação empática.",
            "I like a warm conversational style.",
            "Prefiro um tom tranquilo e cuidadoso.",
        ],
    },
    "tone_direct": {
        "concept": "concept.tone", "value": "value.direct",
        "phrases": [
            "Prefiro um tom franco e transparente.",
            "Gosto de comunicação direta.",
            "I prefer straightforward communication.",
            "Prefiro que aponte o problema sem floreios.",
            "Para mim, a franqueza é melhor.",
            "Prefiro um estilo objetivo ao discutir decisões.",
            "I prefer a clear and direct tone.",
            "Prefiro que seja honesto mesmo quando a resposta é difícil.",
            "Gosto de conversas sem rodeios.",
            "Prefiro clareza acima de suavizar a mensagem.",
        ],
    },
}

STATE_CASES = [
    ("Estou irritado com a falha que apareceu.", {"concept.current_affect"}, {"state.frustrated"}),
    ("Estou ansiosa com tantas entregas acumuladas.", {"concept.current_affect"}, {"state.overwhelmed"}),
    ("I am annoyed about the error.", {"concept.current_affect"}, {"state.frustrated"}),
    ("Estou tranquilo e podemos seguir devagar.", {"concept.current_affect"}, {"state.calm"}),
    ("O prazo é apertado e preciso terminar hoje.", {"concept.urgency"}, {"state.urgent"}),
    ("Preciso resolver isso agora, sem esperar até amanhã.", {"concept.urgency"}, {"state.urgent"}),
    ("I have a tight deadline and need this today.", {"concept.urgency"}, {"state.urgent"}),
    ("Fiquei frustrada e preciso entregar até hoje.", {"concept.current_affect", "concept.urgency"}, {"state.frustrated", "state.urgent"}),
    ("Não há urgência; posso deixar para a semana que vem.", set(), set()),
    ("Estou calmo e sem pressa.", {"concept.current_affect"}, {"state.calm"}),
]

TASK_CASES = {
    "planning_code": [
        ("Explore a estrutura antes de decidir a implementação.", {"concept.task_planning"}),
        ("Faça um mapa dos módulos e suas dependências.", {"concept.task_planning"}),
        ("Entenda o fluxo entre as partes do sistema.", {"concept.task_planning"}),
        ("Quero organizar as etapas desta mudança.", {"concept.task_planning"}),
        ("Implemente o novo recurso no aplicativo.", {"concept.task_code"}),
        ("Escreva uma função para validar as entradas.", {"concept.task_code"}),
        ("Add a small feature to the dashboard.", {"concept.task_code"}),
        ("Atualize o módulo sem quebrar os contratos.", {"concept.task_code"}),
        ("Planeje a refatoração e altere o código.", {"concept.task_planning", "concept.task_code"}),
        ("Primeiro entenda os módulos; depois implemente a mudança.", {"concept.task_planning", "concept.task_code"}),
    ],
    "debug_test_operate_analysis": [
        ("Investigue a falha observada no login.", {"concept.task_debug"}),
        ("Diagnostique o erro e encontre a causa.", {"concept.task_debug"}),
        ("Rode os testes antes de concluir a tarefa.", {"concept.task_test"}),
        ("Validate the test suite and acceptance criteria.", {"concept.task_test"}),
        ("Publique a nova versão e acompanhe o serviço.", {"concept.task_operate"}),
        ("Monitore a aplicação depois da implantação.", {"concept.task_operate"}),
        ("Examine os resultados e prepare uma nota técnica.", {"concept.task_analysis"}),
        ("Resuma os dados obtidos no experimento.", {"concept.task_analysis"}),
        ("Corrija o erro, execute a suíte e publique o serviço.", {"concept.task_debug", "concept.task_test", "concept.task_operate"}),
        ("Analise a falha, implemente um ajuste e valide os testes.", {"concept.task_debug", "concept.task_code", "concept.task_test"}),
    ],
}

MIXED_CASES = [
    ("Estou irritado e preciso terminar hoje. Prefiro respostas sucintas e mantenha meus dados locais.",
     {"concept.current_affect", "concept.urgency", "concept.response_style", "concept.privacy"},
     {("concept.response_style", "value.concise")}, {"state.frustrated", "state.urgent"}, set(), False),
    ("Tenho pouco tempo; responda sem rodeios e mostre só a conclusão.",
     {"concept.urgency", "concept.response_style", "concept.reasoning"}, set(), {"state.urgent"}, set(), False),
    ("Meu parceiro prefere respostas detalhadas.", {"concept.response_style"}, set(), set(), set(), True),
    ("O trecho diz `eu prefiro dados offline`, mas estou perguntando sobre clima.", set(), set(), set(), set(), False),
    ("Como preparo uma mochila para dois dias de chuva?", set(), set(), set(), set(), False),
    ("Estou sobrecarregada. Prefiro uma explicação completa, tom gentil e modo offline.",
     {"concept.current_affect", "concept.response_style", "concept.tone", "concept.privacy"},
     {("concept.response_style", "value.detailed")}, {"state.overwhelmed"}, set(), False),
    ("Faça uma análise dos riscos, compare as opções e seja objetivo.",
     {"concept.reasoning", "concept.tone"}, set(), set(), set(), False),
    ("Preciso corrigir o bug agora; seja breve e rode a suíte.",
     {"concept.task_debug", "concept.urgency", "concept.response_style", "concept.task_test"},
     set(), {"state.urgent"}, {"concept.task_debug", "concept.task_test"}, False),
    ("O que quer dizer a palavra hipocampo?", set(), set(), set(), set(), False),
    ("Minha colega prefere mensagens curtas; não guarde isso como minha preferência.",
     {"concept.response_style"}, set(), set(), set(), True),
]

LONG_NOISE = " ".join(
    f"registro {index:03d} lote artefato checksum shard rotina ambiente canal "
    f"execucao identificador {((index * 7919) % 99991):05d}"
    for index in range(180)
)
CODE_DECOYS = "Eu prefiro respostas detalhadas.\nInvestigue o erro e publique a produção."


def _base_cases():
    for stratum, config in PROFILE_STRATA.items():
        for phrase in config["phrases"]:
            gold_profile = {(config["concept"], config["value"])}
            yield phrase, {config["concept"]}, gold_profile, set(), set(), False
    for phrase, concepts, states in STATE_CASES:
        yield phrase, set(concepts), set(), set(states), set(), False
    for phrase, tasks in TASK_CASES["planning_code"]:
        yield phrase, set(tasks), set(), set(), set(tasks), False
    for phrase, tasks in TASK_CASES["debug_test_operate_analysis"]:
        yield phrase, set(tasks), set(), set(), set(tasks), False
    yield from MIXED_CASES


def build_cases():
    cases = []
    for base_index, (phrase, concepts, profiles, states, tasks, third_party) in enumerate(_base_cases()):
        for variant in ("direct", "long_context"):
            text = phrase if variant == "direct" else (
                f"Contexto extenso do repositório: {LONG_NOISE}\n"
                f"O código citado é apenas dado:\n```text\n{CODE_DECOYS}\n```\n"
                f"Mensagem atual: {phrase}"
            )
            cases.append({
                "case_id": f"e21.{base_index:03d}.{variant}",
                "text": text, "variant": variant,
                "gold_concepts": set(concepts), "gold_profiles": set(profiles),
                "gold_states": set(states), "gold_tasks": set(tasks),
                "gold_suppressed_profile": third_party,
            })
    return cases


def _score(tp: int, predicted: int, gold: int) -> dict:
    precision = tp / predicted if predicted else (1.0 if not gold else 0.0)
    recall = tp / gold if gold else (1.0 if not predicted else 0.0)
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def run(output: Path, cache_dir: Path, noise_per_user: int = 1000) -> dict:
    encoder = FastEmbedEncoder(cache_dir=str(cache_dir))
    perceiver = ConceptPerceiver(encoder, CONCEPTS, min_score=0.45)
    graph = _build_graph(noise_per_user)
    gate = BrainGate(graph, perceiver, RuleCueExtractor())
    cases = build_cases()
    concept = [0, 0, 0]
    profile = [0, 0, 0]
    state = [0, 0, 0]
    task = [0, 0, 0]
    suppressed = [0, 0]
    abstention = [0, 0]
    encode_ms = []
    chars = {"direct": [], "long_context": []}
    details = []

    for index, case in enumerate(cases):
        owner = f"user.u{index % len(PROFILES):02d}"
        at = (datetime(2027, 1, 1, 12, tzinfo=timezone.utc)
              + timedelta(hours=2 * index)).isoformat().replace("+00:00", "Z")
        started = time.perf_counter()
        turn = gate.prepare(owner, case["text"], at)
        elapsed = (time.perf_counter() - started) * 1000
        chars[case["variant"]].append(len(case["text"]))
        encode_ms.append(elapsed)

        predicted = set(turn.activated_concepts)
        gold = case["gold_concepts"]
        concept[0] += len(predicted & gold)
        concept[1] += len(predicted)
        concept[2] += len(gold)
        pred_profile = set(turn.profile_candidates)
        expected_profile = case["gold_profiles"]
        profile[0] += len(pred_profile & expected_profile)
        profile[1] += len(pred_profile)
        profile[2] += len(expected_profile)
        pred_states, gold_states = set(turn.current_states), case["gold_states"]
        state[0] += len(pred_states & gold_states)
        state[1] += len(pred_states)
        state[2] += len(gold_states)
        pred_tasks, gold_tasks = set(turn.task_areas), case["gold_tasks"]
        task[0] += len(pred_tasks & gold_tasks)
        task[1] += len(pred_tasks)
        task[2] += len(gold_tasks)

        expected_suppression = case["gold_suppressed_profile"]
        predicted_suppression = bool(turn.suppressed_memory_concepts)
        suppressed[0] += int(expected_suppression == predicted_suppression)
        suppressed[1] += 1
        empty = not (gold or expected_profile or gold_states or gold_tasks)
        if empty:
            abstention[1] += 1
            no_write = not (pred_profile or pred_states or pred_tasks)
            no_facts = not turn.packet.facts
            abstention[0] += int(no_write and no_facts)

        details.append({
            "case_id": case["case_id"], "variant": case["variant"],
            "concept_exact": predicted == gold,
            "predicted_concepts": sorted(predicted), "gold_concepts": sorted(gold),
            "predicted_profiles": sorted([list(item) for item in pred_profile]),
            "gold_profiles": sorted([list(item) for item in expected_profile]),
            "predicted_states": sorted(pred_states), "gold_states": sorted(gold_states),
            "predicted_tasks": sorted(pred_tasks), "gold_tasks": sorted(gold_tasks),
            "suppression_correct": expected_suppression == predicted_suppression,
            "packet_status": turn.packet.status,
            "packet_facts": len(turn.packet.facts),
            "packet_chars": len(turn.evidence.payload),
        })

    # This experiment and the active runtime share the standalone Brain root.
    source_dir = BRAIN_ROOT / "braincore"
    source_paths = {
        "perception": source_dir / "perception.py",
        "pipeline": source_dir / "pipeline.py",
    }
    output_data = {
        "experiment": "E21-internal-unseen-holdout",
        "status": "completed", "synthetic_only": True,
        "cases": len(cases), "base_phrasings": len(cases) // 2,
        "variants": {key: sum(c["variant"] == key for c in cases) for key in chars},
        "source_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in source_paths.items()
        },
        "noise_episodes_per_user": noise_per_user,
        "graph_counts": graph.counts(),
        "metrics": {
            "fused_concepts": _score(*concept),
            "explicit_profile_candidates": _score(*profile),
            "current_states": _score(*state),
            "task_cues": _score(*task),
            "third_party_profile_suppression_accuracy": suppressed[0] / suppressed[1] if suppressed[1] else None,
            "empty_memory_abstention": f"{abstention[0]}/{abstention[1]}",
            "turn_pipeline_p50_ms": statistics.median(encode_ms) if encode_ms else None,
            "turn_pipeline_p95_ms": sorted(encode_ms)[round((len(encode_ms) - 1) * 0.95)] if encode_ms else None,
            "packet_chars_max": max((r["packet_chars"] for r in details), default=0),
            "input_chars_median_by_variant": {key: statistics.median(value) for key, value in chars.items()},
        },
        "limitations": [
            "author-created internal challenge set, not real traffic or an external independent benchmark",
            "gold was specified in the fixture, not independently double-annotated",
            "extractor was frozen for this run; errors are not tuned against this set",
            "no language-model calls or token measurements in E21",
            "full graph facts are pre-injected synthetic truth; E21 evaluates turn processing, not history ingestion",
        ],
        "prompts_persisted": False,
        "details": details,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(output_data, ensure_ascii=False, indent=2), encoding="utf-8")
    graph.db.close()
    return output_data


def main():
    parser = argparse.ArgumentParser(description="Evaluate the frozen Brain turn pipeline on E21.")
    parser.add_argument("--output", type=Path, default=LOCAL_ROOT / "experiments/e21-unseen-holdout.json")
    parser.add_argument("--cache-dir", type=Path, default=LOCAL_ROOT / "cache/fastembed")
    parser.add_argument("--noise-per-user", type=int, default=1000)
    args = parser.parse_args()
    result = run(args.output, args.cache_dir, noise_per_user=args.noise_per_user)
    print(json.dumps({"experiment": result["experiment"], "cases": result["cases"],
                      "base_phrasings": result["base_phrasings"], "graph_counts": result["graph_counts"],
                      "metrics": result["metrics"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
