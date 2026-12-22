"""Non-generative turn perception and high-precision profile candidates.

The surface message is transient input. This module returns typed cues and
candidate relations only; callers decide whether an authorized fact is stored.
Unknown or ambiguous language produces no durable observation.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import re
import unicodedata

from .clock import instant
from .graph import CognitiveGraph


@dataclass(frozen=True)
class ProfileSignal:
    concept_id: str
    predicate: str
    value_id: str
    confidence: float
    source_kind: str = "explicit_preference"


@dataclass(frozen=True)
class TurnPerception:
    profile_signals: tuple[ProfileSignal, ...]
    current_states: tuple[str, ...]
    current_constraints: tuple[str, ...]
    task_areas: tuple[str, ...]
    ignored_untrusted_spans: int
    suppressed_memory_concepts: tuple[str, ...] = ()
    concept_anchors: tuple[str, ...] = ()

    @property
    def abstained(self) -> bool:
        return not (self.profile_signals or self.current_states
                    or self.current_constraints or self.task_areas)


_PROFILE_PATTERNS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    ("concept.response_style", "value.concise", (
        r"\b(?:eu\s+)?(?:prefiro|gosto de|quero|costumo preferir)\b.{0,72}\b(?:respostas?\s+)?(?:curtas?|breves?|concis[oa]s?|diretas?|objetivas?|sucintas?|sucinto|essencial|poucas linhas|poucas palavras|menos texto|direto ao ponto)\b",
        r"\b(?:respostas?\s+)?(?:curtas?|breves?|concis[oa]s?|sucintas?)\s+(?:funcionam melhor|sao melhores)\s+(?:para mim|pra mim)\b",
        r"\b(?:menos texto|poucas linhas|poucas palavras|resposta sucinta|resposta concisa)\b.{0,36}\b(?:funciona|funcionam|melhor|melhores)\b",
        r"\b(?:para mim|pra mim)\b.{0,48}\b(?:menos texto|poucas linhas|poucas palavras|resposta sucinta|resposta concisa)\b",
        r"\bi\s+(?:prefer|like|want)\s+(?:short|brief|concise)\s+(?:answers?|responses?)\b",
    ), "style"),
    ("concept.response_style", "value.detailed", (
        r"\b(?:eu\s+)?(?:prefiro|gosto de|quero|costumo preferir)\b.{0,72}\b(?:respostas?|explicacoes?|conteudo)\s+(?:detalhadas?|completas?|longas?|aprofundadas?|minuciosas?|bem explicadas?)\b",
        r"\b(?:eu\s+)?(?:prefiro|gosto de|quero|costumo preferir)\b.{0,72}\b(?:bastante contexto|mais contexto)\b",
        r"\b(?:para mim|pra mim)\b.{0,48}\b(?:resposta|explicacao)\b.{0,32}\b(?:completa|detalhada|bastante contexto)\b",
        r"\bi\s+(?:prefer|like|want)\s+(?:detailed|complete|step.by.step)\s+(?:answers?|responses?|explanations?)\b",
    ), "style"),
    ("concept.privacy", "value.local_only", (
        r"\b(?:nao\s+(?:envie|mande|compartilhe|suba|transmita))\b.{0,64}\b(?:meus?\s+)?(?:dados|informacoes|conteudo)\b",
        r"\b(?:prefiro|gosto de|quero|i prefer)\b.{0,72}\b(?:nao enviar|nao mandar|nao compartilhar|not to send|not share)\b.{0,56}\b(?:dados|informacoes|personal data|personal information|data|information)\b",
        r"\b(?:mantenha|deixe|quero|prefiro)\b.{0,64}\b(?:somente\s+)?(?:local|no dispositivo|no pc|offline)\b",
        r"\b(?:minha preferencia|prefiro)\b.{0,64}\b(?:processamento|dados|informacoes)\b.{0,32}\b(?:local|offline|no dispositivo)\b",
        r"\b(?:prefiro|quero)\b.{0,48}\b(?:manter|guardar)\b.{0,32}\b(?:local|offline|no dispositivo)\b",
        r"\b(?:prefiro|quero|i prefer)\b.{0,72}\b(?:meus dados|dados pessoais|informacoes|data)\b.{0,48}\b(?:permaneçam locais|permanecam locais|fiquem no dispositivo|nao saiam|not leave|local|offline)\b",
        r"\b(?:prefiro|quero|i prefer|minha preferencia)\b.{0,80}\b(?:dados|informacoes)\b.{0,48}\b(?:nao saiam|somente no pc|apenas no pc|no computador|on my pc|on device)\b",
        r"\b(?:minha preferencia|prefiro|quero|i prefer)\b.{0,80}\b(?:meus dados|dados|informacoes|information)\b.{0,48}\b(?:somente no pc|apenas no pc|on my pc|on device|no dispositivo)\b",
        r"\b(?:prefiro|quero)\b.{0,64}\b(?:processamento|dados|informacoes)\b.{0,32}\b(?:local|offline)\b",
        r"\b(?:prefiro|quero)\b.{0,40}\b(?:nada de mandar|nao mandar)\b.{0,40}\b(?:dados|informacoes)\b",
        r"\b(?:prefiro|quero)\b.{0,72}\b(?:offline|no pc|no dispositivo)\b",
        r"\b(?:minha preferencia|my preference)\b.{0,64}\b(?:manter|keep)\b.{0,40}\b(?:local|offline|no pc|on device)\b",
        r"\b(?:meus?\s+dados|informacoes pessoais)\b.{0,64}\b(?:ficam|ficam apenas|permanecem)\b.{0,24}\b(?:local|no dispositivo|offline)\b",
        r"\b(?:do not|don't)\s+(?:send|share|upload)\b.{0,64}\b(?:my\s+)?(?:data|personal information|content)\b",
        r"\b(?:keep|process)\b.{0,48}\b(?:my\s+)?(?:data|information)\b.{0,32}\b(?:local|on.device|offline)\b",
    ), "privacy"),
    ("concept.privacy", "value.remote_ok", (
        r"\b(?:eu\s+)?(?:prefiro|gosto de|aceito)\b.{0,64}\b(?:nuvem|processamento remoto|servico online|servico externo|provedor externo|processamento online|processad[oa]s? online)\b",
        r"\bi\s+prefer\b.{0,64}\b(?:cloud|remote|online|external)\b",
        r"\b(?:pode|aceito|autorizo|permito)\b.{0,56}\b(?:nuvem|servico remoto|online|provedor externo)\b",
        r"\b(?:pode usar|pode enviar)\b.{0,48}\b(?:servicos? externos?|a nuvem)\b",
        r"\bi\s+(?:allow|accept|authorize)\b.{0,56}\b(?:cloud|remote|external)\s+(?:processing|service|provider)\b",
    ), "privacy"),
    ("concept.reasoning", "value.stepwise", (
        r"\b(?:prefiro|gosto|quero)\b.{0,80}\b(?:passo a passo|etapas?|justificativa|por que decidiu|entender por que|opcoes avaliadas)\b",
        r"\bi prefer\b.{0,64}\b(?:to see|see|show)\b.{0,32}\b(?:the steps|steps|reasoning)\b",
        r"\b(?:prefiro|gosto|quero)\b.{0,80}\b(?:como chegou|ver as etapas|ver os passos|entender como)\b",
        r"\b(?:passo a passo|etapas?|justificativa|por que decidiu)\b.{0,64}\b(?:para mim|pra mim)\b",
        r"\b(?:quero|prefiro)\b.{0,48}\b(?:comparacao|comparar alternativas|explicacao da decisao)\b",
        r"\b(?:show|explain|compare)\b.{0,64}\b(?:the steps|your justification|the decision)\b",
    ), "reasoning"),
    ("concept.reasoning", "value.summary", (
        r"\b(?:prefiro|quero|me de|me mostra)\b.{0,56}\b(?:so|apenas|somente)\s+(?:(?:o|a)\s+)?(?:resumo|conclusao|resultado)\b",
        r"\b(?:prefiro|quero)\b.{0,64}\b(?:o resumo|a sintese|uma sintese|a conclusao|o resultado|indicar qual opcao|que indique qual opcao)\b",
        r"\b(?:sem|nao precisa de)\b(?!\s+pular\b).{0,48}\b(?:explicacao longa|passo a passo|detalhes|etapas)\b",
        r"\b(?:just|only)\s+(?:the\s+)?(?:summary|conclusion|result)\b",
    ), "reasoning"),
    ("concept.tone", "value.warm", (
        r"\b(?:prefiro|quero|gosto de|use)\b.{0,64}\b(?:acolhedor(?:a|es|as)?|acolhimento|gentil|gentis|calmo|tranquil[oa]s?|empatic[oa]|empatia|paciente|pacientes|warm|kind|empathetic)\b",
        r"\b(?:um jeito|um tom|uma voz|uma conversa)\b.{0,48}\b(?:caloroso|gentil|acolhedor|empatic[oa])\b",
        r"\b(?:para mim|pra mim)\b.{0,48}\b(?:caloroso|gentil|acolhedor|empatic[oa])\b",
        r"\bi\s+prefer\b.{0,48}\b(?:warm|kind|patient|empathetic)\b",
        r"\b(?:be|use a)\s+(?:warm|kind|patient|empathetic)\s+tone\b",
    ), "tone"),
    ("concept.tone", "value.direct", (
        r"\b(?:prefiro|quero|gosto de|use)\b.{0,48}\b(?:tom|estilo|comunicacao|voz)\b.{0,32}\b(?:diret[oa]s?|objetiv[oa]s?|franc[oa]s?|franqueza|sem rodeios|direct|straightforward)\b",
        r"\b(?:prefiro|quero|gosto de)\b.{0,56}\b(?:fale|diga|comunicar)\b.{0,32}\b(?:franc[oa]s?|sem rodeios|diret[oa]s?|sem suavizar)\b",
        r"\b(?:prefiro|quero|gosto de)\b.{0,48}\b(?:franqueza|franco|franca)\b",
        r"\b(?:clareza|objetividade|franqueza)\b.{0,48}\b(?:funciona|funcionam|melhor|melhores)\b",
        r"\b(?:para mim|pra mim)\b.{0,56}\b(?:clareza|objetividade|franqueza)\b",
        r"\bi\s+prefer\b.{0,48}\b(?:direct|straightforward)\b",
        r"\b(?:be|use a)\s+(?:direct|straightforward)\s+tone\b",
    ), "tone"),
)

_TURN_PATTERNS: tuple[tuple[str, tuple[str, ...], int], ...] = (
    ("state.frustrated", (
        r"\b(?:estou|to|me sinto|fiquei)\s+(?:bem\s+|muito\s+)?(?:frustrad[oa]|irritad[oa]|chatead[oa])\b",
        r"\bi(?:'m| am)\s+(?:very\s+)?(?:frustrated|upset|annoyed)\b",
    ), 90),
    ("state.overwhelmed", (
        r"\b(?:estou|to|me sinto)\s+(?:sobrecarregad[oa]|ansios[oa]|estressad[oa])\b",
        r"\bi(?:'m| am)\s+(?:overwhelmed|anxious|stressed)\b",
    ), 90),
    ("state.calm", (
        r"\b(?:estou|to|me sinto)\s+(?:calm[oa]|tranquil[oa])\b",
        r"\bi(?:'m| am)\s+calm\b",
    ), 90),
    ("state.urgent", (
        r"\b(?<!nao e )(?<!nao esta )(?<!nao ta )(?:urgente|com prazo apertado|preciso resolver agora|ate hoje|para hoje|pouco tempo)\b",
        r"\bpreciso.{0,24}\b(?:resolver|concluir|entregar|corrigir|terminar)\b.{0,20}\b(?:agora|hoje)\b",
        r"\b(?<!not )(?<!isn't )(?<!isnt )(?:urgent|tight deadline|need this now|by today)\b",
    ), 60),
)

_TASK_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("concept.task_planning", (r"\b(?:planeje|planejar|entenda a arquitetura|explore o projeto|mapear o problema)\b",
                                r"\b(?:explore|mapeie|mapear)\b.{0,32}\b(?:arquitetura|projeto|problema)\b",
                                r"\b(?:quero um plano|plano para organizar)\b",
                                r"\b(?:entenda como os componentes se conectam)\b",
                                r"\b(?:examine|analise)\b.{0,32}\bprojeto\b",
                                r"\b(?:plan|explore the project|understand the architecture)\b")),
    ("concept.task_code", (r"\b(?:implemente|implementar|escreva|escrever|altere|altera)\b.{0,40}\b(?:codigo|funcionalidade|recurso|funcao|modulo|componente|correcao)\b",
                            r"\b(?:add|write|change|implement)\b.{0,40}\b(?:code|feature|functionality|function|module)\b")),
    ("concept.task_debug", (r"\b(?:depure|investigue|corrija|corrigir|diagnostique)\b.{0,56}\b(?:erro|bug|falha|problema)\b",
                             r"\b(?:investigue|investigar|reproduza|reproduzir|verifique)\b.{0,56}\b(?:duplicac(?:ao|oes)|concorrencia|idempotencia|erro|falha)\b",
                             r"\b(?:incidente|triagem|diagnostico)\b",
                             r"\b(?:concorrente|concorrencia)\b.{0,48}\b(?:job|chave|requisicao|banco|database|erro|falha)\b",
                             r"\b(?:analise|examine|diagnostique)\b.{0,40}\b(?:erro|bug|falha|problema|servico)\b",
                             r"\bservico\b.{0,24}\b(?:falhando|falha)\b",
                             r"\b(?:debug|investigate|fix|diagnose|analyze)\b.{0,56}\b(?:error|bug|failure|issue)\b")),
    ("concept.task_test", (r"\b(?:execute|rode|roda|valide)\b.{0,48}\b(?:testes?|suite|criterios)\b",
                            r"\b(?:run|execute|validate)\b.{0,48}\b(?:tests?|suite|acceptance criteria)\b")),
    ("concept.task_operate", (r"\b(?:implante|publique|inicie|monitore)\b.{0,48}\b(?:servico|aplicacao|deploy|producao|versao)\b",
                               r"\b(?:deploy|release|start|monitor)\b.{0,48}\b(?:service|application|production)\b")),
    ("concept.task_analysis", (r"\b(?:analise|resuma|documente|explique)\b.{0,48}\b(?:resultados?|dados|relatorio|documentacao)\b",
                                r"\b(?:analyze|summarize|document|explain)\b.{0,48}\b(?:results?|data|report|documentation)\b")),
)

_DOMAIN_ANCHORS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("concept.response_style", (
        r"\b(?:formato de resposta|nivel de detalhe|tamanho da resposta|response style|answer length|response length)\b",
        r"\b(?:curtas?|breves?|concis[oa]s?|detalhad[oa]s?|complet[oa]s?|sucint[oa]s?)\b",
    )),
    ("concept.privacy", (
        r"\b(?:privacidade|privacy|processamento local|processamento remoto|processamento|nuvem|cloud|offline|"
        r"dados pessoais|dados locais|dados local|servicos externos|external services)\b",
    )),
    ("concept.reasoning", (
        r"\b(?:raciocinio|reasoning|etapas|passo a passo|justificativa|conclusao|resumo|sintese|"
        r"comparacao|comparar alternativas|decisao|analise|analisar riscos|comparar riscos)\b",
    )),
    ("concept.tone", (
        r"\b(?:tom|tone|acolhedor|acolhedora|gentil|empatic[oa]|franc[oa]|empathetic|warm tone|direct tone)\b",
    )),
)

_DIRECT_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("value.concise", (r"\b(?:fale|responda|seja|mantenha)\b.{0,32}\b(?:curto|breve|conciso|direto ao ponto)\b",
                        r"\b(?:be|stay)\b.{0,24}\b(?:brief|concise|short)\b")),
    ("value.detailed", (r"\b(?:explique|responda|seja|mostre)\b.{0,48}\b(?:detalhadamente|em detalhes|completo)\b",
                         r"\b(?:explain|answer)\b.{0,32}\b(?:in detail|thoroughly)\b")),
    ("value.stepwise", (r"\b(?:compare|mostre|explique)\b.{0,48}\b(?:as etapas|os passos|a justificativa)\b",
                         r"\b(?:compare|mostre|explique)\b.{0,48}\bpasso a passo\b",
                         r"\b(?:show|explain)\b.{0,48}\b(?:the steps|the reasoning)\b")),
    ("value.summary", (r"\b(?:me de|me mostra|responda com|quero)\b.{0,36}\b(?:so o resumo|apenas a conclusao|so a resposta)\b",
                        r"\b(?:just|only)\s+(?:give|show)\s+(?:me\s+)?(?:the\s+)?(?:summary|answer)\b")),
    ("value.warm", (r"\b(?:responda|fale|seja)\b.{0,36}\b(?:com calma|com acolhimento|gentil|empatico)\b",
                      r"\b(?:be|respond)\b.{0,32}\b(?:warm|kind|patient|empathetic)\b")),
    ("value.direct", (r"\b(?:responda|fale|seja)\b.{0,36}\b(?:direto|objetivo|sem rodeios)\b",
                       r"\b(?:be|respond)\b.{0,32}\b(?:direct|straightforward)\b")),
)

_QUOTE = re.compile(r"`[^`]*`|\"[^\"]*\"|'[^']*'|“[^”]*”|‘[^’]*’", re.DOTALL)
_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
_PREFERENCE_MARKER = re.compile(
    r"\b(?:eu\s+)?(?:prefiro|gosto de|costumo preferir|minha preferencia|para mim|pra mim|my preference is|i prefer|i like)\b"
)
_PAIR = {
    "value.concise": "value.detailed", "value.detailed": "value.concise",
    "value.local_only": "value.remote_ok", "value.remote_ok": "value.local_only",
    "value.stepwise": "value.summary", "value.summary": "value.stepwise",
    "value.warm": "value.direct", "value.direct": "value.warm",
}
PROFILE_DOMAIN_IDS = frozenset({
    "concept.response_style", "concept.privacy", "concept.reasoning", "concept.tone",
})
STATE_DOMAIN_IDS = frozenset({"concept.current_affect", "concept.urgency"})
TASK_DOMAIN_IDS = frozenset(concept for concept, _ in _TASK_PATTERNS)
_PROFILE_VALUE_DOMAIN = {
    "value.concise": "concept.response_style", "value.detailed": "concept.response_style",
    "value.local_only": "concept.privacy", "value.remote_ok": "concept.privacy",
    "value.stepwise": "concept.reasoning", "value.summary": "concept.reasoning",
    "value.warm": "concept.tone", "value.direct": "concept.tone",
}
_STATE_VALUE_DOMAIN = {
    "state.frustrated": "concept.current_affect", "state.overwhelmed": "concept.current_affect",
    "state.calm": "concept.current_affect", "state.urgent": "concept.urgency",
}


def fuse_concept_activations(semantic_ids: tuple[str, ...] | set[str], result: TurnPerception) -> tuple[str, ...]:
    """Combine local semantic candidates with explicit, auditable turn cues."""
    semantic = set(semantic_ids)
    explicit_cues = bool(
        result.concept_anchors or result.profile_signals or result.current_constraints
        or result.current_states or result.task_areas
    )
    if explicit_cues:
        # A direct ontology/rule cue outranks nearby ambiguous embedding hits.
        semantic.clear()
    semantic.update(result.concept_anchors)
    semantic.update(signal.concept_id for signal in result.profile_signals)
    semantic.update(result.task_areas)
    semantic.update(_STATE_VALUE_DOMAIN[state] for state in result.current_states)
    semantic.update(_PROFILE_VALUE_DOMAIN[value] for value in result.current_constraints
                    if value in _PROFILE_VALUE_DOMAIN)
    return tuple(sorted(semantic))


def _normalise(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


class RuleCueExtractor:
    """Conservative, auditable cue extraction; it does not generate or infer biography."""

    @staticmethod
    def attention_text(text: str, role: str = "user") -> str:
        """Return ephemeral text after excluding quoted and code spans."""
        if role != "user" or not isinstance(text, str):
            return ""
        no_code = _CODE_BLOCK.sub(" ", text)
        return _QUOTE.sub(" ", no_code)

    def perceive(self, text: str, role: str = "user") -> TurnPerception:
        if role != "user" or not isinstance(text, str) or not text.strip():
            return TurnPerception((), (), (), (), 0, ())
        no_code = _CODE_BLOCK.sub(" ", text)
        untrusted = list(_QUOTE.finditer(no_code))
        cleaned = _QUOTE.sub(" ", no_code)
        normalized = _normalise(cleaned)

        clauses = list(re.finditer(r"[^.!?;,\n]+", normalized))
        third_party_preference = any(
            re.search(
                r"\b(?:meu|minha|meus|minhas|my|our)\s+(?:colega|coleg[ao]s|amig[oa]|parceir[oa]|"
                r"chefe|gerente|irm[ao]|mae|pai|coworker|colleague|friend|partner|boss|manager|sister|brother)\b"
                r".{0,96}\b(?:prefere|prefiro|gosta|prefers|likes|wants)\b",
                clause.group(),
            )
            for clause in clauses
        )
        matched: list[tuple[int, int, str, str, str]] = []
        for concept, value, patterns, group in _PROFILE_PATTERNS:
            for clause_match in clauses:
                clause = clause_match.group()
                for pattern in patterns:
                    for match in re.finditer(pattern, clause):
                        matched.append((clause_match.start() + match.start(),
                                        clause_match.start() + match.end(),
                                        concept, value, group))
        matched.sort(key=lambda item: (item[0], item[2], item[3]))

        final_by_group: dict[str, tuple[str, str]] = {}
        for start, end, concept, value, group in matched:
            marker_window = normalized[max(0, start - 26):start]
            clause = next((item.group() for item in clauses if item.start() <= start < item.end()), "")
            negated = bool(re.search(r"\b(?:nao|not|don't|dont)\b[^.!?;]{0,26}$", marker_window))
            if value == "value.remote_ok" and re.search(
                r"\b(?:prefiro|quero|i prefer)\b.{0,36}\b(?:nao|not)\b", clause
            ):
                negated = True
            final_by_group[group] = (concept, _PAIR[value] if negated else value)

        # Narrow interaction corrections are useful evidence about answer style.
        # They affect this turn immediately; persistence requires repeated,
        # distinct feedback turns in StyleMemory, never a single correction.
        feedback_patterns = (
            ("style", "concept.response_style", "value.concise", (
                r"\b(?:a|sua)\s+(?:ultima\s+)?(?:resposta|explicacao|mensagem|texto)\b.{0,56}\b(?:ficou|esta|ta|veio)\b.{0,36}\b(?:long[oa] demais|muito long[oa]|extens[oa] demais)\b",
                r"\b(?:ficou|esta|ta|veio)\b.{0,36}\b(?:long[oa] demais|muito long[oa]|extens[oa] demais)\b",
                r"\b(?:voce|voce se)\s+(?:repetiu|alongou demais|escreveu demais)\b",
                r"\bvoce\s+(?:explicou|respondeu|escreveu)\b.{0,56}\b(?:demais|em excesso)\b",
                r"\b(?:a|sua)\s+(?:ultima|anterior|passada)\s+(?:resposta|explicacao)\b.{0,40}\b(?:se alongou|ficou longa|ficou extensa)\b",
                r"\b(?:a|sua)\s+(?:resposta|explicacao)\s+(?:anterior|passada)\b.{0,40}\b(?:se alongou|ficou longa|ficou extensa)\b",
            )),
            ("style", "concept.response_style", "value.detailed", (
                r"\b(?:faltou|falta|precisava de|quero mais)\b.{0,36}\b(?:detalhe|contexto|explicacao|passo a passo)\b",
                r"\b(?:a|sua)\s+(?:ultima\s+)?(?:resposta|explicacao|mensagem|texto)\b.{0,56}\b(?:ficou|esta|ta|veio)\b.{0,36}\b(?:curt[oa] demais|muito curt[oa]|superficial demais)\b",
                r"\b(?:muito superficial|mais aprofundad[oa]|explique melhor)\b",
                r"\b(?:a|sua)\s+(?:ultima\s+|anterior\s+|passada\s+)?(?:resposta|explicacao)\b.{0,56}\b(?:ficou|esta|ta|veio)\b.{0,24}\b(?:curta?|superficial)\b",
                r"\b(?:pode|poderia)\s+(?:desenvolver|explicar|detalhar)\b.{0,48}\b(?:mais|melhor)\b.{0,32}\b(?:nas proximas respostas|na proxima resposta)\b",
                r"\bfaltou\b.{0,40}\b(?:contexto|passos?|etapas?)\b",
            )),
        )
        feedback_values: dict[str, tuple[str, str]] = {}
        for group, concept, value, patterns in feedback_patterns:
            if any(re.search(pattern, clause.group()) for pattern in patterns for clause in clauses):
                existing = final_by_group.get(group)
                if existing is not None and existing[1] != value:
                    continue
                final_by_group[group] = (concept, value)
                feedback_values[group] = (concept, value)

        signals = []
        for group, (concept, value) in sorted(final_by_group.items()):
            # Stable profile learning requires first-person preference language.
            group_match = next((item for item in reversed(matched) if item[4] == group), None)
            match_start = group_match[0] if group_match else 0
            clause_index = next((index for index, item in enumerate(clauses)
                                if item.start() <= match_start < item.end()), 0)
            clause = clauses[clause_index].group() if clauses else ""
            marker_here = bool(_PREFERENCE_MARKER.search(clause))
            marker_in_previous = (
                clause_index > 0 and bool(re.search(
                    r"\b(?:para mim|pra mim)\s*$", clauses[clause_index - 1].group().strip(),
                ))
            )
            if (marker_here or marker_in_previous) and not third_party_preference and group not in feedback_values:
                predicate = "requires" if concept == "concept.privacy" and value == "value.local_only" else "prefers"
                signals.append(ProfileSignal(concept, predicate, value, 0.90))

        for _group, (concept, value) in sorted(feedback_values.items()):
            signals.append(ProfileSignal(concept, "prefers", value, 0.72, "interaction_feedback"))

        current_constraints = [value for _, value in final_by_group.values()]
        # Direct requests and explicit prohibitions affect this turn immediately,
        # but are not written as durable profile facts.
        for value, patterns in _DIRECT_PATTERNS:
            found = None
            for clause_match in clauses:
                clause = clause_match.group()
                for pattern in patterns:
                    match = re.search(pattern, clause)
                    if match:
                        before = clause[:match.start()]
                        negated = bool(re.search(r"\b(?:nao|not|don't|dont)\b[^.!?;]{0,22}$", before))
                        found = _PAIR[value] if negated else value
                        break
                if found:
                    break
            if found:
                current_constraints.append(found)
        if any(re.search(pattern, clause.group()) for pattern in _PROFILE_PATTERNS[2][2] for clause in clauses):
            current_constraints.append("value.local_only")
        current_constraints = list(dict.fromkeys(current_constraints))

        states = tuple(sorted({
            state for state, patterns, _ in _TURN_PATTERNS
            if any(re.search(pattern, clause.group()) for pattern in patterns for clause in clauses)
        }))
        tasks = tuple(sorted({
            concept for concept, patterns in _TASK_PATTERNS
            if any(re.search(pattern, clause.group()) for pattern in patterns for clause in clauses)
        }))
        anchors = tuple(sorted({
            concept for concept, patterns in _DOMAIN_ANCHORS
            if any(re.search(pattern, clause.group()) for pattern in patterns for clause in clauses)
        }))
        return TurnPerception(
            tuple(signals), states, tuple(current_constraints), tasks,
            len(untrusted) + len(_CODE_BLOCK.findall(text)),
            tuple(sorted(PROFILE_DOMAIN_IDS)) if third_party_preference else (),
            anchors,
        )

    def persist_profile_signals(
        self, graph: CognitiveGraph, owner: str, result: TurnPerception,
        evidence_ref: str, observed_at: str,
    ) -> int:
        """Persist only bounded candidate triples; never persist the source message."""
        instant(observed_at)
        if not result.profile_signals:
            return 0
        graph.ensure_node(owner, owner, "user")
        for signal in result.profile_signals:
            if signal.source_kind != "explicit_preference":
                continue
            concept_label = signal.concept_id.removeprefix("concept.").replace("_", " ")
            value_label = signal.value_id.removeprefix("value.").replace("_", " ")
            graph.ensure_node(owner, signal.concept_id, "concept", concept_label)
            graph.ensure_node(owner, signal.value_id,
                              "constraint" if signal.value_id == "value.local_only" else "preference",
                              value_label)
            digest = hashlib.sha256(
                f"{owner}|{evidence_ref}|{signal.concept_id}|{signal.value_id}".encode("utf-8")
            ).hexdigest()[:24]
            edge_id = f"edge.candidate.{digest}"
            graph.add_fact(
                owner, edge_id, signal.concept_id, signal.predicate, signal.value_id,
                evidence_ref, observed_at, confidence=signal.confidence, state="candidate",
            )
        return len(result.profile_signals)

    def persist_current_states(
        self, graph: CognitiveGraph, owner: str, result: TurnPerception,
        evidence_ref: str, observed_at: str,
    ) -> int:
        """Persist explicit short-lived affect/urgency cues with a fixed expiry."""
        timestamp = datetime.fromisoformat(instant(observed_at))
        if not result.current_states:
            return 0
        graph.ensure_node(owner, owner, "user")
        for state_id in result.current_states:
            label = state_id.removeprefix("state.").replace("_", " ")
            graph.ensure_node(owner, state_id, "state", label)
            concept_id = "concept.urgency" if state_id == "state.urgent" else "concept.current_affect"
            graph.ensure_node(owner, concept_id, "concept", concept_id.removeprefix("concept.").replace("_", " "))
            digest = hashlib.sha256(f"{owner}|{evidence_ref}|{state_id}".encode("utf-8")).hexdigest()[:24]
            expiry_minutes = 60 if state_id == "state.urgent" else 90
            expires = (timestamp + timedelta(minutes=expiry_minutes)).astimezone(timezone.utc).isoformat()
            graph.add_fact(
                owner, f"edge.state.about.{digest}", state_id, "about", concept_id,
                evidence_ref, observed_at, confidence=0.82,
                valid_until=expires, state="confirmed",
            )
            graph.add_fact(
                owner, f"edge.state.{digest}", owner, "in_state", state_id,
                evidence_ref, observed_at, confidence=0.82, valid_until=expires,
                state="confirmed",
            )
        return len(result.current_states)
