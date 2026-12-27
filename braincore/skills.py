"""Versioned, deterministic skill routing for Brain prepared turns.

Skills provide bounded response procedures. They do not grant tool access,
authorize effects, or write memory.
"""
from __future__ import annotations

from dataclasses import dataclass
import json


@dataclass(frozen=True)
class BrainSkill:
    skill_id: str
    version: int
    title: str
    task_domains: tuple[str, ...]
    procedure: tuple[str, ...]
    boundaries: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.skill_id.startswith("skill.") or len(self.skill_id) > 80:
            raise ValueError("skill id must use the skill.* namespace")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("skill version must be a positive integer")
        if not self.title.strip() or not self.task_domains:
            raise ValueError("skills require a title and at least one task domain")
        if any(not domain.startswith("concept.task_") for domain in self.task_domains):
            raise ValueError("skill domains must be task concept IDs")
        if not self.procedure or not self.boundaries:
            raise ValueError("skills require procedures and boundaries")
        if any(not item.strip() or len(item) > 240 for item in (*self.procedure, *self.boundaries)):
            raise ValueError("skill guidance must be short, non-empty text")


@dataclass(frozen=True)
class SkillActivation:
    skill_id: str
    matched_task_domains: tuple[str, ...]


_DEFAULT_SKILLS = (
    BrainSkill(
        "skill.planning", 1, "Planejamento verificável",
        ("concept.task_planning",),
        ("Declare objetivo, evidências disponíveis, lacunas e critérios de conclusão.",
         "Separe fatos observados de hipóteses e proponha checagens que possam refutá-las."),
        ("Um plano não é autorização para executar efeitos externos.",
         "Não preencha lacunas com fatos presumidos."),
    ),
    BrainSkill(
        "skill.code_change", 1, "Mudança de código",
        ("concept.task_code",),
        ("Localize contratos, chamadores e testes antes de alterar o fluxo.",
         "Implemente a menor mudança que atende ao pedido e preserve trabalho não relacionado."),
        ("Não alegue que um comando ou efeito ocorreu sem resultado observado.",
         "Não amplie o escopo de arquivos sem necessidade demonstrável."),
    ),
    BrainSkill(
        "skill.debugging", 1, "Diagnóstico de falhas",
        ("concept.task_debug",),
        ("Reproduza a falha e registre o limite que a dispara.",
         "Compare hipóteses e use a menor checagem que diferencia as causas."),
        ("Uma correlação no log não prova a causa.",
         "Não esconda falhas ou resultados desconhecidos."),
    ),
    BrainSkill(
        "skill.validation", 1, "Validação",
        ("concept.task_test",),
        ("Escolha verificações ligadas aos critérios pedidos e às fronteiras afetadas.",
         "Registre comando, ambiente, resultado e limites do teste."),
        ("Um teste aprovado não prova cenários que ele não exercitou.",
         "Não apresente fixture sintético como evidência de uso real."),
    ),
    BrainSkill(
        "skill.operations", 1, "Operação controlada",
        ("concept.task_operate",),
        ("Consulte o estado atual antes de afirmar disponibilidade ou conclusão.",
         "Torne pré-condições, resultado, falha e recuperação observáveis."),
        ("Não confunda intenção com autorização ou execução.",
         "Não repita efeitos externos sem comprovar que a repetição é segura."),
    ),
    BrainSkill(
        "skill.evidence_analysis", 1, "Análise de evidências",
        ("concept.task_analysis",),
        ("Informe origem, amostra, contexto e método das medidas.",
         "Separe evidência, inferência e desconhecido; não atribua causalidade sem desenho que a sustente."),
        ("Números de um fixture não generalizam automaticamente.",
         "Não invente fonte, dado, consenso ou precisão não medida."),
    ),
)


class SkillRegistry:
    """Select reviewed skills by exact task-domain IDs from local perception."""

    def __init__(self, skills: tuple[BrainSkill, ...] = _DEFAULT_SKILLS) -> None:
        if not skills:
            raise ValueError("skill registry cannot be empty")
        ids = [skill.skill_id for skill in skills]
        if len(ids) != len(set(ids)):
            raise ValueError("skill IDs must be unique")
        self._skills = tuple(skills)
        self._by_id = {skill.skill_id: skill for skill in self._skills}

    @property
    def skills(self) -> tuple[BrainSkill, ...]:
        return self._skills

    def select(self, task_areas: tuple[str, ...]) -> tuple[SkillActivation, ...]:
        if any(not isinstance(area, str) for area in task_areas):
            raise TypeError("task areas must be text IDs")
        observed = set(task_areas)
        return tuple(
            SkillActivation(skill.skill_id, tuple(
                domain for domain in skill.task_domains if domain in observed
            ))
            for skill in self._skills
            if any(domain in observed for domain in skill.task_domains)
        )

    def context(self, activations: tuple[SkillActivation, ...]) -> str:
        items = []
        seen: set[str] = set()
        for activation in activations:
            skill = self._by_id.get(activation.skill_id)
            if skill is None or activation.skill_id in seen:
                raise ValueError("activation contains an unknown or duplicate skill")
            seen.add(activation.skill_id)
            expected = tuple(domain for domain in skill.task_domains
                             if domain in activation.matched_task_domains)
            if not expected or expected != activation.matched_task_domains:
                raise ValueError("activation domains do not match the registered skill")
            items.append({
                "id": skill.skill_id,
                "version": skill.version,
                "title": skill.title,
                "matched_task_domains": list(activation.matched_task_domains),
                "procedure": list(skill.procedure),
                "boundaries": list(skill.boundaries),
            })
        return json.dumps({"schema": "brain-skills-v1", "skills": items},
                          ensure_ascii=True, separators=(",", ":"))

    def skill_ids(self) -> frozenset[str]:
        return frozenset(self._by_id)
