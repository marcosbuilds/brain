use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EffortLevel {
    Low,
    #[default]
    Medium,
    High,
    Extra,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgentStage {
    pub id: &'static str,
    pub label: &'static str,
    pub instructions: &'static str,
    pub max_output_tokens: u32,
}

const HIGH_STAGES: &[AgentStage] = &[
    AgentStage {
        id: "planner",
        label: "Planejamento",
        instructions: "Extraia objetivo, restrições, evidências disponíveis e desconhecidos. Separe observação de proposta. Não escreva a resposta final.",
        max_output_tokens: 512,
    },
    AgentStage {
        id: "critic",
        label: "Revisão crítica",
        instructions: "Procure contradições, premissas sem suporte, riscos de privacidade e ações sem prova. Cite o trecho ou evidência fornecida que sustenta cada crítica. Não escreva a resposta final.",
        max_output_tokens: 512,
    },
    AgentStage {
        id: "synthesizer",
        label: "Síntese",
        instructions: "Responda ao usuário em JSON do contrato final. Compare as alegações com o pedido original e os relatórios. Preserve cada bloqueio ou desconhecido crítico apontado pelo revisor; não transforme propostas em estado observado.",
        max_output_tokens: 512,
    },
];

const EXTRA_STAGES: &[AgentStage] = &[
    AgentStage {
        id: "planner",
        label: "Planejamento",
        instructions: "Extraia objetivo, restrições, evidências disponíveis e desconhecidos. Decomponha só o necessário. Não escreva a resposta final.",
        max_output_tokens: 768,
    },
    AgentStage {
        id: "task_specialist",
        label: "Especialista da tarefa",
        instructions: "Resolva a parte técnica principal usando apenas o contexto fornecido. Liste verificações que poderiam falsificar a solução. Não alegue ações executadas e não escreva a resposta final.",
        max_output_tokens: 768,
    },
    AgentStage {
        id: "critic",
        label: "Revisão crítica",
        instructions: "Ataque a solução e os dados. Encontre contradições, omissões, evidência insuficiente e condições de parada inseguras. Não escreva a resposta final.",
        max_output_tokens: 768,
    },
    AgentStage {
        id: "synthesizer",
        label: "Síntese",
        instructions: "Responda ao usuário em JSON do contrato final. Compare as alegações com o pedido original e os relatórios. Preserve cada bloqueio ou desconhecido crítico apontado pelo revisor; não transforme propostas em estado observado.",
        max_output_tokens: 768,
    },
];

const MAX_STAGES: &[AgentStage] = &[
    AgentStage {
        id: "planner",
        label: "Planejamento",
        instructions: "Extraia objetivo, restrições, evidências disponíveis, desconhecidos e critérios de aceitação. Decomponha o trabalho em perguntas distintas. Não escreva a resposta final.",
        max_output_tokens: 768,
    },
    AgentStage {
        id: "task_specialist",
        label: "Especialista da tarefa",
        instructions: "Resolva a questão técnica principal. Use fatos do contexto, exponha limites e proponha verificações que possam refutar a hipótese. Não alegue ações executadas e não escreva a resposta final.",
        max_output_tokens: 1024,
    },
    AgentStage {
        id: "skill_specialist",
        label: "Especialista em skills",
        instructions: "Avalie quais skills realmente se aplicam ao contexto recebido. Se nenhuma skill foi fornecida ou pertinente, diga isso explicitamente. Separe o que uma skill recomenda do que foi observado; não afirme que um arquivo, teste ou mudança existe sem evidência. Não escreva a resposta final.",
        max_output_tokens: 1024,
    },
    AgentStage {
        id: "critic",
        label: "Auditoria adversarial",
        instructions: "Verifique cada alegação de especialista contra o pedido original e as evidências fornecidas. Liste contradições, números incorretos, etapas inventadas, riscos e desconhecidos críticos. Não aprove um bloqueio sem evidência e não escreva a resposta final.",
        max_output_tokens: 1024,
    },
    AgentStage {
        id: "synthesizer",
        label: "Síntese verificada",
        instructions: "Responda ao usuário em JSON do contrato final. Compare cada alegação com o pedido original e todos os relatórios. Preserve cada bloqueio ou desconhecido crítico do auditor; marque contradições como não resolvidas. Identifique claramente fatos observados, inferências e propostas. Não alegue alteração de código, teste, efeito de host ou ganho sem evidência explícita.",
        max_output_tokens: 1024,
    },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EffortProfile {
    pub memory_items: usize,
    pub execution_events: usize,
    /// Aggregate requested output ceiling across all backend calls in one turn.
    pub max_output_tokens: u32,
    pub stages: &'static [AgentStage],
    pub guidance: &'static str,
}

impl EffortLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Extra => "extra",
            Self::Max => "max",
        }
    }

    pub const fn profile(self) -> EffortProfile {
        match self {
            Self::Low => EffortProfile {
                memory_items: 3,
                execution_events: 8,
                max_output_tokens: 512,
                stages: &[],
                guidance: "Use the smallest sufficient response. For a simple request, answer directly; still respect evidence, privacy, and approval rules.",
            },
            Self::Medium => EffortProfile {
                memory_items: 6,
                execution_events: 16,
                max_output_tokens: 768,
                stages: &[],
                guidance: "Use standard care: identify the objective, constraints, relevant evidence, and unknowns; check the result before returning it.",
            },
            Self::High => EffortProfile {
                memory_items: 8,
                execution_events: 24,
                max_output_tokens: 1536,
                stages: HIGH_STAGES,
                guidance: "Use the planner, critical reviewer, and synthesizer stages. Preserve uncertainty and return a concise result.",
            },
            Self::Extra => EffortProfile {
                memory_items: 10,
                execution_events: 28,
                max_output_tokens: 3072,
                stages: EXTRA_STAGES,
                guidance: "Use a planner, task specialist, critical reviewer, and synthesizer. Check assumptions and failure consequences; do not equate more calls with better quality.",
            },
            Self::Max => EffortProfile {
                memory_items: 12,
                execution_events: 32,
                max_output_tokens: 4864,
                stages: MAX_STAGES,
                guidance: "Use the planner, task specialist, applicable-skill specialist, adversarial auditor, and synthesizer. Use the full multi-stage review for this selected level, while keeping each role bounded and the public answer concise.",
            },
        }
    }

    pub fn configured_profiles_summary() -> String {
        let levels = [Self::Low, Self::Medium, Self::High, Self::Extra, Self::Max];
        let profiles = levels
            .into_iter()
            .map(|level| {
                let profile = level.profile();
                let calls = profile.stages.len().max(1);
                let stages = if profile.stages.is_empty() {
                    String::new()
                } else {
                    profile
                        .stages
                        .iter()
                        .map(|stage| format!("{}={}", stage.id, stage.max_output_tokens))
                        .collect::<Vec<_>>()
                        .join("+")
                };
                let stage_suffix = if stages.is_empty() {
                    String::new()
                } else {
                    format!("[{stages}]")
                };
                format!(
                    "{}={}/{}call{stage_suffix}",
                    level.as_str(),
                    profile.max_output_tokens,
                    calls
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        let medium = Self::Medium.profile().max_output_tokens;
        let max = Self::Max.profile().max_output_tokens;
        format!(
            "Effort output caps per turn: {profiles}; max/medium={max}/{medium}={:.2}x. These are caps, not actual usage. One backend model; inputs repeat; a larger cap does not guarantee quality.",
            f64::from(max) / f64::from(medium)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omitted_effort_defaults_to_medium() {
        let level = serde_json::from_str::<Option<EffortLevel>>("null")
            .expect("null is a valid absent optional field")
            .unwrap_or_default();
        assert_eq!(level, EffortLevel::Medium);
    }

    #[test]
    fn effort_profiles_have_strictly_increasing_aggregate_budgets() {
        let profiles = [
            EffortLevel::Low.profile(),
            EffortLevel::Medium.profile(),
            EffortLevel::High.profile(),
            EffortLevel::Extra.profile(),
            EffortLevel::Max.profile(),
        ];
        for pair in profiles.windows(2) {
            assert!(pair[0].memory_items < pair[1].memory_items);
            assert!(pair[0].execution_events < pair[1].execution_events);
            assert!(pair[0].max_output_tokens < pair[1].max_output_tokens);
        }
        assert_eq!(EffortLevel::Medium.profile().max_output_tokens, 768);
    }

    #[test]
    fn agent_stage_caps_sum_to_the_configured_turn_budget() {
        for level in [EffortLevel::High, EffortLevel::Extra, EffortLevel::Max] {
            let profile = level.profile();
            let stage_total = profile
                .stages
                .iter()
                .map(|stage| stage.max_output_tokens)
                .sum::<u32>();
            assert_eq!(stage_total, profile.max_output_tokens, "{}", level.as_str());
        }
        assert_eq!(EffortLevel::Extra.profile().max_output_tokens, 4 * 768);
        assert!(EffortLevel::Max.profile().max_output_tokens >= 4 * 768);
        assert_eq!(EffortLevel::Max.profile().stages.len(), 5);
    }

    #[test]
    fn effort_level_uses_the_public_lowercase_contract() -> Result<(), serde_json::Error> {
        for level in [
            EffortLevel::Low,
            EffortLevel::Medium,
            EffortLevel::High,
            EffortLevel::Extra,
            EffortLevel::Max,
        ] {
            let value = serde_json::to_string(&level)?;
            assert_eq!(serde_json::from_str::<EffortLevel>(&value)?, level);
            assert_eq!(value, format!("\"{}\"", level.as_str()));
        }
        assert!(serde_json::from_str::<EffortLevel>("\"extreme\"").is_err());
        Ok(())
    }

    #[test]
    fn configured_profile_summary_tracks_the_live_stage_tables() {
        let summary = EffortLevel::configured_profiles_summary();
        assert!(summary.contains("medium=768/1call"));
        assert!(summary.contains("extra=3072/4call"));
        assert!(summary.contains("max=4864/5call"));
        assert!(summary.contains("max/medium=4864/768=6.33x"));
        assert!(summary.contains("not actual usage"));
        assert!(summary.contains("inputs repeat"));
    }
}
