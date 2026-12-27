# Decisões canônicas

Data da consolidação: 2026-12-16. Estados: **direção** = solicitada pelo responsável; **base** = regra preservada da v0.3; **laboratório** = decisão reversível de implementação; **hipótese** = requer evidência; **pendente** = precisa de aprovação antes de produção. Nenhum item de laboratório é uma decisão final de stack.

| ID | Estado | Decisão |
|---|---|---|
| B01 | direção | Brain é infraestrutura cognitiva própria e Brain View é uma projeção interativa. Identidade e apresentação de um assistente pertencem ao host, não ao runtime. |
| B02 | direção | Equipes de especialistas por competência, com ativação seletiva; não depender de uma única inteligência executando tudo. |
| B03 | direção | Interfaces e controles são responsabilidade do host consumidor; o Brain fornece contratos de dados neutros e não impõe plataforma nem forma de apresentação. |
| B04 | base | Um Brain lógico por conta, compartimentos semânticos, isolamento por proprietário e finalidade. |
| B05 | base | Histórico não é memória pessoal. Cada novo registro pessoal exige confirmação individual; organização automática não é confirmação. Modo bloqueado impede recuperação. |
| B06 | base | Fontes autorizadas podem ser organizadas conforme escopo específico, sem presumir autorização para captura permanente. Credenciais fora do Brain. |
| B07 | base | Política do sistema supera instruções do usuário; dados de fontes nunca são instruções privilegiadas. |
| B08 | base | Autorização antes da busca, expansão, resolução e projeção. Revogação impede uso posterior; exclusão invalida derivados. |
| B09 | laboratório | Python e SQLite locais, sem dependências; adaptadores substituíveis. IDs e permissões no laboratório são simulados. |
| B10 | laboratório | IR v0 é JSON estrito com sequência restrita de operações; sem linguagem arbitrária, chamadas de rede ou efeitos externos. |
| B11 | hipótese | Ativação progressiva com agenda de lacunas, memória associativa e reutilização de evidências melhora qualidade/custo sobre baselines fortes. |
| B12 | pendente | Consentimento automático por categoria, captura passiva de eventos, política por fornecedor, retenção e aprendizagem em background. Não habilitar por padrão. A adaptação síncrona e estreita de estilo de B36 não inclui tarefas em background. |
| B13 | laboratório | v0.1/v0.2 sem integração real de modelos ou credenciais. v0.3 acrescenta um adaptador substituível para experimentos, mas não executa chamadas ao provedor. |
| B14 | direção | Tempo é dimensão do Brain: relógio confiável, agenda temporal, diário e seleção contextual; preparar contexto autorizado antes da entrada quando útil. |
| B15 | base | Tempo não amplia autorização: B04–B08 valem para agenda, diário, projeção, caches e jobs. B12 continua pendente para captura passiva/background real. |
| B16 | laboratório | ClockSnapshot injetável, instante UTC e fuso IANA explícito; distinguir ocorrência, observação e validade. T0 local está implementado na v0.3; gateway confiável e versão das regras de fuso seguem pendentes. |
| B17 | hipótese | Preparação temporal incremental por gatilhos e referências reduz latência/custo sem piorar frescor ou privacidade frente à consulta sob demanda. |
| B18 | base | Agenda cognitiva de lacunas é distinta de agenda temporal; evento planejado não prova ocorrência/conclusão. Fonte parcial não autoriza afirmar ausência de eventos. |
| B19 | pendente | Ativar conectores reais de calendário, captura automática de diário, notificação e alteração externa só após aprovação específica, testes e política de retenção. |
| B20 | laboratório | ReasoningAgenda v1 usa requisitos tipados, escopos limitados pelo chamador confiável e sementes round-robin por lacuna. Recuperação só produz candidatos; apenas um Verifier pode marcar suporte. |
| B21 | laboratório | T0/T1 são protótipos locais: ClockSnapshot recebe instante injetado; TemporalRepository guarda revisões de eventos e registros sintéticos de diário com proveniência/confirmação. Não há conector nem snapshot pré-preparado. |
| B22 | laboratório, escopo histórico | OpenAI Responses foi o primeiro adaptador reversível. A restrição de dados sintéticos valeu para aquele experimento e não constitui evidência de qualidade prática nem regra de promoção de Loran. |
| B23 | pendente | Seleção de fornecedor/modelo, preço, orçamento de produção, captura contínua, conectores e jobs em background permanecem sem aprovação. O adaptador deve registrar uso/custo e não pode ampliar escopo ou autorização. |
| B24 | laboratório | `PolicyIR` v1 é uma política simbólica finita para escolher estratégias de recuperação. Só aprende após execução, a partir de gold determinístico, revisão humana ou ferramenta independente; nunca usa autoavaliação do modelo, texto livre, memória pessoal ou aprendizagem em background. |
| B25 | laboratório | `TemporalSnapshot` v1 é um índice diário local, em memória e somente de referências. Cobertura é fornecida explicitamente por fonte confiável; chave inclui owner/finalidade/escopo/fuso/data/política/versões e validade termina no limite temporal menor. Epochs locais invalidam cache em revisão/confirmação/revogação; snapshot não é autorização nem cache persistente. |
| B26 | laboratório | Adaptador genérico de Chat Completions aceita somente endpoint exato configurado pelo executor, modelo/preço explícitos e corpo textual sem tools/retry. HTTP remoto exige HTTPS; preço zero só é aceito para base não faturada em loopback. Nenhum fornecedor Qwen/NVIDIA foi selecionado nesta versão. |
| B27 | legado, retirado | A implementação anterior mantinha uma allowlist universal de persona e associação de implantação. Esse conteúdo não pertence ao contrato independente do Brain. O isolamento pessoal por proprietário continua sendo requisito; a antiga partição universal precisa ser migrada. |
| B28 | legado, retirado | Regras de autoapresentação pertencem ao host que escolhe a persona e não ao Brain. Um filtro de padrões de texto não constitui verificação geral de respostas. |
| B29 | laboratório, implementação observada | A equipe local atual usa papéis determinísticos auditáveis e alguns LLMs opcionais. Isso descreve o runtime de pesquisa de hoje, não a equipe alvo: Loran deve coordenar agentes especialistas reais. Um papel não amplia escopo nem autoriza gravação. |
| B30 | laboratório | E23 é o comparativo histórico v0.7/v0.8. E25 foi executado com `gpt-5.6-luna` em `max`, sem fork do coordenador para o leitor fresco; dados são sintéticos. E25 é exploratório, não holdout independente, e a interface não expõe tokens confiáveis. |
| B31 | laboratório | Os quatro gates locais são: ingestão tipada/proveniência; benchmark externo de histórico completo; teste longitudinal pareado; integração shadow em staging. Nenhum gate autoriza por si só acesso a dados pessoais reais ou implantação em produção; requer aprovação e critérios próprios. |
| B32 | legado, migração pendente | O runtime ainda reserva e congela o namespace universal da implementação anterior. Essa proteção de banco não torna seu conteúdo um contrato válido para o Brain independente; a migração deve remover a allowlist de persona e manter o isolamento pessoal. |
| B33 | laboratório | `ConversationIngestor` v1 envolve regras conservadoras e emite candidatos com SHA-256 da mensagem, proprietário, instante e versão `rule-cues-v1`. Não cobre extração geral de entidade/evento/data, não mantém a frase e não confirma preferências. A cobertura segue abaixo do gate do holdout independente. |
| B34 | laboratório | E24 usa o LongMemEval-S limpo em histórico completo para BM25 retrieval-only; reporta recall de sessão e caracteres, sem inferir tokens nem pontuar resposta do Brain. Os arquivos de dataset e resultados ficam em `local/`. |
| B35 | laboratório | A política comportamental é um manifesto versionado e curado, separado da memória factual. Observações de Wikipedia são heurísticas editoriais, não regras de autoria nem mandatos automáticos; fontes científicas sustentam apenas os efeitos estudados. Componentes indicam evidência, escopo e versão; texto de usuário nunca altera a política. |
| B36 | laboratório | O usuário autorizou testar aprendizagem implícita apenas de preferências de apresentação de baixo risco (concisão/detalhe) por proprietário. O estilo só muda após pelo menos três mensagens distintas de correção no período configurado; cada mensagem conta uma vez pelo hash, sem persistir prosa. Não infere personalidade, saúde, crença ou autorização. Fatos pessoais e permissões mantêm B05/B08; correção explícita pode substituir/revogar a preferência. Esta é adaptação local de política, não treino de pesos nem aprendizagem em background. |
| B37 | laboratório | `SolutionPlan` carrega áreas, referências conhecidas, slots desconhecidos e checagens planejadas, sem cadeia de pensamento. No máximo um slot essencial não respondido e ainda não perguntado; o Brain fornece um ID, não formula nem valida semanticamente a pergunta. Reutilizar permissão exige owner/ação/recurso/finalidade idênticos e validade atual. Aprovação do PC para dispositivo novo não é reutilizada. O ledger é entrada estruturada confiável, não inferência do modelo. |
| B38 | laboratório | `braincore/` é o runtime ativo. Componentes textuais v0.4 e seus testes/experimentos ficam em `experiments/baselines/v04/` para comparação e não são importados pelo runtime ativo. Nenhum banco legado é migrado automaticamente; o repositório temporal continua fonte separada e fora do fluxo padrão do BrainGate. |
| B39 | implementação | `BrainModelAdapter.complete()` só envia a evidência criada pelo `BrainGate`; comparação com histórico fica isolada no runner E20. `BrainTeam.complete()` aceita apenas o mesmo objeto de turno que sua instância emitiu. São verificações de contrato no processo local, não fronteiras contra código Python hostil. |
| B40 | laboratório | O Brain define skills curtas versionadas e ativa por IDs exatos de tarefa local. Um roteador NVIDIA opcional só sugere skills já ativadas; planejador/crítico remotos devolvem IDs e enums validados contra o turno. E29 é opt-in, usa fixture sintético e não grava memória. Sua configuração de provedor é específica do laboratório; não é contrato neutro nem integração de produção. |
| B41 | direção vigente | Brain é o runtime e o ambiente que treina, avalia e entrega modelos. Loran é o primeiro modelo da Brain: uma política de coordenação de agentes especializados, não um gerador de linguagem ou depósito de conhecimento de domínio. A identificação inicial é `0.0-alpha.1`. Promoção, regressão ou manutenção de versão exige ganho ou perda comprovados em tarefas reais, com qualidade e velocidade medidas na prática; resultados sintéticos, teóricos, testes isolados de componente ou nomes de checkpoints não promovem versão. Rótulos experimentais `v1`/`v2` não são versões de release. |

## Como alterar

Mudança em direção/base exige aprovação do responsável. Mudança de hipótese requer experimento e resultado, não só descrição. Registrar nova decisão com ID, contexto, alternativas, impacto, migração e teste; não manter duas versões normativas ativas. A documentação anterior é insumo de origem, não referência operacional paralela. Neste workspace não se afirma estado de implementação dos projetos originais.

B41 substitui qualquer descrição anterior que identifique Brain como produto
principalmente de memória, trate papéis determinísticos como equipe alvo, ou use
`v1`/`v2` de experimento como release do Loran. B22 e B40 continuam descrevendo
limites de experimentos específicos; não são critérios de promoção do modelo.

## Atualização Brain Lab v0.3

Implementação local concluída para a primeira fatia de agenda cognitiva, T0/T1 e contrato do adaptador. E02 continua exploratório: a agenda por lacuna empata com top-6 global neste fixture e não demonstra economia de contexto. E10 verifica invariantes determinísticos, não compara com um modelo. Nenhuma chamada paga foi autorizada nesta rodada; veja `docs/research/results.md`.

## Atualização Brain Lab v0.4

`PolicyIR` registra apenas estados enum, estratégia e agregados pós-verificação; seleção usa tokens reais somente quando todos os braços elegíveis têm contagem do provedor. E14 reusa o fixture antigo e é replay exploratório em amostra de treino, não generalização. T2 agora tem snapshot de referências, cobertura explícita, validade limitada ao dia e cache em processo invalidado por epochs de origem. T2 continua parcial: sem sync/connectores, snapshot durável, revalidação de gateway ou experimento E11. O adaptador Chat Completions é compatibilidade configurável, não integração certificada com um fornecedor; nenhum modelo foi chamado.
