# Equipes e especialistas

## Papel do Loran na equipe alvo

Loran é o primeiro modelo da Brain e coordena os agentes especialistas. Os
especialistas carregam a competência de domínio e executam o trabalho; Loran
decide quem chamar, como coordenar as etapas e quando verificar ou parar. Essa
separação não exige que os pesos de Loran contenham o conhecimento dos
especialistas nem que Loran gere a resposta em português.

O estado descrito abaixo é implementação do laboratório, não a equipe alvo
completa: a maioria dos papéis de `BrainTeam` é determinística, e os poucos
especialistas LLM são opt-in. A política Loran ainda não está integrada a esse
runtime. Nomes de versão de estudos e checkpoints são identificadores de
experimento, nunca versões lançadas do modelo.

## Agente de navegação do laboratório

`lab/browser_agent.py` define o `BrowserNavigationAgent`, uma função LLM
com escopo restrito às ferramentas do Chrome. `BrainGate` e `BrainTeam` preparam
o turno e o runtime disponibiliza a capacidade; o agente de navegação decide se
usa uma ferramenta e opera uma ação por vez. A resposta final volta ao
compositor com um handoff de evidências observadas. O papel não recebe histórico
conversacional do host nem acesso direto ao CDP. Ele usa o mesmo endpoint e
modelo NVIDIA configurado pelo laboratório; não é um segundo modelo ou serviço.
CAPTCHAs e ações sem avanço visível encerram a tentativa e preservam a decisão
para a pessoa.

**Contrato ativo.** Especialista é uma competência com entrada, saída e limites; agente LLM é só uma implementação possível. `braincore/team.py` executa oito funções Python determinísticas antes do compositor. Os papéis locais recebem ativações, controles, candidatos, plano e pacotes tipados; os três especialistas NVIDIA opcionais recebem apenas o pedido transitório e os campos necessários ao seu contrato. Os relatórios tipados seguem no contexto de composição.

## Equipe local executável v0.9

| Ordem | Papel | Entrada estruturada | Limite de escrita |
|---:|---|---|---|
| 1 | `priority_protection` | controles do turno e conceitos suprimidos | não altera autorização |
| 2 | `affect` | estados atuais com TTL | não cria traço de personalidade |
| 3 | `reasoning` | áreas da tarefa e conceitos ativados | não cria fato novo |
| 4 | `skill_selector` | áreas de tarefa localmente reconhecidas | escolhe competências versionadas; não concede ferramentas |
| 5 | `universal_recall` | pacote universal fechado e read-only | consulta somente |
| 6 | `personal_recall` | pacote filtrado pelo proprietário | consulta somente |
| 7 | `memory_candidate` | sinais candidatos tipados | não confirma nem promove |
| 8 | `verifier` | namespaces e conjunto permitido de fatos | bloqueia pacote inválido |
| 9 | compositor | pedido atual mais pacote verificado | produz resposta; sem autorização de ferramentas |

Os oito papéis retornam relatórios de IDs/campos enum; a composição usa
`BrainModelAdapter`. Verificação falha fechada se houver alteração da forma,
escopo ou conjunto universal. Uma saída textual do modelo ainda pode exigir
adjudicação semântica: o guard atual detecta padrões explícitos de auto-rótulo,
não todas as paráfrases.

## Competências versionadas

`braincore/skills.py` define competências curtas e versionadas para
planejamento, mudança de código, diagnóstico, validação, operações e análise
de evidências. O `SkillRegistry` só ativa competências ligadas a IDs exatos de
áreas de tarefa já detectadas localmente. Cada competência contém passos e
limites; não cria fatos, não grava memória e não concede acesso a ferramentas.
O roteador NVIDIA só pode sugerir uma das competências que o Brain local já
ativou, ou responder `none`.

## Especialistas NVIDIA opcionais (laboratório)

`braincore/agent_runtime.py` oferece três papéis apenas quando o runner
E29 é invocado explicitamente: roteador fechado de competências com
`nvidia/nemotron-3.5-decision-8b` em `/v1/systemone`, revisor de plano e
crítico de evidência com `nvidia/nemotron-3.5-lightning-30b-a3b` em
`/v1/chat/completions`. O endpoint é fixo em HTTPS, a chave vem de uma variável
de ambiente legada e específica do laboratório, não há retries automáticos e as saídas são
reduzidas a IDs/códigos permitidos pelo turno antes do handoff.

O E29 passa o `PreparedTurn` validado a um cliente de modelo do host configurado
pelo runner. As credenciais pertencem ao host e ficam fora do Brain. Essa ligação
é específica do laboratório, não é um contrato neutro de integração. O caminho
remoto não é chamado por `BrainGate` ou `BrainTeam` automaticamente, não escreve
memória e não autoriza ferramentas. Só use o runner com fixture sintético; os
arquivos de métrica não guardam prompt nem resposta.

| Equipe | Papel | Entrada -> saída | Implementação preferencial |
|---|---|---|---|
| Percepção | Observer | evento permitido -> envelope | código/conector |
| Percepção | Interpreter | trecho -> entidades/intenção | classificador ou LLM |
| Escrita | Scribe | trecho + origem -> candidatos | regras/LLM com schema |
| Escrita | Linker | candidatos -> arestas sugeridas | índice/regras/LLM |
| Escrita | Archivist | duplicatas -> consolidação proposta | código + revisão |
| Escrita | Temporal | datas/versões -> conflitos/validade | regras e revisão |
| Leitura | Attention | pedido -> lacunas e escopos candidatos | regras/classificador/LLM |
| Leitura | Recall | lacuna -> pistas | índice |
| Leitura | Explorer | pistas -> evidências expandidas | grafo limitado |
| Raciocínio | Planner | requisitos -> DAG de operações | código/LLM validado |
| Raciocínio | Logic | restrições -> cálculo/teste | ferramentas determinísticas |
| Raciocínio | Hypothesis | lacunas -> hipóteses refutáveis | LLM sob demanda |
| Raciocínio | Critic | proposta -> falhas/contraexemplos | teste ou LLM |
| Regulação | Verifier | evidências -> estado de cobertura | regras + revisão quando necessário |
| Regulação | Governor | plano/custos -> autorização de execução | código obrigatório |
| Comunicação | Composer | pacote verificado -> resposta | modelo autorizado |

## Competências temporais adicionais (propostas v0.2)

Temporal, Observer, Scribe, Attention, Recall, Verifier e Governor continuam responsáveis pelos contratos existentes. Acrescentar apenas competências não cobertas, sem obrigar chamadas LLM:

| Papel | Entrada -> saída | Implementação preferencial |
|---|---|---|
| Clock | instante confiável e fuso autorizado -> ClockSnapshot | código |
| CalendarIndexer | revisão de evento -> índice de ocorrências | código e biblioteca de datas |
| DiaryCurator | episódio com origem -> registro/candidato com estado de confirmação | regras; modelo pequeno opcional |
| ContextPreparer | gatilho e escopo -> projeção temporal versionada | código, cache e índice |

Temporal verifica validade, alterações e contradições; Verifier verifica cobertura. Nenhum desses papéis pode confirmar memória pessoal, autorizar a si próprio ou acionar notificações. Contratos e gatilhos em [time.md](time.md). Total alvo: 20 competências nomeadas, não 20 processos ou LLMs. Clock, revisões locais de evento e consulta de diário têm protótipos determinísticos; as quatro competências não executam como agentes, e ContextPreparer permanece pendente.

## Contrato de trabalho

`job_id`, `task_id`, `role`, `owner`, `purpose`, `scope`, `policy_version`, `inputs[]` por referência e versão, `allowed_operations`, `deadline`, `budget`, `output_schema`, `idempotency_key`, `dependencies`, `status`. Saída: `result_refs`, evidências, lacunas, contadores de custo, erro tipado e status. Nenhum especialista altera seu próprio orçamento ou permissões. Envelopes são validados no gateway; chaves de serviço não aparecem no Brain.

Os adaptadores de provedor v0.4 foram arquivados em `experiments/baselines/v04/brain/models.py`. `BrainModelAdapter` continua recebendo transporte injetado e só aceita `PreparedTurn` do seu gate. E29 é um runner de laboratório específico para NVIDIA, não seleção de provedor ou integração de produção. Essa barreira não certifica custo nem semântica de saída.

`braincore/policy.py` contém um controlador simbólico experimental, mas não está ligado ao `BrainGate` nem ao `BrainTeam` no fluxo atual. Não é um agente LLM nem treino de modelo. O caminho E29 é sequencial e sob demanda; não há escalonamento distribuído, filas duráveis ou diálogo livre entre agentes.

No E25, dois subagentes Codex reais revisaram escopo e evidência em um turno, e a orquestração foi manual. E29 acrescenta apenas três chamadas sequenciais, síncronas e opt-in para NVIDIA, com contrato fechado; não há filas, escalonamento distribuído ou uso em produção. A política comportamental também é enviada como instrução ao compositor: exceto pelo guard estreito de autoapresentação, não existe verificador semântico que imponha cada regra à saída.

## Coordenação

Uma agenda comum evita diálogos circulares. Resolver dependências antes de escalonar; repetir apenas trabalho idempotente, com backoff e teto. Timeouts resultam em parcial/erro, não sucesso. Colisões de escrita passam por commit com compare-and-swap; um especialista de leitura não escreve fatos. Cancelamento ou revogação invalidam resultados ainda não materializados. Na execução de alto risco, verificação não é autorização de ferramenta.

Métricas por papel: precisão de extração, taxa de relações válidas, recall/precisão de recuperação, cobertura das lacunas, custo incremental, latência, duplicação e falhas. Desativar papel que não melhore qualidade/custo. Um único modelo pode exercer vários papéis, mas a separação de estado e contratos continua.
