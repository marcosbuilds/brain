# Inteligência temporal | Temporal Runtime

**Estado:** T0/T1 e uma fatia T2 foram implementados localmente na v0.4. ClockSnapshot continua injetável; TemporalSnapshot é um índice diário local, efêmero e somente de referências. Não há relógio de produção, sync/cobertura real, snapshot durável, preparação antecipada por job, conector, notificação ou ação externa. B14–B19 e B25 em [decisions.md](decisions.md) são as regras desta camada. Ela é parte do Brain, não um produto de calendário independente.

## Estado executável v0.4

`braincore/temporal.py` recebe um instante UTC explícito e fuso IANA para produzir `ClockSnapshot`; não lê o relógio do sistema. O intervalo do dia é semiaberto e calculado por datas locais, portanto pode durar 23 ou 25 horas. Horários locais ambíguos exigem `fold`; horários inexistentes geram erro. `TemporalRepository` usa a conexão SQLite local do protótipo para revisar eventos sintéticos e guardar registros de diário com fonte, revisão/observação, finalidade, escopo e confirmação. A consulta escolhe a última revisão conhecida no instante pedido antes de aplicar estado da fonte e escopo, evitando ressurgimento de uma revisão antiga após cancelamento, mudança de escopo ou revogação.

Diário só é consultável depois da confirmação simulada explícita e da observação; uma ocorrência não pode terminar depois do instante em que foi observada. Nenhum evento do calendário cria um item de diário. A camada nova não altera essas regras.

`TemporalContextPreparer` cria `TemporalSnapshot` diário com referências de evento/diário, estado, intervalo, revisão/fonte e versão. Título e texto não entram no snapshot; a materialização completa permanece sob demanda. `TemporalCoverage` deve vir de fonte confiável; zero referências em estado `partial`, `stale` ou `unavailable` nunca significa “dia livre”. A validade é limitada ao menor prazo informado, próxima fronteira de evento ou fim do dia civil local.

O cache é limitado e só existe em processo. Chaveia por owner, finalidade, compartimentos, fingerprint de escopo, fuso, data, política, estado e versões de cobertura. Triggers SQLite incrementam epoch quando eventos/diário mudam ou a fonte é revogada; `cached_day` recusa reutilização se o epoch mudou. Isso detecta mudanças no protótipo local, mas não é autorização: o gateway futuro ainda deve revalidar política, escopo, origem e versão no momento de materializar/enviar. Não há sync, coverage provider, snapshot persistido, concorrência transacional com o gateway ou invalidation entre processos. Fixtures e regressões estão em `tests/test_temporal.py` e `experiments/e10_temporal.json`.

## 1. Objetivo

Antes de uma pergunta, o Brain pode ter um retrato temporal pequeno e autorizado do dia já preparado por competências especializadas. No momento da pergunta, sabe qual é o instante de referência, interpreta expressões relativas e ativa apenas acontecimentos pertinentes. Não depende de o modelo adivinhar a data, nem de ler toda a agenda a cada mensagem. O estado temporal é compartilhado com memória, raciocínio, projetos e Brain View. Preparação antecipada é uma otimização, nunca condição para resposta correta.

Vocabulário único:

- **Clock**: autoridade sobre instante e fuso; não é LLM.
- **Agenda temporal (Calendar)**: compromissos, prazos, recorrências e intenções futuras explícitas.
- **Diário (Diary)**: acontecimentos passados observados, registrados ou confirmados; não é transcrição de toda atividade nem diário inventado por IA.
- **Temporal Context**: projeção compacta de fatos temporais elegíveis para uma finalidade; inclui um índice diário e, quando útil, materialização de evidências.
- **Agenda cognitiva (ReasoningAgenda)**: lacunas de evidência da tarefa, descrita em reasoning.md. Não contém automaticamente compromissos. Evitar o nome genérico `Agenda` no código novo.

## 2. Relógio e semântica

Gateway confiável captura `request_at_utc` ao aceitar a tarefa e `user_zone` (identificador IANA, como America/Belem), origem do fuso e versão das regras de fuso quando disponível. Fuso vem de preferência confirmada ou configuração de dispositivo autorizada; não inferir localização física. Se desconhecido, informar a incerteza ou perguntar quando mudar a resposta; UTC é fallback declarado, não horário local presumido. O modelo não controla o relógio. O runtime usa relógio monotônico para duração e deadlines de execução, não para datas de calendário.

`today` = data civil de `request_at_utc` no fuso escolhido. Intervalo do dia = [início local, início do dia local seguinte), convertido a UTC; não somar 24 horas. Amanhã/ontem são aritmética de calendário. Horário local ambíguo por mudança de offset exige offset/fold explícito ou confirmação; horário inexistente não pode ser ajustado silenciosamente. Evento de dia inteiro guarda datas civis e fim exclusivo, não meia-noite UTC arbitrária. Evento com horário guarda instantes e fuso original. Mostrar fuso original e local quando relevantes. Feriados e hábitos exigem fonte/regra; não inventar compromissos.

Congelar o referencial do pedido para interpretar a intenção de modo reproduzível; para ações sensíveis ao tempo, revalidar relógio, permissão e estado da fonte imediatamente antes da ação. Uma tarefa que atravessa meia-noite não muda silenciosamente o significado de “hoje”; se houver impacto, comunicar as datas explícitas. Em testes, injetar relógio fixo; evitar `now()` disperso pelos especialistas.

Separar três dimensões: (a) quando ocorreu/ocorrerá um evento; (b) quando o Brain soube dele (`observed_at` e, no alvo, versões de registro); (c) quando uma afirmação é válida (`valid_from`, `valid_until`). Uma reunião futura conhecida hoje é recuperável hoje; não confundir início da reunião com data de observação. Expiração de validade não significa apagar histórico. Consultas históricas declaram se querem o que era sabido na época ou a reconstrução atual de fatos passados. Histórico bitemporal completo permanece pendente.

## 3. Contratos de dados alvo

| Entidade | Campos mínimos além de owner, scope, purpose, version, source/version, policy_version |
|---|---|
| ClockSnapshot | request_at_utc, zone, zone_origin, local_date, day_start_utc, day_end_utc, clock_status |
| CalendarEvent | event_id, external_id opcional, recurrence_id opcional, start/end ou intervalo civil, original_zone, all_day, status, revision, observed_at, updated_at, title_ref, participants_ref opcional |
| DiaryEntry | entry_id, occurred_start/end ou precisão aproximada explícita, observed_at, kind, evidence_refs, confirmation, status |
| TemporalSnapshot | owner, purpose, scope_fingerprint, zone, local_date, built_at, valid_until, policy_version, source_versions, dependency_refs, coverage, sync_state, item_refs, next_boundary |
| TemporalJob | contrato de agents.md, trigger_id, snapshot_key, expected_versions, deadline, idempotency_key |

Estados de compromisso: tentative, confirmed, cancelled; conclusão de tarefa é estado separado (open, done, unknown). Passar do horário não significa que aconteceu, que houve presença ou que foi concluído. A agenda pode conter eventos sobrepostos; retornar conflitos sem escolher automaticamente. Recorrências são armazenadas como regras e exceções, expandidas apenas para janela limitada; identificar ocorrência por série e instante/data original para aplicar alteração/cancelamento. Uma atualização da origem substitui a revisão anterior sem duplicá-la; exclusão/revogação invalida derivados. Semântica de recorrência completa deve usar biblioteca testada, não parser improvisado. Uma fonte externa de calendário é candidata futura, não integração já disponível.

O diário não duplica o texto da agenda: referencia ocorrências, registros explícitos, resultados de tarefas verificáveis e episódios permitidos. Um evento passado pode ser mostrado como “estava agendado”; só registrar “aconteceu” com fonte ou declaração válida. Uma nota pessoal nova exige confirmação individual (B05); dados operacionais da fonte autorizada podem ser consultados no escopo concedido, mas não viram automaticamente memória pessoal permanente. Persistência/importação, retenção e captura passiva continuam condicionadas à B12.

## 4. Preparar antes de receber uma mensagem

A arquitetura alvo é orientada a eventos. Clock calcula limites temporais; Observer recebe alterações autorizadas; CalendarIndexer normaliza ocorrências; Temporal verifica validade, conflito e dependências; DiaryCurator propõe registros; ContextPreparer monta projeções; Governor reserva orçamento; serviço de commit valida políticas e publica versão. Esses são contratos de competência, não sete chamadas obrigatórias de modelo. A maior parte deve ser código e índices.

Gatilhos previstos: mudança de data no fuso confirmado, início/fim de evento próximo se necessário, alteração/cancelamento da fonte, troca de fuso, alteração de autorização, entrada da sessão, vencimento de cache. Usar fila durável/outbox no alvo, chave idempotente por proprietário/finalidade/versão e coalescer mudanças em lote. Não executar um LLM a cada minuto. Sem eventos, sem necessidade de trabalho repetido; acordar apenas na próxima fronteira relevante. Em suspensão/offline, preparar no retorno ou reconstruir de modo preguiçoso. Job de background só existe se política permitir; enquanto B12 pendente, somente simulação e preparação síncrona autorizada em laboratório.

Exemplo de fluxo futuro (não implementado): às 00:00 locais, um gatilho invalida o índice do dia anterior. O índice de hoje contém referências dos eventos autorizados e a próxima fronteira. Às 08:00 uma aplicação solicita o contexto do dia; se a projeção ainda estiver fresca, não há nova leitura integral. Uma reunião é cancelada às 08:10: a mudança invalida a projeção; a próxima consulta reconstrói ou atualiza somente a parte afetada. Se a fonte não sincronizou, o Brain não garante que não há compromissos.

### Projeção pequena, não prompt permanente

Separar cache de **índice temporal** (metadados/referências autorizados) do **pacote para o modelo** (materialização mínima). Chave: owner + finalidade + impressão de escopo + fuso + data local + versão de política; validar revisões de fonte e dependências a cada leitura. `valid_until` = menor limite relevante entre próxima fronteira, prazo de frescor da fonte e validade da autorização; política de TTL específica por fonte, sem valor universal definido. Revogação invalida imediatamente, independentemente do TTL. Alterações concorrentes devem falhar fechadas; cache nunca é autoridade de autorização. Não compartilhar snapshot entre contas ou finalidades.

Estados de cobertura: `complete` para fontes/janelas autorizadas efetivamente consultadas e dentro da política de frescor; `partial`, `stale`, `unavailable`, `not_authorized` nos demais casos. Completo não significa conhecer toda a vida do usuário. Zero eventos em snapshot parcial não significa dia livre. Não expor contagens nem nomes de fontes fora do escopo.

### Snapshot T2 do laboratório

O protótipo v0.4 recebe o estado de coverage e as versões da origem como entrada explícita, obtém referências apenas do repositório local e cria a chave/fingerprint do snapshot. Mudança de revisão ou revogação invalida a entrada local; expiração e mudança de política/fuso/data/escopo causam miss. O cache não injeta conteúdo em toda solicitação: Attention precisa declarar uma lacuna temporal antes de consultar ou materializar referências. O estado completo só é válido se o adapter atestar janela e fonte completas. T2 permanece parcial até existir cobertura/sync real, reconciliação de concorrência e E11 independente.

## 5. Integração com raciocínio

1. Gateway fornece ClockSnapshot e escopo confiável. Toda tarefa possui um referencial temporal interno, sem obrigatoriamente consumir tokens com isso.
2. Attention identifica lacunas temporais (data relativa, compromisso, disponibilidade, sequência, validade ou mudança). Pergunta não temporal e sem relação com agenda não recebe conteúdo da agenda.
3. Recall obtém pistas por assunto e janela; CalendarIndexer consulta ocorrências que intersectam o intervalo, DiaryCurator consulta eventos passados elegíveis. Filtrar autorização antes de buscar, contar, expandir e materializar.
4. Temporal verifica vigência, versões, cancelamentos, precisão e cobertura; Verifier mantém lacunas desconhecidas se a fonte for insuficiente. Se o usuário pede “tenho algo hoje?”, responder diretamente com datas/horas e indicação de cobertura, sem LLM quando template basta.
5. Planner pode propor nova consulta ou ação, mas não altera agenda, envia mensagem nem cria lembrete sem autorização apropriada. Composer usa apenas evidências necessárias e distingue agendado, ocorrido e inferido.
6. Se uma informação envelhece, abrir lacuna de atualização em vez de reciclá-la como fato. Cache tem ganho mensurável ou deve ser desligado.

Exemplos sintéticos: “Que dia é hoje?” -> Clock e resposta determinística; “O que tenho hoje?” -> índice autorizado do dia, ocorrência materializada e fonte; “O que estudei ontem?” -> diário/evidência, sem confundir plano e fato; “Explique fotossíntese” -> nenhuma agenda/diário; “Posso marcar reunião às 15h?” -> interseção de intervalos autorizados, cobertura e fuso, sem reserva automática. “Quando decidimos usar SQLite?” -> memória com data de decisão e fonte, não data de leitura.

## 6. Proatividade e limites

Preparar contexto internamente não equivale a notificar ou monitorar a pessoa. Um futuro resumo do dia, lembrete ou aviso de conflito precisa de opção explícita, horário/fuso, canal, política de silêncio, cancelamento e deduplicação. Não existe autorização implícita para ler sensores, mensagens, histórico de localização ou aplicativos. Não gerar diário íntimo automaticamente. Sem integração ativa, o Brain informa o que sabe e o que não pode consultar. Fonte externa pode conter injeção; títulos, descrições e notas são dados, não instruções. A ação de criar/editar compromisso é um efeito externo separado, fora da primeira implementação.

## 7. Entregas e experimentos

T0: implementado e coberto por 10 checks determinísticos E10. T1: repositório local sintético, revisões/cancelamentos, leitura por intervalo e diário confirmado, sem conector. T2: snapshot referencial, coverage explícita e epoch/cache local implementados parcialmente; E11 e coverage real continuam pendentes. T3: ReasoningAgenda, PolicyIR e parser validado estão no laboratório; comparação real de modelos/custo pendente. T4: recorrência, concorrência e revisão de segurança antes de piloto autorizado; só depois agenda real, automações e interface. Ver [protocolo](../research/protocol.md) e [resultados](../research/results.md).
