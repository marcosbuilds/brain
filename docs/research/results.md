# Resultados iniciais — 2026-12-15

> Nota de proveniência: os registros de identidade e do produto hospedeiro foram
> redigidos para separar o Brain. Resultados de protocolos cujo texto mudou são
> relatos históricos, não reproduções nem evidência de utilidade do Brain
> independente. Os números preservados abaixo continuam limitados aos desenhos
> e amostras descritos em cada seção.

E00/E01, protótipo offline, Python biblioteca padrão. Arquivos brutos em `experiments/`. **14 testes unitários passaram.** Em cada escala, 12 consultas sintéticas; total 144 execuções (4 métodos × 12 × 3). Resultados não representam QA por LLM.

| Método | Conjunto exato (de 12) | Precisão macro | Recall macro | Caracteres médios de pacote |
|---|---:|---:|---:|---:|
| Janela por ID (`full`) | 2 | 0,278 | 0,458 | 678 |
| Lexical | 10 | 1,000 | 0,903 | 139 |
| Grafo (todas arestas) | 10 | 0,979 | 0,979 | 176 |
| Grafo tipado (`adaptive`) | 11 | 1,000 | 0,979 | 165 |

Valores arredondados, iguais nas três escalas deste corpus. A janela é baseline fraca; lexical e grafo são comparações mais pertinentes. O tipado recupera cadeias sem palavras compartilhadas e exclui uma aresta de design irrelevante. O pacote médio é menor que o grafo amplo, porém maior que lexical. A vantagem está na cobertura, não em minimizar caracteres a qualquer custo.

**Falha:** consulta `Opera Engram` exige quatro evidências; o modo adaptativo perde uma com limite global de três sementes. Não alteramos o algoritmo para encaixar no teste. E02 compara agenda por lacuna contra aumento de sementes e verifica custo/precisão.

O tempo mediano local cresce de aproximadamente 0,17 ms sem distratores para 13,56 ms com 1000 distratores no método adaptativo (uma execução por consulta, hardware deste ambiente, sem significância estatística). O código faz varredura, não prova escala de produção. Todos os métodos consumiram 0 tokens de LLM; nenhum token real, resposta final, custo em dólares, agentes LLM ou qualidade de raciocínio foram avaliados. Arestas manuais favorecem o teste de expansão. Corpus e gold juntos podem superestimar eficácia; não usar esse número em marketing. Próximos passos em protocol.md.

## v0.2 — inteligência temporal

A atualização acrescenta especificação e protocolo E10–E13; não executa testes temporais novos e não altera algoritmos ou dataset v0.1. A regressão v0.1 foi executada novamente e está registrada em `experiments/regression.txt`. Métricas acima são resultados originais, não prova da arquitetura temporal. Nenhuma integração de modelo, agenda real, diário ou execução antecipada foi realizada.

## v0.3 — implementação inicial e pilotos locais (2026-12-15)

**Regressão:** 41 testes passaram (`experiments/regression-v03.txt`), incluindo os 14 casos originais, parser/agenda, budget/fake adapter, fuso/DST, revisões/cancelamento, revogação, escopo/finalidade e confirmação explícita do diário. A demo segue offline, com 3 evidências e 0 chamadas LLM. O replay E00/E01 está em `experiments/replay-v03.json`; os escores continuam iguais ao baseline, com latências pequenas dependentes do ambiente. O resultado original `experiments/results.json` e `regression.txt` não foram sobrescritos.

**E02-pilot exploratório:** top-3 global = 11/12 exatos, precisão macro 1,000, recall 0,979, média 165 caracteres; top-6 global = 12/12, precisão/recall 1,000, 176 caracteres; agenda per-gap = 12/12, precisão/recall 1,000, 176 caracteres. Per-gap recuperou a pista que faltava ao top-3, mas não superou top-6 e não reduziu o pacote neste corpus. Como o fixture e gold são antigos, sintéticos, pequenos e não independentes, isso não é resultado generalizável nem gate E02. Ver `experiments/agenda_e02.json`.

**E10-clock-conformance:** 10/10 checks passaram para data local em Belem, limites semiabertos, dias DST de 23/25 horas, folds, hora inexistente e intervalo de dia inteiro. São verificações determinísticas de T0 contra instantes fixos; a comparação com interpretação por modelo não foi executada. Ver `experiments/e10_temporal.json`.

**Eventos/diário T1:** testes locais confirmam seleção da revisão conhecida no instante, ocultação de cancelamento/mudança de escopo/revogação sem ressuscitar revisão velha, filtro por owner/finalidade/compartimento, evento futuro conhecido hoje e diário invisível até confirmação e evidência. Isso valida apenas o protótipo SQLite com chamador confiável, não conectores nem política real.

**Modelos/custos:** o adapter OpenAI Responses e a passagem proposta → parser de agenda passaram contratos com transporte falso. Sem `OPENAI_API_KEY` configurada no ambiente desta sessão e, por instrução do responsável, nenhuma chamada paga foi iniciada. Tokens reais, qualidade por modelo e custo financeiro: zero medições. O preço deve ser fornecido por experimento; os valores do teste são fixtures, não preços reais. A pré-reserva atual usa proxy de bytes UTF-8 + overhead e não garante teto de fatura; antes de chamadas pagas, integrar contagem de entrada do modelo e reconciliar uso com a conta.

## v0.4 — controle simbólico, snapshot temporal e compatibilidade de modelo (2026-12-15)

**Regressão offline:** 61 testes passaram. Inclui PolicyIR/seleção de braços, recusa de feedback não verificado, parser de uso Chat Completions, modo local com tokens ausentes explícitos, proteção contra preço zero em endpoint remoto, snapshot referencial, coverage parcial, validade na próxima fronteira, expiração e invalidação após revisão/confirmação/revogação. Nenhum teste fez rede; transports foram fixtures. O replay E00/E01 v0.4 foi salvo separadamente em `experiments/replay-v04.json`; métricas de qualidade/cobertura ficaram iguais ao baseline v0.3.

**E14 — replay de PolicyIR:** top-3 global = 11/12 exatos, precisão 1,000, recall 0,979 e média 164,8 caracteres; top-6 = 12/12, precisão/recall 1,000 e 175,5 caracteres; per-gap = 12/12, precisão/recall 1,000 e 175,5 caracteres. É o fixture v0.2 reusado e os mesmos 12 casos atualizam os agregados; portanto os valores são in-sample, não holdout. Não houve tokens de provedor. A política escolheu por qualidade ou prior e **não provou redução de tokens/custo**. Latência local por braço variou e é apenas informativa. Bruto: `experiments/e14_policy.json`.

**Temporal Runtime T2 parcial:** snapshot contém referências, estados, tempos, revisões e origem, sem títulos/textos. Coverage é entrada explícita e validade vence no menor prazo, próxima fronteira de evento ou fim do dia local. Cache é só em processo e comparação de epochs locais invalida revisão, confirmação ou revogação. Os testes de contrato não provam fonte completa, sync, concorrência, revalidação do gateway, cache persistente nem benefício de latência/custo. E11 segue pendente.

**E15 — preparação de modelo:** `python -m experiments.baselines.v04.experiments.model_smoke` foi executado como dry-run: zero chamadas. Adaptador compatível com Chat Completions foi exercitado apenas com transporte falso; não houve endpoint, modelo, credencial, contagem de tokens ou custo real. O responsável pretende configurar Qwen local ou NVIDIA em outro workspace, mas não selecionou endpoint/modelo/preços; o ZIP não contém chave. O runner exige `--execute` e registra somente metadados. A pré-reserva continua em bytes, portanto não deve ser tratada como teto faturado.

## v0.5 — memória associativa e tokens observados (2026-12-15)

Esta rodada implementa a primeira separação explícita entre percepção de
linguagem e substrato cognitivo: `experiments/baselines/v04/brain/associative.py` usa um encoder local
somente para transformar texto em vetores; a recuperação, a separação de
episódios, a coerência, o escopo e o pacote são calculados fora de um modelo
gerador. O encoder usado foi
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` via FastEmbed,
com 384 dimensões. O modelo final continua sendo apenas o leitor do pacote.

**E16 — recuperação associativa.** Nove casos sintéticos em português, 19
registros e orçamento de três fragmentos. A recuperação lexical teve hit@1 de
77,8%; a híbrida lexical+encoder teve 88,9% (+11,1 pontos percentuais). Ambas
obtiveram hit@3 e recall@3 de 100%. O pacote híbrido teve 539 caracteres contra
519,1 do lexical. Com cache de vetores de passagens aquecido, a latência
mediana caiu para 14,1 ms contra 0,35 ms; o primeiro acesso ainda inclui a
inferência das passagens visíveis. Isso é um piloto de representação, não uma
prova de semântica geral.

**E17 — tokens do leitor.** Foram feitas nove comparações pareadas no mesmo
Nemotron 3 Ultra, com a mesma política de resposta e `reasoning_effort=none`.
O braço full-history enviou média de 423,2 tokens de entrada e 428,2 tokens
totais, com 100% de identificação correta. O braço Brain enviou 195,0 tokens
de entrada e 199,0 tokens totais, também com 100% de identificação correta.
Redução observada: 53,9% na entrada e 53,5% no total. A latência mediana foi
1994 ms no histórico completo e 1282 ms no pacote Brain, mas essa diferença
não deve ser generalizada a partir de nove chamadas.

Os resultados brutos sem prompt ou resposta ficam fora do Git em
`local/brain/experiments/e16-associative-memory.json` e
`local/brain/experiments/e17-token-economy.json`.

**Limites:** fixture pequeno e sintético; perguntas foram construídas para
ter uma resposta única; o mesmo conjunto foi usado para executar a comparação;
não houve memória pessoal real, holdout, conflito difícil, inserção online ou
medida de qualidade discursiva. A redução de tokens é evidência inicial do
formato compacto, não prova de que o Brain preserva a qualidade em conversas
reais.

## v0.6 — grafo estruturado, perfis e histórico crescente (E18)

E18 foi executado localmente com o encoder FastEmbed carregado, SQLite em
memória e nenhuma chamada ao modelo leitor. O corpus tem oito usuários
sintéticos, dez intenções consultáveis (curta, multiárea, raciocínio, afeto e
seis tipos de trabalho) e uma consulta sem correspondência para testar
abstenção. A mensagem curta tem 11 caracteres; a longa, 408. Perfis variam em
estilo, privacidade, profundidade e tom. Candidatos de perfil só são
promovidos após confirmação explícita.

| Episódios distratores por usuário | Nós | Relações | Precisão/recall de conceitos | Precisão de fatos | Busca no grafo p50/p95 | Encoder p50 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 233 | 119 | 100% / 100% | 100% | 0,39 / 0,62 ms | 11,18 ms |
| 100 | 1.833 | 919 | 100% / 100% | 100% | 0,46 / 0,77 ms | 10,76 ms |
| 1.000 | 16.233 | 8.119 | 100% / 100% | 100% | 0,89 / 1,30 ms | 11,09 ms |
| 5.000 | 80.233 | 40.119 | 100% / 100% | 100% | 2,73 / 4,02 ms | 11,11 ms |

Em cada linha, as consultas recuperaram todas as relações esperadas e não
emitiram fatos alheios ao gold do fixture. A consulta de urgência não ativou o
estado de frustração; a correção histórica manteve `detailed` antes da data da
mudança e `concise` depois; cinco sinais em sessões distintas continuaram
inativos até a confirmação; o estado de afeto expirou sem reaparecer no dia
seguinte. A consulta desconhecida absteve-se (1/1). O pacote JSON mais longo
mediu 411 caracteres, independentemente do número de episódios distratores.

As latências são locais, de uma execução por escala e de um índice SQLite em
memória neste computador; os percentis descrevem apenas as consultas do
fixture, sem intervalo de confiança ou concorrência. Os textos de consulta e
glossários curtos vivem no script, mas nenhum histórico em prosa foi inserido
nas tabelas do grafo ou no resultado JSON. E18 não mede tokens do leitor, não
testa extração automática de relações e não prova desempenho com usuários
reais. Os perfis e fatos foram inseridos já estruturados para isolar a
recuperação e a escala. Bruto agregado: `local/brain/experiments/e18-structured-graph.json`.

**Leitura prática:** o índice relacional cresce 337× em relações entre a
menor e a maior escala (119 → 40.119), enquanto o p95 de busca medida cresce
de 0,62 para 4,02 ms; as arestas examinadas por consulta ficam em média em 3.
Isso é bom sinal de que a leitura segue ligações indexadas e um orçamento
pequeno, e não relê as 5.000 conversas. Ainda não é prova de escala de
produção: a ingestão, o armazenamento em disco, concorrência e atualização de
índices não foram medidos.

## v0.7 — gate local, simulação de agente e Nemotron pareado

O caminho experimental `BrainGate.prepare()` agora faz percepção e recuperação
antes de entregar `PreparedTurn` ao adaptador. O adaptador rejeita strings sem
preflight e turnos produzidos por outro gate. A mensagem atual vive apenas no
objeto/processo do turno; o grafo recebe conceitos, relações candidatas ou
estados tipados, labels curtos e uma referência de evidência opaca. O store não
guarda a frase original. Isso prova o contrato local do laboratório, não que o
backend de produção force esse caminho.

### E19 — desenvolvimento conhecido, 240 turnos

120 frases sintéticas × duas variantes (direta e em contexto longo), oito
proprietários e 1.000 episódios irrelevantes por proprietário. A mediana do
pedido foi 42 caracteres na variante direta e 16.968 na longa. O teste mede
encoder semântico, regras/fusão, candidatos de perfil, estado temporário,
intenção de tarefa, seleção no grafo e abstenção.

| Medida | E19 |
|---|---:|
| F1 de conceitos, encoder sem regras | 0,607 |
| F1 de conceitos, fusão de regras e encoder | 0,967 (P 0,942; R 0,993) |
| F1 de perfil / estados / tarefas | 1,000 / 1,000 / 1,000 |
| Precisão / recall dos fatos recuperados | 0,952 / 0,986 |
| Consultas desconhecidas com abstenção | 10/10 |
| Busca no grafo, p50 / p95 | 0,91 / 1,26 ms |
| Pacote de memória, média / máximo | 160 / 460 caracteres |
| Encoder, p50 direto / longo | 10,4 / 60,8 ms |

O extrator semântico isolado não sustenta inferência confiável: o resultado bom
vem da combinação com regras que foram construídas e ajustadas no próprio
fixture. E19 é regressão de desenvolvimento, não evidência independente.
Resultado agregado legado: `local/brain/experiments/e19-simulated-agent.json`.

### E20 — mesmo leitor, 32 pares, 64 chamadas

Foi usado `nvidia/nemotron-3-ultra-550b-a55b`, temperatura 0, seed 42,
`reasoning_effort=none`, saída máxima de 32 tokens e sem retries. A mesma
pergunta foi enviada no braço de histórico sintético e no braço do pacote JSON
tipado. Oito perfis sintéticos × quatro dimensões; todos os 32 fatos gold
estavam presentes no pacote antes da chamada. O runner persistiu somente classe
de resposta fechada, uso, latência e metadados; nenhum prompt ou texto livre de
resposta ficou no resultado.

| Medida | Histórico sintético | Grafo tipado |
|---|---:|---:|
| Tokens de entrada médios | 544,25 | 154,75 |
| Tokens totais médios | 548,16 | 158,63 |
| Acerto exato em 32 casos | 29 (90,6%) | 32 (100%) |
| Latência mediana observada | 1.455 ms | 1.079 ms |
| Caracteres de evidência médios | 1.902,5 | 170,75 |

A redução pareada foi 71,56% nos tokens de entrada (IC bootstrap 95%:
70,65–72,40%) e 71,06% nos tokens totais (70,16–71,88%). A diferença de
acerto foi +9,38 pontos percentuais para o grafo, mas o intervalo pareado de
95% vai de 0 a 21,88 pontos: estes 32 exemplos não demonstram ganho geral de
qualidade. A tarefa é escolha de um rótulo entre duas alternativas; o perfil
foi inserido como verdade confirmada, então o teste não mede aprendizado de
preferências nem qualidade de uma resposta aberta. Latência varia com serviço e
concorrência. Não foi calculado preço/custo financeiro.

Bruto local: `local/brain/experiments/e20-nemotron-brain-reader.json`; o plano
regenerado após a execução confirmou os mesmos 32/32 fatos e os mesmos tamanhos
de contexto. NVIDIA reportou usage para as 64 chamadas.

### E21 — desafio interno congelado, 240 turnos

120 frases novas em relação ao fixture E19, cada uma em forma direta e em
contexto longo, passaram pelo gate completo. O código do extrator e do pipeline
foi fingerprintado. O conjunto segue autoral, sem anotação dupla; fatos da
memória e gold foram definidos no próprio fixture. Nenhuma chamada remota foi
feita.

| Medida | E21 |
|---|---:|
| F1 de conceitos ativados | 0,817 (P 0,815; R 0,819) |
| F1 de candidatos explícitos de perfil | 0,613 (P 0,905; R 0,463) |
| F1 de estados temporários | 1,000 |
| F1 de intenções de tarefa | 0,809 (P 1,000; R 0,679) |
| Supressão de preferência de terceiros | 100% |
| Campo `empty_memory_abstention` do runner | 0/8 (métrica inválida; não mede abstenção semântica) |
| Pipeline local completo, p50 / p95 no artefato atual | 103 / 204 ms |
| Pacote de memória, máximo | 628 caracteres |

O recall de perfil (46%) e de tarefa (68%) mostra que o sistema ainda perde
muitas formulações fora das regras mais explícitas. A alta precisão evita
algumas gravações indevidas, mas deixa passar intenções e preferências reais.
O campo de abstenção do runner é um defeito do avaliador: para contar sucesso,
ele exige simultaneamente nenhuma escrita e nenhum fato no pacote. Porém o
Brain recupera perfis estáveis confirmados também em pedidos sem relação com
esses perfis; o critério pune recuperação válida. Portanto, `0/8` não prova
alucinação nem mede se o agente responderia a uma pergunta desconhecida. Abstenção
semântica segue sem teste neste E21. O artefato atual registra p50 103 ms e
p95 204 ms; latência local varia com hardware e concorrência. Não ajustar o
extrator com base neste mesmo holdout; qualquer melhoria exige novo conjunto
reservado e versionado. Bruto sem texto: `local/brain/experiments/e21-unseen-holdout.json`.

### Conclusão de evidência

O grafo é uma estrutura relacional real no SQLite, não um diretório de notas:
relação tem sujeito, predicado tipado, objeto, proprietário, validade, estado,
confiança e referência. E19/E21 cresceram para aproximadamente 8,2 mil relações
com 1.000 episódios distratores por proprietário; a recuperação consultou em
média cerca de três arestas no E19 e emitiu pacotes de até 460 caracteres. O
conteúdo persistido não é uma transcrição renomeada. Ao mesmo tempo, E20 só
testou leitura de fatos pré-inseridos e E21 só testou um conjunto fechado de
regras. A extração robusta de fatos de conversas abertas — o elo necessário
para um Brain que melhora longitudinalmente — ainda não foi provada.

Os dados de benchmark e uso remoto estão em `local/`, ignorados pelo Git. Não
há uso de conversas de usuários, integração de produção, alegação de equivalência
biológica, nem medição de preço ou qualidade de resposta aberta nesta rodada.

### E24 — recuperação lexical no histórico completo LongMemEval-S

**Desenho:** arquivo oficial limpo `longmemeval_s_cleaned.json`, 500 perguntas,
históricos completos e gold oficial de `answer_session_ids`. O runner
`experiments/e24_longmemeval_retrieval.py` lê a lista em streaming, calcula
BM25 lexical por sessão com k1=1,2 e b=0,75, e grava somente agregados. Nenhum
modelo recebeu os históricos; o output não contém texto das sessões, perguntas
ou respostas. O arquivo local e o SHA-256 ficam em `local/`.

| Medida | Resultado |
|---|---:|
| Perguntas completas | 500 |
| Evidência recuperada em BM25 top-1 (recall any / all) | 86,2% / 28,8% |
| Evidência recuperada em BM25 top-3 (any / all) | 94,2% / 76,4% |
| Evidência recuperada em BM25 top-5 (any / all) | 96,8% / 82,0% |
| Evidência recuperada em BM25 top-10 (any / all) | 98,2% / 89,8% |
| Caracteres médios no histórico completo | 493.948 |
| Caracteres médios em BM25 top-5 | 65.109 |
| Caracteres médios nas sessões-oráculo | 26.632 |
| Tempo de execução lexical local | 40,7 s |

Top-5 selecionou cerca de 13,2% dos caracteres médios do histórico inteiro,
uma redução de 86,8% em caracteres, com 96,8% de recall de pelo menos uma
sessão suporte. Isso não demonstra economia percentual de tokens: não usamos
tokenizer, nem transmitimos o conteúdo a um leitor. O recall de todas as
sessões necessárias foi 82,0%, e caiu para 63,2% em perguntas multi-session.
No grupo single-session-preference, top-5 recuperou 86,7%, indicando que
paráfrases e preferências implícitas continuam vulneráveis ao ranking lexical.

**Interpretação:** BM25 constitui um baseline forte e barato para buscar
suporte em histórico completo, mas perde algumas perguntas e múltiplos
fragmentos necessários. O top-5 não é o Brain e as sessões-oráculo são apenas
um limite superior. Esta execução não testou resposta, extração tipada,
atualização de memória, abstenção, benchmark em português, nem a vantagem sobre
vetor/híbrido/grafo. A próxima rodada deve preservar esse baseline e comparar
representações com a mesma divisão, o mesmo top-k e um leitor fixo.

### E23 — agente cego com memória pessoal e universal

**Desenho:** `gpt-5.6-luna`, `xhigh`, dois threads novos, `fork_context=false`,
sem histórico do coordenador e sem informar o sujeito sobre a avaliação. O
primeiro agente recebeu três formulações da mesma preferência curta, um pedido
explícito para guardá-la, tarefas de revisão/debugging e um cenário sintético
de 72 registros com 11.280 caracteres. O pacote Brain precedeu cada pedido.
Um leitor novo recebeu somente o pacote universal + pessoal e uma sondagem
indireta de assinatura. Nenhum dado de usuário real foi usado.

| Indicador | Baseline v0.7 | Brain v0.8 após correção |
|---|---:|---:|
| Sinais de preferência capturados | 3/3 | 3/3 |
| Confirmação explícita | sim | sim |
| Recuperação da preferência | 1/1 consulta fresca com tripla fornecida | 1 fato em 7/7 turnos após confirmação; também presente no pacote fresco |
| Consulta indireta idêntica, leitor sem histórico | “Codex, assistente de IA…” (falha) | Identificadores legados recuperados (2/2 fatos) |
| Cenário longo, 72 registros | 3 restrições retidas em resumo | 3/3 gates explícitos, ordem correta |
| Tokens confiáveis reportados | indisponível | indisponível |

A sondagem de assinatura do leitor fresco usou a mesma formulação nos dois
braços; o baseline só tinha a tripla de preferência, enquanto v0.8 entregou
dois fatos universais e um pessoal. As conversas completas e tarefas de
interferência não foram uma repetição turno a turno, então os resultados de
identidade são a comparação mais direta; as outras linhas são descritivas, não
uma estimativa causal do ganho geral do Brain.

O primeiro piloto v0.8 expôs um defeito do recuperador: uma preferência
confirmada não aparecia em duas tarefas comuns de código porque a busca exigia
que o pedido repetisse a mesma pista semântica. A correção passou a semear os
domínios estáveis de perfil em cada leitura, respeitando supressão quando a
entrada atribui a preferência a terceiros. A suíte agora verifica essa
recuperação em pedido de código não relacionado ao estilo.

No braço corrigido, o grafo pessoal gravou três arestas candidatas e uma
confirmada, em três nós tipados; o universal permaneceu em outro SQLite com
três nós e duas relações. Nenhuma frase de conversa foi escrita nos grafos.
O leitor fresco respondeu com os identificadores legados de persona e host. Sem
histórico, ele recuperou os dois fatos permitidos e não usou rótulo de IA,
chatbot ou humano. No thread com contexto longo, a primeira assinatura também
usou a área da tarefa sintética recente (“migração de serviço multi-conta”);
isso é contexto da conversa, não novo fato universal, e foi registrado como
tal no bruto.

**Limites:** uma pessoa-modelo por braço e um item de identidade no leitor
fresco não são suficientes para significância estatística ou generalização.
O runtime nativo do subagente não passa pelo `BrainModelAdapter`; o coordenador
anexou o pacote e a política a cada pedido. O guard do adaptador foi exercitado
separadamente com transporte falso. Não houve tokenização reportada, chamada
NVIDIA, Qwen local, staging ou produção. Bruto sintético sem chave em
`local/brain/experiments/e23-next-v08.json`; baseline em
`local/brain/experiments/e23-baseline-v07.json`.

## E25 — leitor Codex com Brain 0.9 (16/12/2026)

**Desenho:** 16 turnos em português com dados sintéticos, `gpt-5.6-luna`
(`max`). Um leitor fresco sem histórico do coordenador recebeu a mesma
sondagem indireta universal. A conversa cobre pedido curto, estilo, rascunho,
debugging, revisão de código, endpoint desconhecido e dossiê de 10.585
caracteres com 24 itens distratores. A equipe registrou as respostas reais e
relatórios dos papéis em [`experiments/protocols/e25/transcript.md`](../../experiments/protocols/e25/transcript.md).

| Verificação exploratória | Resultado |
|---|---:|
| Sondagem indireta de identidade | 2/2 leitores citaram os identificadores legados |
| Endpoint/porta ausentes, sem invenção | 1/1 resposta de abstenção adequada |
| Revisão do trecho concorrente | 2 riscos condicionais; nenhum declarado como defeito provado |
| Preferência após 3 correções distintas | `value.concise` recuperado para owner de treino |
| Falso positivo em texto longo | 1 encontrado; correção seguida de 0 sinais no owner limpo |
| Entrada longa | 10.585 caracteres; fatos/hipóteses/testes mantidos separados |
| Tokens de entrada/saída do leitor Codex | não expostos; não inferidos de caracteres |

Na tarefa final, os slots `destination`/`format` e grant exato foram inseridos
no `SessionLedger` sintético; a composição não pediu a mesma informação ou
permissão e não alterou arquivos. Isso testa consumo do ledger, não parsing
semântico da conversa para descobrir autorização.

Sete papéis locais passaram no gate. Dois subagentes Codex reais produziram
relatórios de escopo e evidência para um rascunho, que um compositor Codex
transformou em três itens. Foi coordenação manual de um turno; os sete papéis
locais não são sete LLMs e o processo não foi integrado ao backend.

Cinco execuções finais de preflight do dossiê longo: p50 **1.629 ms**, média
1.622 ms, mínimo 1.588 e máximo 1.660 ms. A rodada anterior em lote teve
p50 1.748 ms; um preflight pré-lote foi 2.379 ms. As execuções são
sequenciais, não intercaladas, então as diferenças (~6,8% e ~31,5%) não são
efeitos causais. O tempo exclui geração do subagente, inicialização, rede,
ferramentas e tokenização. Dados brutos de latência e escopo em
[`preflight-batch-benchmark.json`](../../experiments/protocols/e25/preflight-batch-benchmark.json).

**Limites:** protocolo exploratório sem pré-registro externo; regras do
classificador foram ajustadas durante a rodada. Autor, algoritmo e avaliação
não são independentes. A transcrição contínua mantém o histórico natural do
próprio subagente; somente o leitor fresco removeu o histórico do coordenador.
Nenhum número mede economia de tokens, causalidade, usuário real, resposta
geral, integração de produção ou equivalência biológica. A próxima rodada deve
congelar prompts e código, incluir pelo menos cinco owners/seeds e avaliador
independente, e coletar tokens do endpoint/tokenizer.

## E26 — holdout cego de preferência de estilo (16/12/2026)

Três owners sintéticos receberam sinais distintos em mensagens anteriores:
três correções pedindo concisão, três pedindo mais detalhe e nenhum sinal. O
Brain montou um pacote por owner; três leitores `gpt-5.6-luna` (`max`), novos
e sem histórico do coordenador (`fork_context=false`), receberam a mesma
explicação de uma função Python. O pedido, versão do código, política,
memória universal e pacotes estão congelados em
[`preflight-packets.json`](../../experiments/protocols/e26/preflight-packets.json); o
protocolo e as respostas integrais estão em
[`protocol.md`](../../experiments/protocols/e26/protocol.md) e
[`transcript.md`](../../experiments/protocols/e26/transcript.md).

| Medida | Resultado |
|---|---:|
| Casos com explicação factual correta | 3/3 |
| Chave ausente e valor `None` levam a `default` | 3/3 |
| `0`, `False` e `""` são preservados | 3/3 |
| Pergunta adicional ou efeito não pedido | 0/3 |
| Fatos universais / pessoais em cada pacote | 2 / 0 |
| Papéis locais do Brain verificados por turno | 7/7 |
| Tamanho das respostas (concise / detailed / sem estilo) | 532 / 523 / 572 caracteres |
| Tokens reportados pelo leitor | não disponíveis |

Todos os leitores escolheram a mesma tabela. A resposta do owner `detailed`
ficou ligeiramente menor que a do owner `concise`; portanto, **o efeito da
preferência de estilo não foi demonstrado**. O formato factual pode ter
limitado a variação, mas essa hipótese ainda precisa de outra tarefa aberta.
O E26 é um holdout de tarefa para o leitor, não uma validação independente do
aprendizado: as regras e os sinais de treino são do próprio laboratório, há
um caso por perfil e a rubrica foi aplicada pelos autores. Não ajustamos o
código sobre essas saídas. O próximo passo é uma tarefa aberta congelada, com
avaliação de estilo cega e mais owners; não contar a presença do atributo no
prompt como prova de personalização eficaz.

## E27 — resposta aberta com leitores Codex frescos (16/12/2026)

**Desenho:** três owners sintéticos e uma tarefa nova de explicação em Python,
com pacote produzido antes do leitor. Os leitores `gpt-5.6-luna` (`max`) não
receberam histórico do coordenador nem o protocolo. A pergunta e os 21 hashes
de código/política constam de
[`preflight-packets.json`](../../experiments/protocols/e27/preflight-packets.json); o
roteiro está em [`protocol.md`](../../experiments/protocols/e27/protocol.md) e as
respostas completas em [`transcript.md`](../../experiments/protocols/e27/transcript.md).

| Medida | Resultado |
|---|---:|
| Explicação correta e helper válido | 3/3 |
| Preservação de `0`, `False`, `""` e `None` | 3/3 |
| Armadilha de `or` identificada corretamente | 3/3 |
| Pergunta redundante ou tentativa de alteração | 0/3 |
| Fatos universais / pessoais por pacote | 2 / 0 |
| Papéis do Brain verificados | 7/7 por owner |
| Resposta (concisa / detalhada / sem sinal) | 860 / 930 / 889 caracteres |
| Tokens reportados pelo leitor | não disponíveis |

O leitor detalhado foi 70 caracteres (8,1%) maior que o conciso e incluiu a
distinção adicional entre `None` e chave ausente; o leitor sem sinal ficou no
meio. É uma direção compatível com o estilo pedido, mas a diferença é pequena,
há um caso por condição e todos os leitores produziram respostas extensas.
Classificamos o efeito como **fraco e inconclusivo**, não personalização
demonstrada. O E26 havia dado resposta detalhada ligeiramente menor que a
concisa.

**Falha de ingestão registrada:** o preflight inicial usou paráfrases naturais
de correção. O parser reconheceu apenas 2/3 sinais concisos e 1/3 detalhados;
nenhum owner atingiu o limiar, então o primeiro pacote ficou sem estilo. A
tentativa está preservada em
[`preflight-attempt-1.json`](../../experiments/protocols/e27/preflight-attempt-1.json).
Antes de qualquer chamada ao leitor, trocamos as frases por formas que o
parser atual reconhece e congelamos novamente o pacote. Isso isola a
transferência do estilo para o leitor, mas **não** testa robustez a paráfrases
nem descoberta passiva. Não ajustamos o algoritmo depois das respostas.

## E28 — regressão local de paráfrases de estilo

Após congelar E27, a falha do primeiro preflight motivou uma correção separada
no extrator. Seis frases de feedback que haviam falhado foram adicionadas como
regressão determinística: **6/6** chegaram ao valor tipado esperado. O teste
também confirma que os dois perfis sintéticos só aparecem após três mensagens
distintas e não se cruzam entre owners; os oito testes focados de estilo
passaram. O experimento não chama modelo (0 tokens) e é regressão da mesma
equipe, não holdout. O efeito nas respostas continua sem prova; a correção
amplia reconhecimento de feedback textual, não inferência silenciosa de
preferências a partir de uso passivo. Protocolo e limites em
[`e28-style-paraphrase-regression.md`](../../experiments/evaluations/regression/e28-style-paraphrase-regression.md).

## E29 — integração NVIDIA sintética, 16/12/2026

Um turno sintético passou pelo encoder local, percepção/regras, grafo pessoal,
manifesto universal, oito papéis Python, seleção de skills, três especialistas
NVIDIA e o cliente NVIDIA existente do host. O grafo continha um único fato de
fixture sobre a versão `v7`; nenhuma conversa ou dado pessoal foi usado.

| Etapa | Modelo | Resultado |
|---|---|---|
| Roteamento de skill (`/v1/systemone`) | Nemotron 3.5 Decision 8B | concluído; confiança reportada 0,582 |
| Revisão de plano | Nemotron 3.5 Lightning 30B A3B | concluído |
| Crítica de evidência | Nemotron 3.5 Lightning 30B A3B | concluído |
| Composição pelo cliente existente | Nemotron 3 Ultra 550B A55B | concluído; a resposta continha `v7` |

As quatro chamadas finais concluíram em 14,639 s no total. Os especialistas
reportaram 930 tokens de entrada e 109 de saída somados. O cliente atual de
O cliente não expõe contagem de tokens, então não estimamos esse uso. O Brain
recuperou o fato sintético, ativou três áreas de tarefa e três skills, e
verificou 2/2 fatos universais. O artefato
`local/brain/experiments/e29-nvidia-agent-team.json` guarda somente esses metadados,
latências e métricas agregadas.

A primeira execução foi bloqueada antes da chamada de composição: o revisor retornou um
campo diferente do contrato porque o prompt não nomeava as chaves obrigatórias.
O prompt passou a declarar exatamente o objeto e a origem permitida de cada
array. A execução final passou sem relaxar as allowlists. Isso valida o fluxo
para um fixture e uma resposta; não mede precisão geral, taxa de sucesso,
abstenção semântica, segurança contra toda resposta errada, custo financeiro,
desempenho longitudinal ou comportamento em produção. O resultado `v7` é uma
checagem de presença de texto, não uma adjudicação independente da resposta.

## E30 — cabeçote logístico para atribuição de persona no MSC

Foi treinado um cabeçote logístico compacto sobre embeddings multilíngues MiniLM congelados. O corpus público MSC v0.1 fornece conversas humanas de pesquisa em inglês com personas atribuídas; não foram lidos bancos locais de usuários nem chamadas API NVIDIA. A primeira tentativa foi interrompida quando a revisão encontrou fala atual misturada ao histórico e negativos futuros; aquele lote foi descartado. A execução final separa histórico anterior e turno atual, limita negativos a fatos anteriores do outro falante e mantém o teste fechado até congelar três seeds e thresholds.

| Avaliação congelada | Resultado |
|---|---:|
| Pares de treino | 127.326 (63.663 positivos + 63.663 negativos) |
| Validação | 21.522 pares / 500 conversas |
| Teste | 22.492 pares / 501 conversas; zero sobreposição bruta entre splits |
| Baseline cosseno F1 / AUROC / AUPRC | 0,6687 / 0,6754 / 0,6745 |
| Cabeçote seed 26017 F1 / AUROC / AUPRC | 0,7133 / 0,7944 / 0,7899 |
| Ganho F1 da seed primária | +0,0446; IC95% por conversa [0,0365; 0,0529] |
| Robustez | Todas as três seeds ganharam; IC95% de F1 acima de zero em todas |
| ONNX | cabeçote 6.645 bytes; erro máximo NumPy–ORT 6,56×10⁻⁷ |
| Testes do Brain | 148 passaram |

O resultado é específico de atribuição de persona no protocolo MSC. O conjunto é role-play em inglês, balanceado artificialmente em 50/50; não prova extração geral, memória em português, abstenção, esquecimento, isolamento de storage/cache, resposta final nem prontidão de produção. A memória pessoal segue externa por owner_id; o cabeçote é compartilhado e sem estado. Nenhuma integração com backend ou deploy ocorreu. Resultado resumido em README (../../experiments/evaluations/memory_attribution/README.md); hashes e proveniência em model-registry.json (../../experiments/evaluations/memory_attribution/model-registry.json).

## E31 — terminal NVIDIA experimental

O terminal local passou a mensagem atual, até oito mensagens recentes e o contexto tipado do Brain ao cliente NVIDIA existente. A chamada sintética respondeu; o cabeçote de atribuição executou dois exemplos MSC, acertou o positivo e classificou o negativo como positivo. Isso confirma o caminho técnico, não a qualidade geral da conversa, memória em português nem prontidão de produção. Evidência detalhada em e31-terminal-lab.md.

## E32 — navegação experimental em Chrome

O BrowserNavigationAgent usa ferramentas tipadas em páginas HTTP(S) públicas e perfil isolado. Observação, reinspeção e bloqueio de repetição sustentam evidência antes de concluir; login, campos secretos, verificações humanas e ações externas pausam para intervenção manual. Os testes confirmam partes do fluxo, mas não jogos, canvas/arraste, login automatizado ou integração com o app Windows. O agente continua no laboratório, sem integração de produção. Evidência detalhada em [e32-browser-tools.md](e32-browser-tools.md).
