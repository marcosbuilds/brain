# Primeiro piloto de Loran com pesos treinados

> **Relatório de pesquisa, não release.** `v1` neste documento é o identificador
> do checkpoint estudado, não uma versão lançada do Loran. Resultados sintéticos
> e nomes de checkpoints não qualificam uma promoção. Use a evidência prática
> aqui apenas para entender o que foi medido, seus limites e custos.

**Data:** 2026-12-26

## Diagnóstico: por que houve treino e gasto sem melhora

Os resultados não indicam que Loran precisa de mais épocas. O problema aparece
antes do treino:

1. **O primeiro alvo era fácil demais.** No piloto v1, o rótulo era equivalente
   a um bit de correspondência de capacidade já presente na entrada. A rede
   reproduziu a regra fixa; não descobriu uma coordenação melhor.
2. **Os estudos v2 não criaram um controlador adaptativo.** Os checkpoints de
   desenvolvimento alteravam escores, mas a decisão observada ficou constante
   em todas as combinações testadas. A regra fixa, portanto, reproduz a ação
   sem custo de inferência neural.
3. **Parte das matrizes chamadas “Loran” nem usou os pesos treinados.** As
   matrizes de esforço compararam receitas de orquestração que chamavam o mesmo
   Gemini; elas não medem o efeito causal da política neural. Portanto, treinar
   o checkpoint não podia melhorar esse resultado experimental.
4. **As chamadas dos especialistas dominaram o custo.** Nos estudos práticos,
   o orquestrador adicionou chamadas e tokens. Quando todos os braços passaram,
   não havia diferença de qualidade para justificar esse gasto; nos estudos
   amplos, chamadas extras também não produziram entregas completas.
5. **A coleta não produziu sinal elegível suficiente.** Há poucas famílias,
   outcomes incompletos ou repetidos e artefatos sem candidatos contrafactuais
   compatíveis com o treinador novo. Repetir as mesmas tarefas aumenta custo,
   não a diversidade de situações em que uma escolha diferente seria útil.
6. **A infraestrutura interrompeu avaliações maiores.** 429/503 e falhas de
   sandbox deixaram matrizes incompletas. Uma matriz interrompida não informa
   se os pesos melhoram qualidade; só comprova que a execução não sustentou o
   protocolo tentado.

**Conclusão prática:** interromper treino e matrizes grandes por enquanto. Usar
uma regra fixa barata como coordenador provisório. Retomar coleta somente para
responder uma pergunta estreita: em quais tarefas reais a decisão de chamar um
especialista ou fazer verificação extra muda o resultado, e esse ganho supera
seu custo total? Se as decisões não variarem ou não ganharem do baseline, parar
de treinar para esse domínio. Essa regra de parada evita transformar gasto em
progresso presumido.

**Conclusão:** o checkpoint ONNX é resultado de treinamento real. No piloto sintético de roteamento local, passou numericamente pelos limites definidos para aquele conjunto, mas empatou com uma regra fixa que implementa o mesmo bit explícito. Nas tarefas práticas de código abaixo, nenhuma matriz Gemini terminou inteira: a maior rodada chegou a 37/42, com 4 sucessos completos entre 36 sessões pontuadas, e foi interrompida por HTTP 429. **Ainda não há evidência de vantagem causada pelos pesos, redução estável de falhas de 75% ou ganho de 4× em qualidade e velocidade.**

## O que foi executado

- O coletor criou 300 decisões controladas, divididas em 100 para treino, 100 para validação e 100 para teste. Cada decisão avaliou três operações: escrita em arquivo local permitido, gravação de fato em SQLite e criação de rascunho HTTP em loopback. São 900 operações verificadas por `HostVerifier`.
- Os três splits usam cinco famílias sintéticas disjuntas cada, mas compartilham o mesmo esquema e os mesmos três tipos de operação. Não entram tráfego de produção, texto de usuário ou dados reais do Gemini.
- Uma política neural foi treinada por 100 épocas, exportada para ONNX e executada localmente. O artefato teve mesmo argmax do scorer NumPy em todos os 100 grupos de validação; erro absoluto máximo `3,8147e-6`.
- A comparação usou `gemini-3.5-flash-lite`, Gemini direto, Gemini com prompt generalista congelado, uma regra Loran fixa e os pesos treinados. O baseline foi escolhido na validação antes de abrir o holdout. A ordem dos braços foi aleatória em cada bloco; todas as operações locais começaram de snapshots equivalentes.

## Teste reservado

| Braço | Conclusões verificadas | Falhas ponta a ponta | Tempo total | Conclusões por hora |
|---|---:|---:|---:|---:|
| Gemini direto (baseline congelado) | 69/100 | 31 HTTP 429 | 298,272 s | 832,8 |
| Gemini com prompt generalista | 58/100 | 41 HTTP 429 + 1 HTTP 503 | 344,016 s | 606,9 |
| Loran fixo | 100/100 | 0 | 741 ms | 485.830,0 |
| Loran treinado, com inicialização fria | 100/100 | 0 | 817 ms (793 + 24 ms de partida) | 440.636,5 |

Tomando as falhas HTTP do Gemini como falhas de disponibilidade ponta a ponta, o braço treinado teve 100% menos falhas observadas que o Gemini direto e aproximadamente **529×** mais conclusões por hora, incluindo o carregamento inicial do ONNX. Em termos puramente descritivos, o piloto ultrapassa os limiares numéricos 75% e 4× escolhidos pelo usuário.

As falhas não ficaram distribuídas de modo uniforme entre os cinco blocos de família: em `snapshot_state`, Gemini direto teve 3/20 sucessos (17 erros 429) e o prompt generalista 2/20 (18 erros 429). São 35 das 73 falhas Gemini totais concentradas nessa família. O experimento não guardou cabeçalhos ou corpo de quota do provedor, então não é possível diagnosticar qual limite gerou os erros; a concentração por bloco reforça o risco de efeito temporal de rate limit.

Isso não prova uma vantagem de qualidade do modelo: os **69/69** pedidos diretos e **58/58** pedidos generalistas do Gemini que chegaram à execução também passaram pelo verificador. Todas as falhas Gemini do holdout foram erros do provedor. A documentação do Google informa que os limites variam por modelo, projeto e nível de uso e que a capacidade real pode variar; a cota ativa é consultada no AI Studio ([documentação oficial](https://ai.google.dev/gemini-api/docs/rate-limits)).

## O que o treinamento acrescentou

O Loran treinado empatou com a regra fixa em qualidade: **100/100 para ambos**. O treinamento também não acelerou esta política: o braço fixo levou 741 ms e o treinado 793 ms no total. O modelo neural demora cerca de 1 ms por inferência depois de carregado, mas o benchmark inclui execução do cenário e do verificador.

Uma auditoria das 900 linhas confirmou que o rótulo coincide exatamente com um único sinal já fornecido ao modelo: `candidate.capability_id` está em `observation.required_capability_ids` em todas as 300 linhas positivas e ausente em todas as 600 negativas. Os 900 candidatos também têm o mesmo tipo (`invoke_agent`). Assim, a rede aprendeu uma correspondência explícita entre capacidade pedida e capacidade candidata. A regra fixa implementa a mesma relação diretamente; esse conjunto não demonstra descoberta de estratégia nova.

Também fiz uma ablação do ONNX em memória, sem alterar o checkpoint: a feature `candidate.capability_matches_required` é a dimensão 212 de 231. O modelo original fez 100/100 nos três splits; zerar essa feature derrubou a seleção para 33/100 em cada split, e invertê-la deu 0/100. Isso mostra que a rede depende do bit que já codifica a regra explícita.

Esse resultado é importante para a decisão de produto: uma política local estreita e fixa já resolve as três operações estruturadas do piloto. Os pesos são reais e executáveis, mas ainda não demonstraram ganho sobre a regra fixa. Este experimento não avalia geração de linguagem, tarefas abertas, automação em repositórios ou navegador, nem trabalho de usuário em ambiente real.

O scorer ONNX permanece em `models/loran/training/inference.py`; nenhum módulo de `braincore` o importa. O `candidate-selection.onnx` usado pelo `CandidateRanker` ativo é um agregador determinístico para embeddings semânticos, sem pesos aprendidos. Portanto, o MLP treinado ainda não está integrado ao runtime ativo.

## Critério de evidência

O resultado é um piloto exploratório com uma execução e somente cinco famílias sintéticas no holdout. As falhas Gemini concentram-se em HTTP 429, o que confunde comparação de disponibilidade com qualidade do modelo e pode refletir cota do projeto. Não há intervalo de confiança pareado nem amostra de famílias ampla para sustentar uma inferência sobre tarefas futuras. Por isso, o gate confirmatório de 4× permanece fechado, apesar de os números observados neste conjunto excederem 4×.

O relatório estima `US$ 1,0081499` em equivalente de tier pago. Esse total já inclui o teto assumido de `US$ 0,01` para cada uma das 90 chamadas Gemini sem usage conhecido. É estimativa de planejamento: não é invoice, não garante limite de cobrança e o tier da conta não foi observado.

## Trabalho de código e níveis de esforço

Uma matriz prática separada executou 42 sessões: três correções de código (`code_effort_parser`, `code_memory_isolation`, `code_privacy_route`), duas repetições e sete braços. Os graders ocultos foram executados pelo Docker `python@sha256:65bd3d9f1d7fa268dd1909973ba7eb4bdf41f6dcf2cfbe76ba9528b170f3fd79`. Todas as 42 sessões passaram seus checks; não houve falha de provedor. Essa matriz usou 5 s entre chamadas Gemini.

**Correção de throughput após auditoria do runner:** as tarefas/hora e o bootstrap dessa matriz somavam `wall_ms` por sessão, mas o executor aplicava pausas de 5 s entre condições fora dessa medida. Portanto, `1,20×` do Loran baixo, `0,33×` do máximo e seus intervalos descrevem tempo ativo das sessões; não são tarefas/hora ponta a ponta na cadência usada. Não usar esses números para afirmar velocidade prática nem a meta de `4×`. O runner v3 registra as pausas e padroniza para cada condição a média do intervalo medido multiplicada por `n−1`; assim, uma pausa de posição aleatória não fica creditada apenas ao braço anterior. Relatórios antigos ficam preservados como foram produzidos.

| Braço | Sucessos | Chamadas médias/tarefa | Tokens médios (entrada+saída) | Tempo médio | Tarefas verificadas/h |
|---|---:|---:|---:|---:|---:|
| Gemini direto | 6/6 | 4,00 | 22.102 | 23,95 s | 150,30 |
| Gemini generalista | 6/6 | 3,83 | 21.685 | 23,75 s | 151,60 |
| Loran baixo | 6/6 | 3,50 | 18.920 | 19,90 s | 180,91 |
| Loran médio | 6/6 | 7,00 | 43.524 | 42,56 s | 84,58 |
| Loran alto | 6/6 | 7,50 | 48.020 | 45,59 s | 78,97 |
| Loran extra | 6/6 | 8,67 | 55.673 | 56,88 s | 63,30 |
| Loran máximo | 6/6 | 11,33 | 73.691 | 71,94 s | 50,04 |

As pontuações foram 100/100 em todos os braços, portanto este conjunto não separou qualidade. O perfil baixo fez 1,20× mais tarefas/hora que Gemini direto. O perfil máximo fez 0,33×, com cerca de 3,0× a latência média e 3,33× os tokens médios do direto. Mais esforço não melhorou a taxa de sucesso nestas tarefas; aumentou custo e tempo. São três famílias de código repetidas duas vezes, o que continua sendo evidência de piloto, não confirmação geral.

Adicionei comparação pareada com bootstrap por família para expor a incerteza dessa matriz. A diferença de sucesso foi `0,0` ponto percentual para cada nível, com IC bootstrap `[0,0]` porque os seis resultados de cada braço ficaram no teto de 100%. A razão de throughput de `loran_low / gemini_direct` foi `1,20` (IC95% `[0,97; 1,41]`); `loran_max / gemini_direct` foi `0,33` (IC95% `[0,30; 0,37]`). O bootstrap usa só três famílias e o artefato marca esses intervalos como instáveis e não confirmatórios. Os dez contrastes estão em `local/brain/data/brain-lab/loran-effort-code-gemini-primary-20261226-inference.json`; o cálculo é reproduzível com `models/loran/training/paired_inference.py`.

### Tarefas multi-arquivo baseadas no Brain: rodada interrompida

Preparei três tarefas em dois arquivos cada, derivadas de invariantes de feedback verificado, orçamento de memória por lacuna e revisões/cache temporal. Os graders em Docker têm 23, 17 e 18 verificações; soluções de referência passaram `58/58`, e os defeitos sem correção foram detectados. Isso valida os graders, não o desempenho do agente.

A matriz prevista tinha 42 sessões. Na primeira repetição (5 s entre requests), Gemini direto passou a política verificada com `100/100`, enquanto `loran_low` marcou `87,5/100`, `loran_medium` `70,83/100` e `loran_max` `83,33/100`; os três perfis Loran falharam o critério completo. O perfil alto foi interrompido por HTTP 429 após 11 chamadas e `36.236` tokens nessa sessão. A rodada parou em `5/42`.

Uma repetição com intervalo mínimo de 10 s e retries controlados também parou: o perfil médio recebeu `429`, recuperou em `200` após 30 s, mas a resposta estruturada do modelo foi inválida e foi contada como falha (`0/100`); na sessão direta seguinte, três tentativas terminaram em 429 após 90 s totais de espera. Uma sondagem posterior com extração protegida da categoria da quota repetiu 429 em três tentativas. O corpo não expôs uma métrica de quota reconhecível, então a categoria ficou `unknown`; não é possível distinguir RPM, TPM ou outro limite. Os relatórios locais preservam cada tentativa: `loran-brain-core-gemini-20261226-retry.json`, `loran-brain-core-gemini-20261226-retry2.json` e `loran-quota-probe-gemini-20261226.json`.

Para as próximas repetições, retries de 429 e 5xx respeitam `Retry-After`; sem o cabeçalho, esperam 30 s e 60 s antes das tentativas seguintes, com máximo de três tentativas.

Esses dados parciais não estimam o efeito dos níveis nem permitem comparar qualidade geral. Não vou preencher as sessões ausentes com zeros ou combinar rodadas com cadências diferentes. A cota observada no projeto configurado não sustentou o protocolo completo; é necessário um intervalo de uso estável antes de retomar a matriz.

### Repetição no projeto Gemini secundário: interrompida em 5/42

Após uma sonda simples bem-sucedida no segundo projeto configurado localmente, repeti a matriz com intervalo mínimo de 10 s e backoff de 30/60 s em 429 e 5xx. A ordem foi randomizada (seed `20261230`), mas o provedor interrompeu o primeiro bloco antes de Gemini generalista e Loran extra. Não houve repetição nem cobertura das outras duas tarefas, então estas cinco observações não formam uma estimativa pareada completa.

| Condição | Nota | Sucesso completo | Chamadas / tokens | Espera de retry | Tempo total | Estado |
|---|---:|---:|---:|---:|---:|---|
| Loran médio | 0/100 | Não | 4 / 14.197 | 120 s | 165,6 s | Saída estruturada inválida após retries |
| Gemini direto | 87,5/100 | Não | 8 / 30.693 | 210 s | 310,6 s | 3 checks críticos falharam |
| Loran baixo | 83,33/100 | Não | 4 / 7.933 | 0 s | 39,5 s | Checks críticos falharam |
| Loran máximo | 91,67/100 | Não | 19 / 79.400 | 90 s | 315,5 s | Checks críticos falharam |
| Loran alto | — | — | 3 / 3.267 | 90 s | 122,3 s | HTTP 503 após retries; sem nota |

As quatro notas válidas foram todas abaixo do critério de sucesso completo. Loran máximo teve a maior nota observada, mas usou mais chamadas e levou quase oito vezes o tempo do Loran baixo; uma tarefa parcial não permite concluir que um nível seja melhor em geral. O alto não recebeu nota. O total estimado foi `US$ 0,0797398` em equivalente de tier pago, incluindo reserva de uso desconhecido; não é cobrança observada. Artefatos: `loran-brain-core-gemini-secondary-20261226-retry.json` e `loran-brain-core-gemini-secondary-20261226-retry.runs.jsonl`.

O intervalo de 10 s e o backoff não evitaram a indisponibilidade. Google informa que cota varia por modelo, projeto e nível e que capacidade real pode variar ([documentação de rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)). Como houve HTTP 429/503 e só um bloco, não atribuir essas diferenças de tempo ou sucesso ao esforço de agente.

### Nova matriz do segundo projeto: 37/42 e falha de cota

Após uma sonda simples bem-sucedida, reiniciei a matriz das três tarefas multi-arquivo com seed `20261231`, intervalo mínimo Gemini de 10 s e 5 s entre condições. Foram gravadas 37/42 sessões antes de a última condição terminar em HTTP 429. O estado contém 29 sessões `completed`, 7 `failed` e 1 `provider_failed`; 36 receberam nota e quatro passaram todos os checks. As sete falhas de execução incluem seis saídas inválidas e um esgotamento de orçamento de ações. A condição interrompida (Loran máximo, temporal, repetição 2) teve 14 tentativas HTTP, 270 s de retry, 371,5 s de tempo total e nenhum score. Custo estimado: `US$ 0,6089609` equivalente a tier pago, incluindo `US$ 0,01` reservado por uso ausente; não é uma cobrança observada.

| Condição | Sessões com nota | Sucessos completos | Nota média | Tempo médio observado |
|---|---:|---:|---:|---:|
| Gemini direto | 6 | 1 | 53,01 | 89,9 s |
| Gemini generalista | 5 | 0 | 79,01 | 173,2 s |
| Loran baixo | 5 | 0 | 23,33 | 38,6 s |
| Loran médio | 5 | 0 | 58,06 | 119,4 s |
| Loran alto | 5 | 1 | 43,33 | 160,0 s |
| Loran extra | 5 | 1 | 66,39 | 215,1 s |
| Loran máximo | 5 | 1 | 66,78 | 304,2 s* |

`*` O tempo médio do máximo inclui a sexta sessão que terminou por falha do provedor; a nota média usa somente as cinco sessões pontuadas. Todas as condições Loran de baixo a extra, assim como os dois baselines, têm nota média calculada incluindo saídas inválidas como zero. O bloco incompleto não sustenta IC confirmatório. Nesta amostra descritiva, Loran máximo teve a mesma contagem de sucessos completos que Gemini direto (1/6) e aproximadamente 3,4× o tempo médio. As médias de nota variam por tarefa e repetição, portanto não são prova de ganho geral.

Alguns pares mudaram muito entre as duas repetições: na política, Gemini direto passou de saída inválida `0/100` para `95,83/100`, Loran máximo de `100/100` para saída inválida `0/100`, e Loran extra de `87,5/100` para `100/100`. Na agenda, Loran máximo caiu de `88,89` para `55,56` e esgotou o orçamento de ações; Loran extra subiu de `61,11` para `83,33`, levando mais tempo. No temporal, Loran alto passou uma vez (`100/100`, 105,6 s), mas Gemini direto também passou na repetição seguinte (`100/100`, 71,8 s); a condição temporal do Loran máximo foi interrompida por 429. São diferenças observadas, sem inferência além das três famílias.

Depois de duas sondas simples que passaram (`1/1`, uma chamada cada), iniciei um bloco completo separado de sete condições para replicar o temporal. A primeira chamada de código do Gemini direto terminou em 429 após três tentativas e 90 s de retry; o bloco parou em `1/7`, sem score. Assim, a disponibilidade em uma chamada curta não garantiu capacidade sustentada para trabalho de código. Relatórios: `loran-brain-core-gemini-secondary-rerun3-20261226.json` (`37/42`), `loran-brain-temporal-recovery-gemini-secondary-20261226.json` (`1/7`) e as duas sondas `loran-provider-health-secondary-20261226.json` / `loran-provider-health-secondary-20261226-r2.json`.

Os 36 traces da matriz têm 393 passos distribuídos por três famílias e escopo `synthetic_lab_only`. Cada trace contém reward terminal do episódio, mas não uma verificação contrafactual independente para cada ação alternativa; nenhum dos 393 passos tem rótulo próprio. Esses traces servem para depurar fluxo e consumo de recursos, não para fabricar rótulos de treino por passo. O replay posterior acrescenta outcomes de snapshots completos salvos, mas continua limitado a três famílias e não cria decisões contrafactuais independentes para cada ação. O bloco suplementar falhou antes de produzir trace.

### Pré-checagem sustentada de carga após o plano corretivo

Depois de corrigir o runner para incluir o pacing medido no throughput, executei uma simulação de carga de `3 tarefas × 2 repetições × 7 condições`, com 5 s entre sessões, no modelo Gemini e projeto configurados localmente. Ela parou em `1/42`, na primeira condição, após cinco tentativas HTTP e `120.000 ms` de espera por retry. A sessão ficou `provider_failed`, sem score nem sucesso verificável. O relatório estimou `US$ 0,010323` equivalente a tier pago, incluindo reserva de `US$ 0,01` por uso desconhecido; não é cobrança observada. Artefato local: `local/brain/data/brain-lab/practical-eval-15f4c2ceed9e.json`.

**Decisão do gate:** a carga sustentada não passou. Este bloco só demonstra indisponibilidade sob a cadência tentada; não é evidência de qualidade, não testa esforço e não libera o holdout. Não foram feitas novas sondas depois da falha. O runner v3 registra cada `schedule_pause_ms`, e a inferência v2 calcula sucesso/falha ponta a ponta (provider failure como falha), throughput com pacing, e qualidade condicional apenas entre pares avaliáveis.

### Piloto local de execução contrafactual

Para testar se o bloqueio de dados era corrigível, executei quatro variantes explícitas de `code_effort_parser` contra o grader Docker independente. Cada candidato foi escrito em uma cópia temporária própria do mesmo snapshot; a ordem foi embaralhada com seed `913771`. O grader executou seis checks por candidato. Resultado: `strip_and_empty_default` passou `6/6`; `starter_snapshot` falhou `4/6`; `strip_only` e `empty_check_before_type` falharam `5/6` cada. O host validou `4/4` recibos e hashes antes/depois iguais para todos os workspaces. Imagem: `python@sha256:65bd3d9f1d7fa268dd1909973ba7eb4bdf41f6dcf2cfbe76ba9528b170f3fd79`; grader SHA-256 `9994eb1965a3d6a6c521c2cad14cd963ccf91ac248ce8989890553a9b4d02214`; manifest SHA-256/rows SHA-256 estão no próprio artefato.

Esta execução mostra que o coletor recupera resultados reais diferentes para candidatos comparáveis e que os recibos correspondem ao grader. As variantes foram escritas manualmente, só há uma tarefa/família, e não houve chamada Gemini, inferência ou treinamento. Portanto, são evidências de funcionamento do coletor, não exemplos elegíveis para treinar pesos, nem uma estimativa de desempenho. O limite ficou registrado no manifest (`pilot_only=true`, `training_eligible=false`). Artefatos: `local/brain/runtime/brain-loran/counterfactual-pilot/20261226T144335Z-a4ba230b11/`.

### Replay de artefatos das operações Gemini existentes

Implementei `replay_practical_candidates.py` e reexecutei os `final_files` do relatório multi-arquivo de 37 sessões no grader Docker atual. O SHA-256 do `tasks.json` coincidiu com o relatório (`8d5961…9639`); os 37 mapas de arquivos cobriam exatamente os caminhos de cada tarefa. Não usei `objective_success`, score, nem os receipts históricos como rótulos: cada outcome veio de uma nova execução isolada. A imagem foi `python@sha256:65bd3d9f1d7fa268dd1909973ba7eb4bdf41f6dcf2cfbe76ba9528b170f3fd79`, e o hash do runner está no manifest.

O grader atual produziu 33 receipts válidos, todos iguais aos counts da rodada original; quatro snapshots fizeram o grader encerrar com erro e ficaram indefinidos. Nos 33 válidos, cinco passaram e 28 falharam. Quatro aprovações vieram de sessões concluídas; a quinta veio do snapshot salvo numa sessão `provider_failed`, contando apenas como qualidade daquele artefato, não como tarefa concluída. Os 37 registros pertencem a três famílias, com repetição incompleta na família temporal. Isso valida a reprodução de outcomes de artefato, mas não gera treino, calibração ou inferência de generalização.

O bloco está em `local/brain/runtime/brain-loran/candidate-replay/20261226T145431Z-fa9fb44a7b/`. O script recusa um relatório cujo task-set hash não coincida com o atual, não grava prompts/código/caminhos de credenciais no artifact e mantém o status operacional original separado do resultado do grader.

### Correção de arquitetura decidida após o piloto

A revisão independente confirmou outro bloqueio: o scorer v2 estima pass/fail por estratégia, mas não escolhe esforço e não aprende a relação entre qualidade e custo. Assim, mesmo que treinado, não comprovaria coordenação adaptativa. O próximo desenho passa a gerar candidatos `(strategy_class, effort_profile)`, registrar sucesso verificado e custo/latência medidos, e treinar alvos separados para qualidade e recursos. Uma política `loran_adaptive` será avaliada adicionalmente; `loran_max` continua como contraste primário do requisito literal de 4×. O conjunto local atual ainda não tem amplitude de famílias para treino/holdout e a cota Gemini continua sem Gate B.

### Estado do treinador v2 após revisão independente

Implementei o núcleo de treino candidate-level v2, mas **não treinei nem compilei um checkpoint com esse treinador**: ainda faltam outcomes contrafactuais elegíveis por candidato e famílias separadas para treino/validação/teste. Há um checkpoint utilitário distinto, `local/brain/runtime/brain-loran/codex-study/v2-dev-01/loran-v2-utility-dev.onnx`, ajustado em seis pares. Seu recibo registra `development_only=true` e `promotion_eligible=false`; ele serviu ao protocolo exploratório Codex e não está integrado ao runtime. O ONNX tem SHA-256 `d12b8734baac2c8ecb1237b56c3afc94f7288e8743cb4b6fede442d1f70d5e13`; o recibo `training.json` tem SHA-256 `cab4e2cedb62b3fc1baa0ea60938666659caa92602181566c67f25d7525db035`. Os testes de software do treinador candidate-level usam receipts e outcomes artificiais em `tmp_path`; demonstram validação do formato, matemática de treino, abstinência e paridade ONNX, não evidência de qualidade ou origem real.

As correções da revisão removem hashes de capacidade/efeito e bits de correspondência, adicionam classes fechadas de estratégia, recalculam features do payload anterior à ação, vinculam outcomes a receipts e hashes do contexto, workspace, candidato e trace, mantêm linhagens/famílias disjuntas, filtram agentes inelegíveis, abstêm em empate e suportam abstenção total. O piloto local e o replay agora reexecutam candidatos no grader, mas os artifacts ainda não seguem o schema do treinador candidate-level: não têm conjunto amplo de candidatos por decisão, configuração de esforço como ação, nem famílias suficientes para treino/validação/teste separados. Os receipts locais também não são assinaturas criptográficas. Portanto, **não treinei pesos para o scorer candidate-level v2/v3**; não é válido aproveitar 33 outcomes em três famílias como se fossem uma amostra independente.

O que estes ensaios sustentam: os graders práticos funcionam, alguns braços Loran concluíram tarefas reais e níveis diferentes mudaram custo, tempo e nota. O que não sustentam: redução estável de falhas de 75%, 4× mais tarefas/hora, superioridade geral sobre Gemini direto/generalista, efeito causal dos pesos ONNX, ou uma diferença científica generalizável entre todos os níveis de esforço. Para isso ainda são necessárias mais famílias independentes, cota estável, matriz completa e holdout separado.

As condições Loran aqui são perfis de orquestração que chamam o mesmo Gemini por baixo; a matriz não executou o checkpoint ONNX treinado. Ela mede o efeito do pacote de papéis/chamadas nessas tarefas, não o efeito causal dos pesos neurais.

Para a métrica operacional, calculei 10.000 reamostragens bootstrap pareadas por família contra Gemini direto, usando os blocos disponíveis em cada comparação. Falha do provedor conta como tarefa ponta a ponta não concluída e conserva o tempo registrado; não recebe nota de qualidade. Loran máximo ficou em `0,296×` o throughput verificado de Gemini direto; a diferença de sucesso foi `0` ponto percentual, com IC95% `[-50; +50]` p.p. O IC da razão de throughput foi retido porque `3.012/10.000` reamostragens tinham zero sucessos no Gemini direto. Para Loran alto e extra, a diferença de sucesso observada foi `+20` p.p., mas os ICs foram `[0; 100]` e `[0; 50]` p.p., respectivamente; a razão de throughput é indefinida porque o Gemini direto teve zero sucessos nos cinco blocos pareados desses perfis. Baixo e médio tiveram diferença observada `0` p.p.; a razão também é indefinida. Os três clusters de família tornam todos esses intervalos instáveis e exploratórios, sem confirmação da hipótese de 4×. Cálculo e dados de entrada: `loran-brain-core-gemini-secondary-rerun3-inference.json`.

**Limite de medição:** esses cálculos também usam somente o `wall_ms` das sessões e deixam fora os 5 s de pacing entre condições. Assim, `0,296×` não é uma razão corrigida de throughput prático. A rodada continua inconclusiva por poucos clusters, bloco interrompido e falhas de cota, independentemente dessa correção de tempo.

Este teste mede pacotes de papéis/chamadas Loran que usam o mesmo Gemini por baixo. Não usou o checkpoint ONNX treinado. O custo estimado total dos sete braços foi `US$ 0,129368` em equivalente de tier pago, não uma cobrança observada. Relatório integral: `local/brain/data/brain-lab/loran-effort-code-gemini-primary-20261226-verified.json`; o JSONL em `.runs.jsonl` contém checkpoints por sessão.

## Pré-checagem Gemini mais recente — interrompida sem score

Em 27/12/2026, uma nova pré-checagem com `gemini-3.5-flash-lite` usou três
tarefas sintéticas, uma repetição e os cinco níveis. O runner encerrou após a
primeira unidade (`direct_sum`, `extra`) falhar: 1 de 15 sessões iniciadas, 0
blocos completos, duas chamadas de estágio iniciadas e uma concluída. A unidade
levou 20,394 s; usage ficou incompleto (1.018 tokens de entrada e 94 de saída
reportados). A classe da falha não foi identificada, então não há score de
qualidade nem diagnóstico de cota. A estimativa equivalente a tier pago é um
limite inferior de `US$ 0,000540`, não uma cobrança observada.

Relatório local: `local/brain/data/brain-lab/effort-eval-1237d51568e0.json`; tarefa
v3 SHA-256 `99c653cc9195834b2f7471b2a74c443a4e6d86627897a0172c08da1fd285297d`.
Esta falha mantém o Gate B fechado. Ela não é resultado de qualidade e não
completa a matriz confirmatória. Os dados históricos de Codex continuam sendo
um estudo separado, sem substituir o comparador Gemini.

### O que os níveis atuais realmente alteram

`Low`, `Medium`, `High`, `Extra` e `Max` configuram limites locais de contexto,
eventos e saída; os três maiores também montam mais etapas serializadas. O
adaptador em `runtime/src/provider.rs` não envia controle nativo de raciocínio
ao provedor. Assim, estes ensaios comparam políticas de orquestração e chamadas,
não cinco níveis internos de raciocínio do Gemini. A documentação oficial
define níveis suportados por modelo e recomenda avaliá-los separadamente
([Gemini thinking](https://aistudio.google.com/docs/thinking)).

## Artefatos e reprodução

- Plano, hipóteses, treino e gate confirmatório: [`PLAN.md`](PLAN.md).
- Implementação do comparador: [`benchmark.py`](training/benchmark.py).
- Coletor de decisões e receipts: [`collect_data.py`](training/collect_data.py).
- Treino/exportação e verificação de hashes: [`train.py`](training/train.py).
- Auditoria reproduzível do sinal de capability e do top-1 por split: [`audit_model_signal.py`](training/audit_model_signal.py); relatório local `local/brain/data/brain-lab/loran-v1-signal-audit.json` (300/300 decisões para regra fixa e ONNX).
- JSON integral do ensaio: `local/brain/data/brain-lab/loran-action-eval-647289259401.json` (ignorado pelo Git, em estado local).
- Dataset de treino: `local/brain/runtime/brain-loran/training/loran-supervised-pairs-v1.jsonl`, SHA-256 `b00e73efadab13a72ebc12c585fb64fe7c0a72e6d48a32a2e80366411c1bbeb2`.
- Checkpoint ONNX: `local/brain/runtime/brain-loran/models/loran-action-seed-20261226.onnx`, SHA-256 `0b646d094fe663123521860f454444b843289ed1b2c5cf684a8c0e025eb58034`.
- Checkpoint utilitário Codex de desenvolvimento, inelegível para promoção: `local/brain/runtime/brain-loran/codex-study/v2-dev-01/loran-v2-utility-dev.onnx`, SHA-256 `d12b8734baac2c8ecb1237b56c3afc94f7288e8743cb4b6fede442d1f70d5e13`; recibo `training.json` classifica seis pares como `development_only` e marca `promotion_eligible=false`.
- Treinador v2: [`features_v2.py`](training/features_v2.py), [`train_v2.py`](training/train_v2.py) e [`test_train_v2.py`](training/test_train_v2.py). A suíte dirigida do treinador, inferência pareada e runner ficou em `70 passed`; esses testes incluem fixtures sintéticas e não geraram checkpoint v2 nem evidência de qualidade.
- Piloto controlado e replay de artefatos: [`local_counterfactual_pilot.py`](training/local_counterfactual_pilot.py) e [`replay_practical_candidates.py`](training/replay_practical_candidates.py). Os resultados ficam em `local/brain/runtime/brain-loran/` e estão marcados como inelegíveis para treinamento.
- Comparador pareado atual: [`paired_inference.py`](training/paired_inference.py), com razões separadas de falhas verificadas e ponta a ponta, pacing padronizado e marcação de matriz completa/incompleta. Ele ainda calcula um contraste por execução; tendência ordinal, Holm e ICs simultâneos para os níveis secundários são tarefas obrigatórias do Gate A.
- A suíte completa anterior à migração dos caminhos passou `492 passed, 1 skipped in 254.06s`.
- Após tornar os caminhos autônomos em 27/12/2026, a suíte completa passou `485 passed, 8 skipped in 121.00s`. Sete skips são verificações de graders que exigem daemon Docker ativo; o binário existe, mas o daemon local não respondeu. Esses checks ficam sem resultado nesta execução, não contam como aprovados. O skip restante já existia.
- Não iniciei uma nova comparação pelo gateway Codex após a falha da pré-checagem Gemini: o protocolo exige o grader Docker independente e o daemon local está indisponível. Nenhuma chamada nova ao gateway ou resultado foi registrado.
- Reexecutei a auditoria do checkpoint v1 já dentro de `local/brain`: regra fixa e ONNX acertaram `300/300` decisões. Resultado local: `local/brain/data/brain-lab/loran-v1-signal-audit.json`; isso confirma empate com a regra, não vantagem neural.
- Os dados de pesquisa e modelos locais necessários foram copiados sob `local/brain/`; o manifesto `local/brain/archive/evidence-preservation-manifest.json` registra hashes e a derivação de um relatório cujo campo de origem continha caminho absoluto. O arquivo original não foi alterado.
- Matriz de código e esforço com Gemini: `local/brain/data/brain-lab/loran-effort-code-gemini-primary-20261226-verified.json` (42/42 completa; JSONL `loran-effort-code-gemini-primary-20261226-verified.runs.jsonl`).
- Contrastes pareados e ICs por bootstrap de família (3 famílias; não confirmatórios): `local/brain/data/brain-lab/loran-effort-code-gemini-primary-20261226-inference.json`.
- Graders multi-arquivo de política/agenda/temporal validados por referência: `58/58`; a matriz Gemini correspondente foi interrompida por HTTP 429 (relatórios locais acima).
- Repetição de 10 s no segundo projeto configurado: cinco sessões registradas, interrompida por HTTP 503; relatório `local/brain/data/brain-lab/loran-brain-core-gemini-secondary-20261226-retry.json` e checkpoints em `.runs.jsonl`.
- Nova matriz multi-arquivo no segundo projeto: `local/brain/data/brain-lab/loran-brain-core-gemini-secondary-rerun3-20261226.json` (37/42; HTTP 429 na condição final).
- Bootstrap pareado exploratório da nova matriz (3 famílias, 10.000 resamples; falha do provedor como insucesso ponta a ponta): `local/brain/data/brain-lab/loran-brain-core-gemini-secondary-rerun3-inference.json`.
- Bloco temporal suplementar e sondas curtas: `local/brain/data/brain-lab/loran-brain-temporal-recovery-gemini-secondary-20261226.json` (1/7; HTTP 429), `loran-provider-health-secondary-20261226.json` e `loran-provider-health-secondary-20261226-r2.json` (ambas 1/1).

O JSON foi produzido antes de corrigir o texto explicativo do gate no código. A afirmação numérica nele de que “zero baseline failures” impediria a análise está errada: o holdout tem 31 falhas de provedor no baseline direto. Este documento registra os números observados e a razão correta para não declarar confirmação: incerteza não estimada, poucas famílias sintéticas e falhas dominadas por rate limit. O código atual mantém o gate fechado com essa explicação corrigida.

## Próxima fase para mostrar valor dos pesos

O próximo dataset precisa ter várias ações candidatas com a mesma capacidade ampla, como `repo.change`, para que a feature de correspondência de capability fique constante e uma regra de um bit não resolva o benchmark. Os graders ocultos em `experiments/evaluations/practical_work/tasks.json` já sustentam o replay isolado de candidatos; agora faltam tarefas/famílias independentes e o schema de execução para candidatos `(estratégia, esforço)`. Gemini worker, quando usado, deve ser idêntico entre braços equivalentes para medir especificamente a escolha de ação de Loran.

Não reutilizar as recompensas finais atuais como rótulos por passo. Para cada decisão, preservar o estado antes da ação, executar candidatos de forma isolada e reaplicar a mesma continuação congelada e o mesmo grader. Quando várias ações passarem ou nenhuma passar, o formato de treino precisa suportar múltiplos rótulos/empates e resultados negativos, em vez de fabricar um vencedor. O holdout deve usar famílias e tarefas novas, com ordem de família randomizada e rate limits Gemini estabilizados antes de reservar a amostra. O piloto de coleta e o replay de candidatos foram executados; o treino v2/v3 e o holdout continuam pendentes.
