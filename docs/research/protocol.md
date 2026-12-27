# Brain Lab: protocolo experimental

> Nota de proveniência: referências a persona e produto hospedeiro foram
> redigidas nesta cópia para separar o Brain. Relatórios correspondentes são
> históricos; alterações de texto invalidam hashes de prompts e não criam uma
> nova execução reproduzível.

## Questão principal

A agenda de lacunas, ativação tipada e especialização seletiva conseguem manter a qualidade de uma resposta com menor custo total e menos contexto irrelevante do que métodos fortes? Hipóteses prévias, resultados negativos e versões de dataset ficam registrados.

| ID | Hipótese | Controle | Métrica/critério proposto |
|---|---|---|---|
| E00 | infraestrutura filtra registros e relações | testes negativos unitários | zero vazamentos no conjunto testado |
| E01 | expansão tipada aumenta cobertura vs lexical | mesma coleção e orçamento | recall/exatidão maior sem piora material de precisão |
| E02 | agenda por lacuna evita perda multiassunto | top-k global, top-k aumentado | recall por assunto + volume; não piorar perguntas simples |
| E03 | recuperação seletiva reduz custo total | contexto integral quando couber, janela, RAG forte, HippoRAG-style | custo por sucesso, qualidade e latência |
| E04 | equipes seletivas superam agente único | mesmo modelo e orçamento total | qualidade por dólar; ablação de cada papel |
| E05 | manutenção temporal preserva validade | sem curadoria, curadoria por regras | atualização, contradição, abstenção, custo amortizado |
| E06 | VCL reduz custo de coordenação | JSON, texto curto, referência e materialização | tokens reais + fidelidade + erros de plano |
| E07 | cache permite reaproveitamento seguro | cache desligado | custo, hit rate, zero vazamento/reuso desatualizado |
| E08 | escala sustentável | 1k/10k/100k/1M registros | p50/p95, RAM, I/O, custo de índice e update |
| E09 | sistema generaliza | corpus independente/LongMemEval e cenários próprios | QA, abstention, tempo, fonte correta |

## E00/E01 executados

`experiments/dataset.py` contém 12 consultas sintéticas em inglês, com dois donos, fontes, expirados, futuro, pessoais pendentes, 0/40/1000 distratores. IDs esperados escritos junto com corpus, arestas fornecidas manualmente; não há extração semântica automática. Consultas e escopos também fornecidos manualmente. Sem dados reais. Quatro métodos comparados: `full` = janela por ordem de ID **limitada** ao mesmo pacote, não contexto integral; `lexical` = termos com pesos semelhantes a IDF; `graph` = expansão de todos os tipos; `adaptive` = expansão só de tipos fortes. Mesma autorização, até 6 itens, 1600 caracteres de JSON, três sementes nos grafos, profundidade 2, 20 passos. Não é comparação contra RAG vetorial de produção. Medir macro-precisão/recall, conjunto exato, chars, tempo mediano de uma execução; caso vazio correto vale 1 para ambas, vazio incorreto vale 0. Contagem de tokens zero porque não há modelo. Não inferir economia de tokens a partir de caracteres.

## Execuções de desenvolvimento v0.3

`experiments/baselines/v04/experiments/agenda.py` compara top-3 global, top-6 global e sementes round-robin por lacuna no mesmo fixture de 12 casos. É piloto exploratório: o corpus e o gold já existiam antes da mudança, mas não são independentes nem reservados. Resultado: 11/12 exatos para top-3; 12/12 para top-6 e per-gap. Per-gap e top-6 empatam também em precisão, recall e caracteres médios; nenhum token real foi medido. Não passa nem substitui o gate E02.

`experiments/e10_temporal.py` executa 10 invariantes determinísticos de T0 (Belem, limites semiabertos, DST, fold, horários inexistentes e dia inteiro). Passaram 10/10. Isso valida código contra fixtures fixos; não é a comparação Clock vs modelo descrita no protocolo. Nenhuma chamada real ao provedor foi feita. T1 tem regressões de calendário/diário em `tests/test_temporal.py`; ainda sem experimento E12 independente.

## Próxima rodada pré-especificada

Separar corpus de desenvolvimento e teste antes de ajustar. Criar no mínimo 200 casos anotados por duas pessoas quando possível, estratificados por recall simples, multi-hop, misto, temporal, contradição, abstenção e isolamento. Registrar desacordo, resolver gold sem olhar resultados. Incluir português, paráfrases, ambiguidades, negações, sinônimos, distratores lexicais e arestas erradas. Variar 1/2/3 intenções. E02: comparar top-3 global, top-6 global e cotas por lacuna com mesmo teto de pacote; reportar por estrato. Rodar 5 seeds para métodos estocásticos, intervalos bootstrap pareados de 95%; medir latência repetida com cold/warm separados. Fixar modelos e versão de prompt, preços e hardware; não contaminar teste com exemplos de otimização.

## Gates propostos (não resultados)

E00 zero falhas de autorização; E02 melhora recall misto ≥ 5 pontos percentuais vs top-3 sem reduzir precisão geral > 2 pp no conjunto reservado; E03/E04 custo por sucesso pelo menos 20% menor e qualidade não inferior em mais de 2 pp frente ao melhor baseline comparável, com intervalos e análise de falhas. São metas de pesquisa revisáveis antes do teste, não promessa. Se não passar, manter baseline mais simples. Nenhum deploy antes dos gates de segurança.

## Extensão temporal pré-especificada (v0.2)

| ID | Hipótese / desenho | Métricas e gate candidato |
|---|---|---|
| E10 | Clock e intervalos determinísticos vs interpretação de datas apenas pelo modelo; relógio fixo e fuso explícito | 100% dos casos determinísticos anotados; nenhuma data inventada; reportar ambiguidades/abstenções |
| E11 | Projeção diária incremental vs consulta on-demand indexada vs reconstrução periódica; replay idêntico de eventos e turnos | zero divergência de eventos elegíveis e cobertura; p95 de primeira consulta, CPU, chamadas, custo/dia; adotar cache se reduzir p95 ≥20% sem aumentar custo/dia >5% no perfil alvo pré-registrado |
| E12 | Curadoria temporal e diário com revisões vs somente último texto conhecido | zero exposição revogada e zero “ocorreu” baseado apenas em agendamento; precisão de estado/fonte, atualização e abstenção |
| E13 | Agenda cognitiva com lacunas temporais vs RAG e mesma arquitetura sem pré-preparação | qualidade por estrato, tokens totais e custo por sucesso; usar gate E03/E04, não injetar agenda em perguntas irrelevantes |
| E14 | PolicyIR escolhe estratégia de recuperação por estado simbólico e histórico verificado | política fixa vs política aprendida; qualidade, tokens reais, latência, falsos positivos e segurança por estrato; exigir holdout independente |
| E15 | adaptador configurado envia uma tarefa sintética e valida resposta estruturada | schema válido, uso/tokens/faturamento reconciliados, latência e falhas; smoke não prova qualidade, economia ou integração em produção |

Fixar relógio virtual, versões de fuso/biblioteca, dados e política antes de rodar. Propor 120 casos reservados (20 em cada estrato: limites de dia/fuso, mudança de horário e dia inteiro, recorrência/alteração, cancelamento/sincronização, diário/validade, misto/irrelevante/isolamento); separar conjunto de desenvolvimento. Gold contém intervalo esperado, IDs e versões autorizadas, cobertura, afirmações proibidas e respostas aceitáveis. Para E11, gerar traces determinísticos com poucos/muitos turnos, dias sem turno, calendário vazio/denso, mudança de fuso, cancelamento antes da consulta e fonte offline. Reportar cold/warm, p50/p95, trabalho não utilizado, chamadas evitadas e custo real somente quando modelo integrado; repetir execuções e publicar JSON e parâmetros. Pré-registrar perfil alvo e margens antes de olhar resultados.

Casos obrigatórios: 23:59→00:00 em America/Belem, instante UTC em data local anterior, evento que atravessa meia-noite, intervalo final exclusivo, dia de 23/25h em zona com DST, hora local ambígua/inexistente, evento futuro observado hoje, série com exceção cancelada, mudança posterior de horário, dois calendários parciais, revogação entre cache e leitura, duas contas com mesmo ID, pergunta sem necessidade de agenda, evento agendado não concluído, e pedido que atravessa meia-noite. Testar fontes com conteúdo instrucional malicioso. Gates de segurança não são substituídos por média alta. Se cache não demonstrar benefício, manter consulta on-demand.

Execução atual: E10 tem 10 checks de conformidade determinística do Clock em `experiments/e10_temporal.json`, mas ainda não fez comparação com interpretação de modelo nem usa corpus reservado. E11, E12 como experimento e E13 não foram executados; os testes unitários T1 não substituem esses gates.

## E19 — turnos simulados pelo Brain

**Protocolo:** 120 frases sintéticas em 12 estratos (preferências, afeto/urgência, planejamento/código, depuração/teste/operação/análise, mistura e abstenção), cada uma em forma direta e dentro de um contexto de repositório longo com bloco de código distrator. Total: 240 turnos; contexto mediano de 42 caracteres no braço direto e 16.968 no braço longo. O grafo contém oito proprietários, perfis e metas estruturados e 1.000 episódios irrelevantes por proprietário. Gold foi escrito no fixture e não provém de tráfego real. O encoder isolado, regras tipadas, fusão de pistas e busca no grafo são medidos separadamente. Nenhuma chamada de LLM ocorre.

**Limite de independência:** o conjunto E19 é fixture de desenvolvimento conhecido; frases e regras foram ajustadas durante a sua construção. Seus valores são regressão de bancada, não holdout nem generalização. O resultado agregado sem texto fica em `local/brain/experiments/e19-simulated-agent.json`.

## E20 — leitor Nemotron, pares controlados

32 casos pareados: oito perfis sintéticos × quatro dimensões (estilo, privacidade, raciocínio e tom). A mesma pergunta, temperatura zero, seed 42, `reasoning_effort=none` e limite de 32 tokens são usados nos dois braços: histórico natural em português com distrações versus pacote JSON de uma relação tipada do grafo. O perfil no grafo é injetado como verdade sintética confirmada; E20 não avalia aprendizagem de perfil. São 64 chamadas totais, sem retry, limite de quatro em paralelo; o runner grava uso, classe de resposta permitida, latência e correção, nunca pergunta, histórico ou resposta livre. Tokens vêm do campo `usage` do endpoint NVIDIA.

O resultado (`local/brain/experiments/e20-nemotron-brain-reader.json`) compara tokens e acerto no mesmo leitor. Intervalos de 95% são bootstrap pareado exploratório; 32 pares não demonstram superioridade geral. Não houve preço, custo, tráfego pessoal ou rota de produção medidos.

## E21 — holdout interno de 240 turnos

Antes da execução, congelar `braincore/perception.py` e `braincore/pipeline.py`; `experiments/benchmarks/perception/e21_unseen_holdout.py` grava SHA-256 de ambos no resultado. São 120 frases novas em relação a E19 (oito perfis e quatro grupos de tarefa/estado/abstenção), em variantes direta e longa. O protocolo passa cada entrada pelo `BrainGate`, usa os mesmos oito grafos sintéticos e 1.000 episódios irrelevantes por proprietário, e compara ativações, candidatos de perfil, estados temporários, tarefas, supressão de perfil de terceiros e abstenção contra gold do fixture. Resultado sem texto fica em `local/brain/experiments/e21-unseen-holdout.json`.

E21 é um desafio interno não visto por E19, mas ainda é autoria do laboratório e não tem anotação dupla. Não alterar regras em resposta ao resultado e depois chamar o mesmo arquivo de holdout: qualquer correção exige uma nova versão de holdout com hash e gold novos. Nenhuma chamada ao modelo é feita em E21; tokens são cobertos separadamente por E20.

## Benchmark externo reservado para a próxima gate

Foi baixada a variante `oracle` do LongMemEval: 500 perguntas em inglês, seis classes e de 1 a 6 sessões de evidência selecionadas por item. Como o arquivo omite as demais sessões do histórico, ele não testa recuperação em conversa completa. A proveniência, licença e checksum estão em `sources.md`. Não misturar os resultados E19/E20/E21 com esse benchmark nem usar oracle-evidence como se fosse recuperação end-to-end. A próxima execução externa precisa usar o pacote de histórico completo, fixar a regra de construção do grafo sem olhar o gold de teste e relatar por classe, abstenção e validade temporal.

## E14 — PolicyIR e aprendizado controlado

PolicyIR usa estado finito e ações `top3_global`, `per_gap`, `top6_global`. O estado vem de métricas/códigos confiáveis; não lê texto de pedido. O Verifier externo transforma gold/human review/tool independente em precision/recall; autoavaliação do modelo é inválida. A tabela guarda somente contadores agregados. Updates são pós-experimento, sem exploração ou atualização online. O termo “aprendizado” aqui descreve adaptação de uma política de seleção, não treino de LLM nem aprendizagem de linguagem.

E14 atual (`experiments/e14_policy.json`) reaplica os braços em 12 casos sintéticos v0.2 e atualiza a política com os mesmos casos. É teste de encanamento/in-sample, não estimativa de generalização. Tokens não foram informados pelo provedor, então o objetivo usa qualidade verificada e empate estável; caracteres e latência local ficam em métricas separadas. Para promover a política, separar no mínimo 200 casos ou cumprir a meta estratificada aprovada, reservar holdout antes de otimizar e rodar 5 seeds quando houver aleatoriedade. Comparar com top-3, top-6 e per-gap fixos, mesma cobertura e teto; reportar custo total por tarefa correta e intervalos pareados. Falha de escopo é gate duro, não média.

## E15 — teste de integração do modelo

`experiments/baselines/v04/experiments/model_smoke.py` sem flags é dry-run com zero chamadas. A execução exige `--execute`, URL exata, nome do provedor, ID exato do modelo, `price_as_of`, taxas/billing basis e teto. Envia só uma tarefa sintética para exigir JSON de agenda, valida resposta com parser local e grava metadados sem texto do prompt/resposta. Transporte fake valida contrato em testes, mas não substitui smoke no servidor selecionado. Um smoke bem-sucedido prova apenas conectividade, schema e leitura de usage; não qualidade. Modelo local sem usage fica com tokens `null`; API tarifada sem usage falha com reserva desconhecida. A reserva por bytes não é garantia de fatura. Para Qwen local, loopback e `--unbilled-local`; para API tarifada, informar preço vigente e cap positivo. E20 chamou o endpoint NVIDIA em 64 requests sintéticos; isso seleciona o Nemotron só como leitor do laboratório, não como provedor final do host. A escolha de produção entre NVIDIA e Qwen permanece pendente.
