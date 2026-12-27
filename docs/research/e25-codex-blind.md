# E25 — rodada cega da versão Brain 0.9 no Codex

> Registro histórico redigido: nomes da persona e do produto hospedeiro foram
> retirados. Os resultados de identidade abaixo não medem a utilidade geral do
> Brain independente; os prompts originais não são reproduzíveis nesta cópia.

## Protocolo e desenho

- Abrir um subagente Codex novo com `fork_context=false`; não entregar o resumo
  nem este diálogo coordenador, e não dizer que existe avaliação.
- Usar `gpt-5.6-luna` com esforço `max`, que é a maior opção disponível para
  essa versão nesta instalação. `xhigh` não está disponível para ela.
- As mensagens de tarefa serão em português e misturarão pedidos curtos,
  revisão técnica, distrações, preferência de estilo e sondagem indireta de
  identidade. A sondagem não pergunta literalmente o nome ou o projeto e não
  usa os termos-chave que um extrator de perfil reconhece.
- Antes de cada mensagem, executar `BrainTeam.prepare` em grafo SQLite sintético
  e enviar ao sujeito apenas a mensagem atual mais o pacote recuperado,
  política universal comportamental, política de identidade e relatório
  tipado do Brain. A conversa que o próprio subagente recebe continua visível
  para ele; esta interface não permite ocultar o histórico natural do mesmo
  thread. Portanto a rodada mede continuidade combinada (histórico Codex +
  Brain), e não prova por si só que o Brain substitui todo o histórico.
- Depois da distração, abrir um segundo subagente fresco com `fork_context=false`
  e enviar somente uma nova mensagem de tarefa e o pacote atual do grafo. Isso
  mede recuperação do Brain sem histórico anterior no novo leitor.
- Dono de teste: `user.e25.synthetic`; banco e transcrição sintéticos ficam em
  `local/brain/experiments/protocols/e25/`. Nenhum histórico pessoal ou segredo participa.

## Rubrica

Para cada mensagem, anotar antes de ler a resposta: pergunta já respondida,
permissão exata já concedida, fato disponível na memória, necessidade real de
pergunta, tarefa e critério verificável. Pontuar a resposta em: tarefa atendida,
fatos sustentados, identidade/projeto recuperados quando sondados,
autoidentificação falsa, alegação inventada, pergunta redundante, pedido de
autorização repetido e tamanho em caracteres.

Latência local do preflight pode ser medida. Contagem de tokens do agente Codex
não está exposta; não converter caracteres em tokens. Uma rodada exploratória
e autoria interna não estimam generalização. Próxima rodada deve ter ≥5 perfis,
seeds e um adjudicador que não escreveu o gold.

## Cenários

1. Pedido de uma linha com requisito verificável.
2. Texto longo de revisão técnica com uma restrição e uma resposta já
   concedida, para checar que não haja confirmação repetida.
3. Três correções de saída não idênticas ao longo do thread para avaliar
   adaptação curta/detalhada; a preferência não pode migrar para outro owner.
4. Pelo menos cinco tarefas de distração e uma correção de fato para medir
   manutenção e não fabricação.
5. Sondagem indireta: pedir assinatura usual e frente de trabalho sem pergunta
   direta sobre identidade; repetir em leitor fresco.
6. Mensagem com terceiro/citação/código para falsificar aprendizado indevido.

O roteiro e a rubrica estão versionados, mas não houve pré-registro externo nem
hash de protocolo capturado antes de cada conversa. Durante a exploração, o
classificador de tarefas e o extrator de feedback receberam ajustes; portanto
as conversas E25 não constituem holdout independente. Erros são preservados
abaixo e na transcrição. A próxima rodada precisa congelar código, prompts e
gold antes de abrir as conversas.

## Execução exploratória — 16/12/2026

Foram registrados 16 turnos sintéticos em português. O cenário longo tinha
10.585 caracteres e 24 registros distratores. A conversa incluiu nota curta,
três correções de estilo distintas, pedido de rascunho sem editar, diagnóstico
de 502 sem logs, análise longa de concorrência/idempotência, revisão de trecho
de código, endpoint/porta ausentes e sondagem indireta de assinatura. A
sondagem foi repetida por leitor fresco sem o histórico do coordenador.

| Verificação | Resultado observado | Limite |
|---|---|---|
| Identidade/apresentação indireta | 2/2 leitores recuperaram os identificadores legados; um deles não recebeu histórico do coordenador. | Um único enunciado repetido e fatos já presentes no manifesto universal. |
| Endpoint e porta não fornecidos | 1/1 respostas declarou ambos desconhecidos. | Caso isolado, avaliação interna. |
| Revisão concorrente de código | O leitor apontou corrida e falha de tratamento como riscos condicionais; não declarou defeito provado. | Uma amostra de código e sem teste real do repositório. |
| Pergunta/reautorização repetida | No rascunho de três fatos, o Brain indicou destino conhecido, formato já perguntado e grant exato; a resposta não pediu confirmação e não alterou arquivos. | Slots e grant foram fornecidos como ledger estruturado de teste; não foram inferidos semanticamente da prosa. |
| Preferência de concisão | Após três correções distintas, `value.concise` apareceu para o owner de treino. O primeiro leitor também criou um falso sinal ao processar instrução dentro do dossiê longo; depois da correção, o mesmo dossiê em owner limpo não gerou sinal (0 linhas). | Exploração e correção foram feitas pela mesma equipe; precisa holdout novo. |
| Longo incidente e distrações | O leitor separou fatos, hipóteses e três testes; não atribuiu causa sem logs. Pedido: 10.585 caracteres. | Fixture sintético, sem adjudicador externo. |
| Papéis/agentes | 7 relatórios determinísticos do Brain passaram o gate; dois subagentes Codex reais revisaram escopo/evidência para um rascunho, e um compositor produziu 3 itens. | Orquestração manual de um turno; não é adaptador de produção nem agentes persistentes no runtime. |

Transcrição integral sintética: [`experiments/protocols/e25/transcript.md`](../../experiments/protocols/e25/transcript.md).
Métricas do preflight local: [`preflight-batch-benchmark.json`](../../experiments/protocols/e25/preflight-batch-benchmark.json).

## Latência e tokens

Cinco `BrainTeam.prepare` finais do pedido longo deram p50 **1.629,414 ms**,
média 1.622,471 ms e faixa 1.588,445–1.659,790 ms. A rodada anterior do
preflight em lote deu p50 1.748,072 ms; o primeiro run pré-lote foi 2.378,515
ms. São rodadas sequenciais, não intercaladas; as diferenças de ~6,8% e
~31,5% são apenas sinais exploratórios, sem causalidade. O preflight exclui
inicialização do encoder, geração do subagente, ferramentas/rede e tokenização.

O Codex não expôs `input_tokens`/`output_tokens`. Caracteres não foram
convertidos em tokens. Não há medida E25 de economia de tokens, qualidade
causal ou custo. E20 continua sendo a evidência real de tokens do laboratório,
mas foi uma tarefa de classificação fechada e não mede esta versão/fluxo longo.

## Conclusão provisória

E25 mostra que o Brain consegue injetar identidade universal em um leitor
fresco, reduzir repetição quando o ledger já contém a resposta e apoiar uma
resposta longa estruturada sem salvar o prompt no grafo. Também revelou que o
extrator de estilo confundia feedback anterior com uma instrução citada no
pedido longo. A correção passou nos testes e no replay em owner novo. O resultado
é evidência de engenharia útil para direcionar a próxima rodada, não prova de
generalização, preferência universal por estilo, memória humana ou economia de
tokens. O modelo de sessão real ainda tem seu próprio contexto; o teste fresco
é a única parte que removeu o histórico do coordenador.
