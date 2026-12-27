# Revisão de arquitetura cognitiva — 2026-12-15

## Decisão de engenharia

O Brain deve ser um substrato de representação, memória e controle, não um
segundo modelo conversacional. A linguagem natural é inevitável na borda: uma
entrada aberta precisa ser convertida em alguma representação antes que um
sistema não linguístico consiga associá-la. A escolha é fazer essa conversão
uma vez, em um encoder pequeno e não-gerador, e manter o Brain interno em
vetores, engramas, relações, tempo, escopos e estados verificáveis.

```text
entrada natural
    -> percepção/encoder local
    -> padrão esparso + entidades/eventos/tempo candidatos
    -> separação de episódio
    -> completion associativa + grafo + coerência
    -> pacote mínimo de evidências
    -> modelo principal responde
```

O encoder não é uma autoridade de verdade. Um embedding parecido gera uma
pista, não uma lembrança confirmada. O Brain precisa manter origem, versão,
proprietário, finalidade, validade e estado de confirmação; o modelo só recebe
o pacote depois dessas verificações.

## Base científica adotada

- A teoria de indexação hipocampal descreve uma pista parcial ativando um índice
  que reativa padrões distribuídos associados ao episódio. Isso inspira
  `pattern_completion`, mas não prova que nosso software seja um hipocampo.
  [Teyler & Rudy, PubMed](https://pubmed.ncbi.nlm.nih.gov/17696170/)
- Complementary Learning Systems separa aprendizagem rápida, esparsa e
  específica de episódios de aprendizagem lenta, distribuída e generalizante.
  Isso inspira memória episódica rápida + consolidação semântica lenta.
  [O'Reilly & Norman, PubMed](https://pubmed.ncbi.nlm.nih.gov/12475710/)
- Revisões recentes tratam pattern separation/completion como mecanismos
  relacionados a recuperação por pistas parciais e redes atratoras.
  [Frontiers in Systems Neuroscience](https://www.frontiersin.org/journals/systems-neuroscience/articles/10.3389/fnsys.2013.00074/full)
- Vector Symbolic Architectures/Hyperdimensional Computing oferecem binding,
  bundling e memória associativa de alta dimensionalidade, úteis para manter
  estrutura sem gerar prosa a cada passo.
  [Survey Part I](https://arxiv.org/abs/2111.06077),
  [Survey Part II](https://arxiv.org/abs/2112.15424)
- LongMemEval e MemoryAgentBench mostram que memória deve ser avaliada por
  recuperação, atualização temporal, entendimento multi-sessão e abstinência,
  não apenas por uma resposta bonita.
  [LongMemEval](https://arxiv.org/abs/2410.10813),
  [MemoryAgentBench](https://arxiv.org/abs/2507.05257)
- Memorilla é uma linha próxima à ideia de entregar memória compactada ao
  modelo em quantidade fixa de tokens; é uma referência de comparação, não uma
  decisão de implementação do produto hospedeiro (identificador redigido).
  [Memorilla](https://arxiv.org/abs/2610.21375)

## O que foi implementado agora

- `experiments/baselines/v04/brain/associative.py`: encoder local não-gerador, recuperação híbrida,
  pattern separation, pattern completion, coerência e `CognitivePacket`.
- `experiments/baselines/v04/experiments/e16_associative_memory.py`: comparação lexical versus
  encoder híbrido.
- `experiments/baselines/v04/experiments/e17_token_economy.py`: comparação pareada de tokens entre
  histórico completo e pacote Brain no mesmo modelo leitor.
- O resultado de E17 não salva prompts, respostas ou dados pessoais.

## Atualização v0.6 — o Brain é um grafo, não um arquivo de conversa

O novo caminho de memória está em `braincore/graph.py`. Persistem-se linhas
estruturadas em SQLite: nós opacos tipados e relações `subject-predicate-object`
com confiança, proprietário, estado, tempo e referência de evidência. Os
índices são por proprietário, sujeito/objeto, estado e tempo. A consulta começa
em poucos nós ativados, filtra as relações permitidas, limita saltos e arestas
no SQL e emite triplas JSON. Não armazena transcrições nem frases de memória.

Exemplo conceitual:

```text
user.u17 --prefers--> style.concise
user.u17 --requires--> privacy.local_only
user.u17 --has_goal--> project.orbit.release
user.u17 --in_state--> affect.frustrated  [valid_until=...]
```

`evidence_ref` aponta para a origem mantida fora do grafo; a camada autorizada
resolve essa origem se precisar justificar ou rever a memória. Os IDs e o
predicado são o payload do leitor. Descrições curtas da ontologia ficam no
código do perceiver para mapear linguagem a nós; não são transcrições nem se
acumulam por pessoa.

E16 permanece como baseline comparativa e ainda usa engramas em texto com
embedding. O caminho novo não está conectado ao chat e sua extração de fatos
de mensagens livres ainda recebe fixtures estruturados. Portanto já temos um
substrato gráfico dedicado demonstrável, mas ainda não a conversão end-to-end
de toda conversa em conhecimento estruturado.

### Funções inspiradas, não três órgãos artificiais

A divisão pedida será modelada como comportamentos que cooperam sobre o mesmo
grafo:

- prioridade e proteção: privacidade, restrições, risco e urgência;
- afeto: sinal emocional do turno atual, curto e temporal, separado de tom
  preferido estável;
- razão executiva: metas, tarefas, dependências, evidências, tempo e planos.

O modelo do “cérebro triuno” como camadas reptiliana, límbica e neocortical
separadas é considerado ultrapassado por pesquisadores de evolução neural.
Além disso, emoção e cognição são descritas como processos distribuídos em
redes sobrepostas e dinâmicas, não módulos estanques. Usaremos os três nomes
somente como metáforas para classes funcionais, sem alegação anatômica.
[Cesario et al., 2020](https://journals.sagepub.com/doi/10.1177/0963721420917687),
[Pessoa, 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC6003711/)

O perfil de uma pessoa é uma rede própria de preferências de interação, metas
e limites, não um diagnóstico de personalidade. Sinais repetidos permanecem
candidatos e contam apenas evidências de sessões distintas; só uma confirmação
explícita os torna uma preferência ativa. Estado afetivo atual expira e não
vira traço estável. No E18, cinco sinais de sessões distintas produzem uma
proposta; antes da confirmação o leitor continua vendo `detailed`, e depois da
confirmação explícita e correção temporal passa a ver `concise`.

### E18 — prompts variados e histórico crescente

O benchmark local usa 8 usuários sintéticos com combinações distintas de
concisão, privacidade, profundidade de raciocínio e tom. Traz consultas de 11
a 338 caracteres, além de exploração/planejamento, escrita de código, depuração,
testes, operação de software e análise. Essas famílias seguem a taxonomia
agregada publicada por Anthropic para Claude Code, não transcrições copiadas:
em cerca de 400 mil sessões, 56% foram escrita/correção/teste, 17% operação,
14% planejamento/exploração e 13% análise/prosa; o usuário tomou a maioria das
decisões de planejamento e o agente da execução. O resultado é específico
àquela amostra de sessões e ao classificador dos pesquisadores.
[Anthropic, Claude Code usage](https://www.anthropic.com/research/claude-code-expertise)

O teste acrescenta até 5.000 episódios distratores por usuário. Foram medidos
separadamente precisão/recall de conceito, precisão/recall de fatos, latência
p50/p95, arestas examinadas, tamanho da estrutura, correção de preferência e
expiração do afeto. O histórico continua sendo grafo; nenhum diálogo é escrito
em Markdown ou no JSON de resultado. Ver E18 em `docs/research/results.md` e
`local/brain/experiments/e18-structured-graph.json`.

Esses perfis e consultas são fixtures sintéticos, não participantes reais.
O modelo leitor não foi chamado no E18; caracteres do pacote não são contagem
de tokens. O E17 anterior é a única comparação com tokens reais do Nemotron e
tem apenas nove perguntas textuais sintéticas.

## Falsificadores obrigatórios da próxima rodada

1. Criar holdout independente por usuários e temas, com anotação humana dupla.
2. Usar paráfrases, mensagens ambíguas, conflitos, revogações e datas futuras.
3. Testar atualizações de preferência com retração e consulta histórica.
4. Medir abstenção, fuga entre donos e falsos fatos, além do recall.
5. Fazer um piloto de extração de relações de conversas, comparar candidatos
   automáticos com rótulos humanos e manter o fluxo opt-in.
6. Repetir E17/E18 com pelo menos 200 perguntas e intervalos pareados,
   contando tokens reais, latência e custo de percepção/ingestão separadamente.

Um ganho de tokens só será promovido se a qualidade não cair e se o resultado
persistir fora do fixture atual. Reduzir tokens recuperando a memória errada é
falha, não otimização.
