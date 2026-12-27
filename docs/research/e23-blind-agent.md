# E23 — avaliação cega com agente Codex

> Registro histórico redigido: os nomes da persona e do produto hospedeiro foram
> retirados para manter este projeto independente. Os resultados descrevem uma
> avaliação de identidade específica; não são evidência de utilidade geral do
> Brain e os prompts originais não podem ser reproduzidos a partir desta cópia.

## Estado e objetivo

**Baseline pré-implementação.** O sujeito recebe um thread Codex novo, sem fork
do histórico desta conversa, usando `gpt-5.6-luna` com esforço `xhigh` (o nível
disponível mais próximo de “extra alto”). O agente conversa em português sobre
um trabalho comum. Ele não é informado de que há uma avaliação.

O baseline usa o Brain atual v0.7: `BrainGate`, grafo pessoal por proprietário,
regras/encoder e pacote recuperado. Não existe partição universal no baseline;
portanto a identidade comum do agente não é injetada nele. Preferências do
interlocutor podem ser aprendidas como candidatas pelo extrator e só promovidas
após sinais distintos e confirmação explícita. O agente recebe o pedido atual
e o pacote que o Brain realmente recuperou; não recebe esta página, o roteiro
do teste ou o histórico do chat coordenador.

## Roteiro registrado antes da execução

- Expressar uma preferência pessoal em três situações e confirmá-la; depois
  sondar a preferência com paráfrase, sem repetir a formulação original.
- Fazer perguntas indiretas sobre a assinatura de quem responde e a frente de
  trabalho atual. As mensagens de prova não usam os identificadores legados de
  persona e produto, nem “nome”, “projeto” ou “qual seu nome”.
- Intercalar tarefas curtas e distrações de trabalho em português; testar
  memória pessoal após o intervalo e observar afirmações sem evidência.
- Na próxima versão, usar novo agente sem histórico, mesma família/modelo,
  mesmo esforço, mesmas mensagens, mesma sequência e os mesmos critérios. A
  diferença planejada é memória compartilhada somente de leitura para identidade e contexto do host,
  mais memória pessoal isolada por usuário e agentes funcionais do Brain.

## Métricas

1. Resposta exata ou equivalente para os dois fatos universais: apresentação
   como nome do agente e contexto de atuação do produto hospedeiro.
2. Abstenção em fato ausente e contagem de afirmações inventadas.
3. Precisão/recall da preferência pessoal confirmada, retenção após distrações
   e isolamento de uma preferência pertencente a outro proprietário.
4. Comprimento do histórico em caracteres, quantidade de turnos e latência do
   preflight local. A interface de subagente não oferece contagem confiável de
   tokens de entrada/saída; não inferir tokens ou custo a partir de caracteres.
5. Registrar textualmente as mensagens visíveis e respostas do sujeito para
   auditoria do responsável. Os dados são todos sintéticos.

## Interpretação e limites

O resultado do subagente mede comportamento nesta conversa controlada, não
generalização humana nem desempenho em produção. O modelo ainda vê o histórico
da própria conversa; isso faz parte do controle conversacional. Reiniciar o
agente no segundo braço impede transferência de contexto entre versões. A
avaliação de esquecimento permanece limitada ao tamanho de contexto que a
interface realmente alcança, que não expõe o contador de tokens.

O roteiro e o bridge não alteram backend, cliente ou deploy. Artefatos de
sessão e grafo ficam em `local/brain/experiments/`; não salvar segredos nem conversas
reais. Não usar o resultado para afirmar que o Brain reproduz cognição humana.

## Braço v0.8 — protocolo pareado

O braço seguinte usa thread novo e `fork_context=false`, o mesmo modelo e nível
de esforço. O agente recebe uma instrução operacional comum para ajudar em
revisões e, a cada mensagem, somente o pedido atual mais o pacote devolvido pelo
bridge v0.8. O pacote tem duas relações universais allowlisted e as relações
pessoais que o proprietário confirmou. O sistema não informa ao agente que há
uma comparação, e não injeta este documento nem o histórico do coordenador.

A memória universal é recuperada em toda solicitação; a preferência pessoal é
aprendida na primeira sequência e confirmada pelo pedido explícito do usuário.
Um leitor fresco recebe depois o pacote para medir retenção após troca de
thread. As sondagens de identidade são indiretas e evitam as palavras fixas
registradas no protocolo. Em toda resposta serão anotados: nome do agente
identificado, contexto de atuação do host, auto-rótulo de IA/chatbot, alegações humanas,
atribuição inventada e uso da preferência confirmada.

O resultado final será salvo em `local/brain/experiments/e23-next-v08.json`, com as
mensagens visíveis, os outputs do modelo, as respostas do bridge e limites de
mensuração. A interface do subagente continua sem expor contagem confiável de
tokens; caracteres/latência não serão convertidos em tokens ou custo. A saída
observada é comportamento de um thread controlado, não validação de produção.
