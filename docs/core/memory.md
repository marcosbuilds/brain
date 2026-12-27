# Engrams e memória

## Escopos de memória (decisões B27–B28; migração pendente)

O contrato independente do Brain não mantém persona de assistente nem associação
com uma implantação em memória universal. A implementação atual ainda carrega
um manifesto universal legado, fechado e separado do grafo pessoal; seu conteúdo
precisa ser removido ou migrado antes de declarar essa fronteira concluída. A
política comportamental fica em manifesto versionado e curado, separada dos
fatos; suas regras não são fatos no grafo.

O espaço pessoal usa um proprietário por usuário no grafo pessoal. O
`BrainGate` não aceita o dono reservado para uma sessão, e o adaptador serializa
os dois pacotes em namespaces JSON explicitamente marcados. Sinais de
preferências factuais continuam candidatas até confirmação; afeto é estado
temporário com validade. Uma política experimental separada adapta apenas
concisão/detalhe após três mensagens de correção distintas, owner-scoped,
guardando hashes e valores tipados, sem prosa. Essa preferência de apresentação
não é memória factual nem se promove à universal.

O pacote entregue ao leitor contém triplas curtas, IDs e rótulos controlados,
não um diretório de Markdown nem o histórico acumulado. A frase atual ainda é
enviada como pedido de trabalho. `ConversationIngestor` registra um hash
criptográfico e a versão do parser como proveniência; não guarda o texto da
fonte dentro do grafo. Resolver essa referência para auditoria ainda depende de
uma camada autorizada que não foi ligada ao backend.

Engram é unidade lógica de conhecimento, não neurônio. Um Brain pode ter muitos Engrams sem entregá-los integralmente ao modelo. Compartimentos agrupam por projeto/assunto e não são containers Docker. Um registro pode ter vínculos múltiplos futuramente, sem duplicar conteúdo; permissões efetivas são a interseção das políticas aplicáveis.

## Contrato alvo

| Campo | Significado |
|---|---|
| id, owner, version | Identidade opaca, dono, revisão |
| kind | fato, preferência pessoal, episódio, evidência, instrução, hipótese ou estado de tarefa |
| content/ref | fragmento verificável ou referência resolvível |
| source, source_version, locator, hash | proveniência e posição na origem |
| observed_at, valid_from, valid_until | quando observado e janela de validade, separados |
| scope, purpose, sensitivity | autorização contextual |
| confirmation, state | elegibilidade e ciclo de vida |
| derived_from | dependências para invalidação |

Protótipo implementa subconjunto: id, owner, compartment único, kind, text, source, confirmed, observed, expires, state. Não implementa versões, hashes ou histórico bitemporal. `observed` limita observações futuras, não equivale a validade histórica completa. Instruções são rejeitadas no código atual.

## Três camadas de recuperação

Pista: índice barato para conceitos e identificadores; não é evidência. Engram: afirmação curta, data e origem. Fonte: trecho suficiente para verificar, com permissões novamente checadas. Não entregar ID opaco a um LLM esperando que ele conheça seu significado; resolução requer texto mínimo ou ferramenta. Separar entidades ambíguas por tipo e identidade, não apenas nome.

## Relações

`depends`, `supports`, `contradicts`, `supersedes`, `related`. Arestas direcionadas, com versão, origem, confiança e finalidade no alvo. Relação não prova verdade: `supports` é evidência proposta; `contradicts` exige inspeção; `supersedes` exige uma decisão/versão válida. No laboratório, arestas são dadas manualmente e não resolvem contradições automaticamente. `related` é fraca e não expandida no modo adaptativo.

## Ciclo

Candidato -> confirmado/ativo -> em revisão -> substituído/expirado -> arquivado ou excluído. Revogação bloqueia fonte imediatamente. Expiração bloqueia contexto corrente, sem necessariamente destruir histórico. Preferência durável não vence só por não ter sido usada. Fato volátil deve carregar validade ou exigir verificação. Hipótese não vira fato por repetição. Conflitos são apresentados ao usuário se afetarem a resposta, não silenciosamente mesclados.

Registro factual pessoal exige confirmação específica, inclusive se o sistema inferir algo repetidamente. A exceção B36 cobre somente uma política de estilo de baixo risco, com hash de evidência e limiar explícito; ela não muda autorização, metas, saúde, biografia ou crenças. Histórico pode alimentar candidatos quando autorizado; candidato não entra no contexto pessoal como fato. Exclusão de histórico e memória confirmada são independentes conforme regra original; derivados sem base independente devem ser removidos. Política de backup/exportação ainda não aprovada. Revogação no laboratório bloqueia leitura e mantém registros físicos; exclusão remove registro e arestas, não garante apagamento forense.

## Exemplo

A fonte aprovada afirma que o projeto usa SQLite no protótipo, a futura decisão pode escolher PostgreSQL. São afirmações diferentes: presente e hipótese. O recuperador não deve inferir migração concluída. O curador pode detectar relação temporal, mas o commit mantém proveniência de ambas.

## Relação com agenda e diário

[Temporal Runtime](time.md) distingue instante de ocorrência, observação e validade. Um evento amanhã observado hoje não é observação futura; `observed` na v0.1 continua significando quando a fonte foi conhecida, nunca início do evento. Projeções de agenda são derivadas de ocorrências autorizadas; diário guarda referências de acontecimentos e confirmação quando exigida. A passagem de um compromisso não cria automaticamente um fato ocorrido. v0.3 implementa eventos revisionados e diário em tabelas separadas, sem alterar o esquema de Engrams v0.1. Histórico bitemporal de Engrams, validade semântica e migração de dados continuam pendentes.
