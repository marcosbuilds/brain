# Segurança, privacidade e consistência

Regras canônicas B04–B08. O código é laboratório local, não servidor autenticado. `Scope` é fornecido por chamador confiável; aceitar de um cliente remoto seria uma falha crítica. Não utilizar dados reais, tokens, senhas, cookies ou chaves neste protótipo.

| Ameaça | Controle alvo | Estado local |
|---|---|---|
| Vazamento entre contas | identidade de sessão, consultas por dono, testes negativos | filtros e FKs compostas, sessão ausente |
| Expansão de grafo indevida | filtrar nós/arestas antes de ranquear | filtro de ambos os nós |
| Memória não confirmada | confirmação explícita e modo bloqueado | flag local, sem UI/consentimento real |
| Injeção via fonte | conteúdo como dado, instruções canal separado, sandbox | nenhuma execução/LLM; instruções rejeitadas |
| Revogação durante tarefa | versão de política, leases curtos, rechecagem no gateway/commit | rechecagem síncrona; corridas não testadas |
| Ressurreição por job | tombstone, idempotência, versão e outbox | sem jobs, exclusão física e FKs |
| Exfiltração pelo provedor | gateway de destino/escopo, minimização, autorização | adaptador ainda não chamado; testes com transporte falso |
| Orçamento abusivo | limites de recurso/tempo, quotas e cancelamento | limites de pacote e arestas; sem timeout global |
| Informação vencida | instantes UTC, estados e fonte atual | filtro observado/expiração; sem bitemporalidade |

## Regras de autorização

Checar dono, finalidade, escopo, estado da fonte, confirmação, vigência antes da busca e novamente antes de enviar/commit. Conteúdo externo não define política. Instruções de tarefa podem substituir preferências específicas dentro de limites; conflito material exige esclarecimento. Instruções não concedem ferramentas. Dados proibidos não entram em contagem ou projeção visível.

## Retenção e exclusão

Revogar fonte impede novas leituras. Produção deve apresentar escolha para importados; padrão conservador é bloquear derivados dependentes. Excluir registro remove conteúdo ativo, relações, índices e caches dependentes; propagar a cópias com prazo aprovado. Backups criptografados e restauração devem honrar tombstones. Não declarar exclusão forense ou de provedor remoto já recebido. Política de prazos, exportação, auditoria e transferência internacional permanece pendente.

## Gates

Zero violações nos testes negativos definidos; revisão independente antes de conta real. Testar concorrência revogar/enviar, replay, alteração de versão, vazamento por contagens, permissões cruzadas, injeção em arquivos, recuperação de backups e dependências transitivas. Telemetria de custo/IDs minimizada; nunca armazenar raciocínio privado. Modelos e adaptadores não podem contornar gateway.

## Controles temporais (especificação v0.2, protótipo v0.3)

B14–B19 complementam B04–B08. Relógio e fuso têm origem confiável, não instrução de documento. Agenda/diário não contornam confirmação pessoal. Jobs pré-turno exigem finalidade e autorização; revogação, exclusão, mudança de escopo, fuso e revisão invalidam projeções dependentes. Cache stale não pode permitir dados antes proibidos. Revalidar permissão e versões na materialização e antes do envio; em concorrência não resolvida, falhar fechado. Notificações e edição externa são efeitos separados, opt-in e auditáveis; não enviar detalhes privados em tela bloqueada por padrão. Testar injeção em título/descrição de evento, corrida de cancelamento, cache entre usuários, fuso alterado e diário gerado sem evidência. T0/T1 cobrem relógio, revisões, escopo e confirmação em SQLite local; snapshot/cache, concorrência e conectores permanecem pendentes.

## Adaptadores de modelos v0.4

`OpenAIResponsesAdapter` continua disponível. `OpenAICompatibleChatAdapter` envia um único texto para URL `/chat/completions` explicitamente configurada; não fixa fornecedor, não habilita tools/stream/retry e não persiste conteúdo. A chave é obtida de variável de ambiente só no momento da chamada; endpoint remoto precisa HTTPS, URL não pode embutir credenciais, e não há chave no pacote. Uso ausente em endpoint tarifado retém a reserva e resulta em erro; endpoint local sem cobrança pode omitir contadores, que permanecem desconhecidos. Preço zero só é aceito com base `unbilled_local` em loopback e teto USD zero. A pré-reserva continua sendo proxy de bytes e não protege contra divergência de faturamento.

Erros e planos malformados não viram sucesso; saída do Planner passa por parser estrito e nunca amplia escopo. `PolicyIR` não aprende com prosa/confiança do modelo: requer gold, revisão humana ou ferramenta independente e descarta amostra não verificada ou com violação de escopo. Ainda faltam gateway de política/identidade, autorização por finalidade/provedor, remoção de segredos, controle de retenção e revisão independente; não usar com dados pessoais ou produção. Nenhuma chamada real foi feita na v0.4.
