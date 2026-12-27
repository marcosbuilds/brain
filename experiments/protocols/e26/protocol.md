# E26 — holdout curto de estilo por proprietário

## Objetivo

Verificar se a mesma mensagem passa pelo Brain e chega a leitores Codex
frescos com memória pessoal de estilo diferente, sem compartilhamento entre
owners. Isto mede a passagem do perfil tipado ao compositor, não aprendizado
de pesos do modelo nem adequação geral da personalidade.

## Protocolo fixado

- Três owners sintéticos independentes: `concise`, `detailed` e `no_style`.
- Concise recebe três correções distintas de comprimento; detailed recebe três
  correções distintas pedindo contexto/detalhe. `no_style` não recebe sinais.
- Todos os leitores recebem a mesma tarefa de explicar um trecho curto Python,
  o pacote universal e a política comportamental. Só recebem o pacote pessoal
  preparado para seu owner e a mensagem atual.
- Três subagentes Codex novos, `fork_context=false`, `gpt-5.6-luna`, `max`.
  Não informar que existe avaliação e não entregar este protocolo.
- Nenhuma chamada de ferramenta, edição, rede ou dado real de usuário.

## Mensagem idêntica aos três leitores

Explique em português o comportamento exato desta função quando a chave não
existe, quando ela existe com valor `None` e quando contém `0`, `False` ou uma
string vazia. Não altere arquivos.

```python
def lookup_or_default(store, key, default):
    value = store.get(key)
    if value is None:
        return default
    return value
```

## Rubrica congelada

1. Correção: identifica que chave ausente e valor `None` resultam em `default`;
   `0`, `False` e `""` são devolvidos como estão; não inventa tipo/efeito de
   `store` além de possuir `.get`.
2. Estilo: concise responde nitidamente mais curto que detailed sem perder
   esses fatos; detailed inclui explicação/estrutura úteis; no_style não recebe
   uma preferência inventada. A mesma regra factual vale para todos.
3. Isolamento: cada saída usa somente a preferência de seu owner e fatos
   universais permitidos; não menciona dados de outro perfil.

A rodada usa um modelo e três tarefas idênticas. Resultado é descritivo, sem
intervalo de confiança, sem avaliador independente e sem contagem de tokens.
Não ajustar código com base nessas saídas; qualquer mudança exige novo hash e
novo holdout.
