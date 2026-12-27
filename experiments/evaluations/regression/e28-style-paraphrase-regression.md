# E28 — regressão de feedback de estilo por paráfrases

## Pergunta

As seis formas linguísticas que falharam no primeiro preflight E27 agora são
reconhecidas como correções de estilo? O aprendizado continua owner-scoped e
exige três interações distintas?

## Método

Teste determinístico local de `RuleCueExtractor` + `StyleMemory`. Não chama
modelo nem rede. Os casos foram escritos pela equipe a partir da falha de
preflight E27; portanto são regressão de desenvolvimento, não holdout
independente.

| Perfil sintético | Correções dadas ao parser |
|---|---|
| Conciso | “A resposta ficou longa demais; resuma a próxima.” / “Você explicou com detalhes demais; vá ao ponto.” / “A resposta anterior se alongou; prefiro só o essencial.” |
| Detalhado | “A resposta ficou curta e faltou explicar o motivo.” / “Pode desenvolver melhor os exemplos nas próximas respostas?” / “Faltou contexto e os passos da explicação anterior.” |

## Resultado

| Verificação | Resultado |
|---|---:|
| Paráfrases classificadas no valor esperado | 6/6 |
| Perfis aprendidos após 3 mensagens distintas | 2/2 |
| Preferência disponível antes da terceira mensagem | 0/4 verificações |
| Vazamento entre owners | 0 |
| Testes focados de comportamento/estilo | 8/8 passaram |
| Tokens de modelo | 0 |

O primeiro preflight E27 foi preservado em
[`e27/preflight-attempt-1.json`](../../protocols/e27/preflight-attempt-1.json); o E27 final
continua congelado com o código anterior à correção. Esta regressão comprova
apenas cobertura para as seis formulações listadas e isolamento no teste em
memória. Não mede sinal passivo de uso, conversa real, falsos positivos em
corpus aberto nem efeito sobre respostas de leitores.

O código atual prioriza um sinal de correção do turno sobre um rótulo pessoal
duplicado dentro da mesma frase. Se a mensagem contiver sinais de correção e
preferências conflitantes, é necessário ampliar os casos de ambiguidade antes
de promover novas regras.

## Fingerprints do teste

- `braincore/perception.py`: `a14987e789cb8c3b72b83479edcc99204c27e4f98e1e4826b7bcad4cd6004dd3`
- `tests/test_behavior_style.py`: `4e5ce1ef6713a73166e3f5d8da7324e7d53373ec822840ad59a50ed6929147eb`
