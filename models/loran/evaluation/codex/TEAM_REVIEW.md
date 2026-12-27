# Proveniência da revisão do desenho

> Esta revisão inspecionou um checkpoint e dataset sintéticos. Serve como
> diagnóstico técnico do experimento, não como evidência de qualidade prática
> nem promoção de versão do Loran.

Modelo solicitado para as três sessões: `gpt-6-luna`, esforço `max`.
Autorização: pedido explícito do usuário para pesquisa, especialização e crítica
com um time. As sessões iniciaram sem histórico compartilhado entre revisores.
Primeira passagem somente leitura; depois foram compartilhadas evidências e
proposta para contestação. O checkout estava sujo: não há prova de um snapshot
integral congelado antes das leituras. Por isso, estes registros são **revisões
separadas**, sem alegar todas as condições de independência do protocolo da skill.

## Trechos literais dos relatórios dos agentes

### `/root/loran_research`, evidência e contestação

> Pesos reais, dados sintéticos: confirmei o ONNX local (30.172 B, SHA-256 `0b646d...58034`) e dataset (2,55 MB; SHA-256 `b00e73...bbeb2`) em `local/brain/runtime/brain-loran/`; o manifest classifica origem como cenários sintéticos controlados, sem tráfego de produção, texto do usuário ou Gemini.

> 1 run por braço serve apenas ao piloto técnico: com LLM estocástico, um par não estima efeito nem dá rótulo estável para treino; mesmo `effort=max` não remove variância.

> Se aparecer diferença, repita pares em famílias independentes antes de treinar. Unidade estatística é família, não cada candidato/run.

### `/root/loran_adversary`, contestação

> Sem pesos v2 elegíveis, não há braço “Loran neural” para comparar agora. O ONNX v1 serve como smoke/ablação, mas os dados treinaram o atalho de capability já descrito. Se as duas estratégias tiverem a mesma capacidade, features equivalentes devem fazê-lo empatar; qualquer desempate é política de tie-break, não ganho neural.

> Se ambos os candidatos passam ou ambos falham em todas as tarefas, não existe preferência supervisionada; preserve os outcomes e pare antes de treinar.

Na revisão do `run.py`, apontou cobertura de matriz baseada só em contagem,
ausência dos contrastes Loran-direto/fixo, necessidade de allowlist no relatório e
separação entre falha de regressão e erro do grader. O coordenador incorporou
essas correções e acrescentou testes específicos antes da matriz final.

### `/root/codex_gateway`, execução

> Smoke concluído sem fallback: status `completed`, resposta exata `READY`, ~5.7 s, request `gpt-6-luna` + `max`, read-only/no-subagents/ephemeral; uso reportado 14,502 input / 5 output tokens.

> O JSONL da CLI não ecoou modelo/effort efetivos, então só posso atestar que essa combinação foi aceita pela execução (e manter `model_requested`/`effort_requested`); não há prova separada de rota real.

O agente iniciou `gateway.py` e seus testes. O coordenador completou e corrigiu
o comportamento do evento terminal real, a detecção de falta de créditos,
checagens de modelo informado e preflight do sandbox.

## Interrupção e limites

As três sessões terminaram com:

> Agent errored: Your workspace is out of credits. Ask your workspace owner to refill in order to continue.

Não houve nova rodada de revisão por outro agente após as correções finais.
A implementação restante, qualificação dos graders e testes finais foram
conduzidos pelo coordenador. Os trechos acima são excertos de mensagens recebidas,
não relatórios completos nem raciocínio privado. A síntese, decisão e resultados
observados ficam separados em `RESULTS.md` e `PROTOCOL.md`.
