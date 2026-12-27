# IR: representação de operações cognitivas

O formato documentado aqui é **Brain IR v0**, JSON validado por um protótipo histórico da baseline v0.4. Não é uma nova linguagem natural, compilador geral ou formato de compressão. O runtime não usa `eval`, não executa código arbitrário e não acessa rede.

```json
{
  "version": 0,
  "query": "AURORA",
  "budget": {"chars": 1200, "steps": 20, "depth": 2, "items": 6},
  "ops": ["RECALL", "EXPAND", "VERIFY", "PACK"]
}
```

Escopo e instante são argumentos confiáveis externos ao plano, nunca parâmetros concedidos pelo modelo. Operações aceitas: sequência exata acima. RECALL faz busca lexical; EXPAND percorre arestas fortes em até três níveis; VERIFY revalida elegibilidade, não verdade factual; PACK limita itens e caracteres de JSON. Limites validados: 2–12000 chars, 0–100 passos, 0–3 níveis, 0–20 itens e consulta até 4096 caracteres. Números devem ser inteiros. Campos extras e operações desconhecidas são rejeitados.

## Evolução proposta

IR tipada com operações `SEED`, `RESOLVE`, `EXPAND`, `CALCULATE`, `CHECK`, `ASK_EXPERT`, `JOIN`, `PACK`, `PROPOSE_WRITE`. Cada operação possui tipos, custo previsto, permissões, efeito e dependências; escrita é efeito proposto, nunca implícito. DAG validado para ciclos e limites. Compilador opcional traduz objetivo natural em IR, com revisão determinística. Sem recursão ilimitada; loops têm contador e orçamento.

Formato binário pode reduzir rede/disco entre serviços, mas não necessariamente tokens. IDs opacos só economizam quando o destinatário não precisa materializar o conteúdo. Comparar JSON compacto, esquema tabular, linguagem natural curta e referências resolvidas; usar tokenizador real de cada modelo e verificar perda semântica. Evitar inventar sintaxe textual antes de evidência de benefício. Não enviar IR se operação local basta.

## Operações temporais candidatas

Versão futura do IR pode declarar `CLOCK`, `WINDOW`, `EVENTS`, `EPISODES` e `CHECK_FRESHNESS`. Tipos: ClockSnapshot confiável, intervalo semiaberto UTC, referência de ocorrência, estado de cobertura. `WINDOW` resolve expressões relativas no fuso de entrada; `EVENTS` e `EPISODES` são leituras autorizadas e limitadas; nenhum operador recebe autoridade do modelo para mudar relógio/fuso, consultar outro usuário ou escrever evento. `CLOCK` pode ser resolvido pelo gateway sem tokens. Essas operações não são válidas na IR v0 e devem continuar rejeitadas até implementação versionada e testes. Não criar sintaxe própria para operações que já podem ser código.

ReasoningAgenda v1 e TemporalRepository v0.3 são APIs determinísticas do runtime fora da IR; não ampliam `ops` nem alteram o esquema do plano existente. O Planner LLM só pode produzir JSON de requisitos validado, nunca uma sequência de efeitos.

## PolicyIR v1 (fora da IR v0)

`braincore/policy.py` serializa um controlador simbólico em JSON: versão, faixas enum, braço de recuperação e somas agregadas de resultados verificados. Não interpreta linguagem natural, não executa operações e não guarda exemplos. É uma política de seleção pós-avaliação, separada da IR v0 e da proposta do Planner. Atualização em execução contínua/background não está habilitada; não importar política de outra origem sem validação estrita de versão, esquema e procedência.
