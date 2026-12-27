# Estudo de desenvolvimento: roteador Loran em manutenção do Brain

> `v2` nos nomes dos artefatos deste estudo identifica uma rodada/checkpoint
> experimental, não uma versão lançada do Loran. O resultado é evidência de
> pesquisa em tarefas de manutenção, com os limites descritos abaixo; não
> estabelece promoção de versão.

## Decisão antes da coleta

O piloto v1 continua reservado ao diagnóstico. Nenhum de seus registros pode
entrar no treino. Esta rodada coleta novas execuções nos três módulos já
conhecidos e em seis módulos adicionais. Todos os reparos acontecem em cópias
de fontes reais sem injeção de defeitos. O conjunto é de laboratório, com
tarefas especificadas pela equipe.

| Uso | Módulos | Execuções |
|---|---|---:|
| Ajuste | style_memory, graph, policy, global_corrections, solver | 5 × 2 |
| Validação descritiva | perception | 1 × 2 |
| Teste reservado | temporal, skills, agenda | 3 × 3 × 2 |

Em cada par, o Codex recebe a mesma tarefa, escopo, suíte pública, orçamento de
480 s e modelo solicitado `gpt-6-luna` com esforço `max`. O controle direto usa
o prompt original. A alternativa acrescenta uma instrução de validação focada
dos limites e verificação em memória. As duas podem salvar testes. A avaliação
primária exige suíte original, regressões externas em Docker e escopo válido.
Falhas de execução e do avaliador interrompem a rodada e ficam sem nota.

O braço Loran usa um terceiro processo novo no teste, com a estratégia definida
pela inferência ONNX antes da primeira execução reservada. O protocolo congela
hashes dos programas, snapshots, avaliadores e instruções. A ordem das tarefas
e dos braços dentro de cada bloco é aleatória com semente 2026122702. A semente
controla a agenda, sem pretensão de controlar a amostragem do provedor.
Há até dois jobs simultâneos nesta rodada. O piloto pode rodar em paralelo.
Tempos por execução incluem sonda, CLI e avaliação. Registrar o custo local de
ajuste e decisão em separado. Não inferir throughput somando durações paralelas.

## Pesos de desenvolvimento

O encoder v2 usa sinais anteriores à decisão. O ajuste usa a classe de
estratégia e duas contagens normalizadas, funções do módulo e testes públicos
disponíveis. IDs, testes ocultos, recibos, resultados e diffs ficam de fora.
Seis unidades ReLU fixas separam os dois candidatos. A camada final aprende
três coeficientes por regressão ridge com penalidade 0,25 e intercepto livre.
É uma comparação de utilidade com poucos parâmetros. Não calibra sucesso.

O alvo é +1 quando somente a estratégia focada passa, −1 quando somente a
direta passa e zero quando ambas falham. Se ambas passam, usa
`0,20 × (saída_direta − saída_focada) / max(saída_direta, saída_focada)`.
Sinal positivo favorece a focada. Tokens ausentes nunca viram economia.
Esse peso limita a influência do custo em cada par. A estratégia fixa de
referência é escolhida pela maior contagem de aprovações no treino e, em
empate, pela soma das preferências de custo ali observadas. Empate exato
favorece a direta. O resultado primário é a diferença de aprovações no
teste contra cada controle. Comparar recursos nos pares de sucesso conjunto.

## Critério secundário de entrega

Uma instrução de verificação em memória pode economizar saída ao omitir testes
permanentes. Verificar separadamente se a entrega contém teste novo que detecta
o defeito no original e passa após o reparo. Fazer as duas execuções em Docker
sem rede, fora do processo do agente. Este critério adicional não era obrigatório
no prompt. Relatar ausências separadamente e preservar a nota primária.

Se houver exemplos positivos e negativos desse critério completo no treino,
ajustar em separado o MLP de sucesso de `train_v2.fit` com 8 unidades ocultas,
semente 2026122702, até 100 épocas e demais padrões. Validar só em perception.
Avaliar suas escolhas congeladas por reprodução dos dois braços medidos nas
três famílias reservadas. Nunca somar essa reprodução às chamadas reais do
braço Loran. Este modelo secundário não substitui a decisão da rodada principal.

## Limites

O teste tem três famílias e repetições correlacionadas. Contrastar instruções
idênticas ajuda a medir variação entre chamadas. Se uma estratégia fixa produz
as mesmas decisões, a comparação não isola benefício dos pesos. Nenhum
checkpoint é elegível para promoção. O conjunto está abaixo dos mínimos do
fluxo confirmatório de cinco famílias e 100 decisões por divisão. Os critérios
do laboratório permanecem intactos. Não escolher outra semente, limiar ou
estratégia depois de abrir os resultados desse teste.

## Auditoria local

Os dados ficam em `local/brain/runtime/brain-loran/codex-study/` na raiz do Brain.
Os comandos abaixo partem da raiz de Brain e usam o ambiente Python do projeto.
Eles verificam os registros existentes e reexecutam os testes salvos em Docker.
Não iniciam novos turnos no provedor.

```powershell
$python = 'python'
$studies = 'local\runtime\brain-loran\codex-study'
& $python -m models.loran.evaluation.codex.audit "$studies\mxc-03" --recheck-delivery
& $python -m models.loran.evaluation.codex.audit "$studies\v2-dev-01" --recheck-delivery
& $python -m models.loran.evaluation.codex.audit "$studies\v2-dev-01" --count-domain
& $python -m models.loran.evaluation.codex.audit "$studies\saved-test-01" --recheck-delivery
```

Para iniciar uma coleta independente, escolher um diretório novo e reservar
novas famílias antes de usar os resultados como confirmação. Repetir as mesmas
tarefas oferece uma replicação descritiva. O primeiro comando abaixo dispara
30 turnos de Codex. Os comandos de entrega e de revisão usam os arquivos
produzidos. A revisão gera um patch e testa sua aplicabilidade sem instalá-lo.

```powershell
& $python -m models.loran.evaluation.codex.development --output "$studies\nova-rodada"
& $python -m models.loran.evaluation.codex.delivery fit "$studies\nova-rodada"
& $python -m models.loran.evaluation.codex.delivery evaluate "$studies\nova-rodada"
& $python -m models.loran.evaluation.codex.review_patch "$studies\nova-rodada" "$studies\nova-rodada\review"
```

O ensaio posterior `saved_test_trial` usa seis turnos novos nos casos de
treino de solver, policy e graph. Ele exige uma regressão permanente de ambos
os lados. A comparação principal já estava congelada quando foi criado.
