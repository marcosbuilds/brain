# Loran em tarefas de manutenção do Brain

> Os rótulos `v1` e `v2` abaixo identificam checkpoints e braços históricos do
> experimento. Não são versões de release. O estudo mede tarefas práticas de
> manutenção nesse conjunto, mas não demonstra ganho replicado dos pesos sobre
> uma regra fixa nem autoriza promoção do Loran.

Em 26/12/2026, dois modelos v2 treinaram sobre execuções reais e fizeram
escolhas diferentes entre si. **Uma instrução fixa reproduz cada modelo em
todo o espaço de entradas deste experimento.** Não há evidência de ganho
incremental da rede. A recomendação é manter os pesos no laboratório.

## Resultado reservado

Foram 54 turnos reais em cópias de trabalho. São 18 do piloto v1, 12 para
ajuste e validação v2, 18 de teste reservado e 6 de correção da instrução.
Todos concluíram sem erro operacional e passaram na avaliação primária.
Sondas do sandbox, testes de software, repetição em Docker e inferência local
não entram nessa contagem.

Três módulos reservados, com duas repetições por módulo e por braço, produziram
os seguintes resultados. A coluna de teste salvo exige detecção no original e
aprovação no código corrigido.

| Braço | Reparos aprovados | Teste salvo | Tokens de entrada | Entrada em cache | Tokens de saída | Duração acumulada |
|---|---:|---:|---:|---:|---:|---:|
| Direto | 6/6 | 6/6 | 834.615 | 731.463 | 36.276 | 775,745 s |
| Focado fixo | 6/6 | 0/6 | 763.580 | 665.466 | 35.851 | 785,762 s |
| Loran v2 ao vivo | 6/6 | 0/6 | 707.624 | 609.470 | 32.378 | 720,710 s |

Cada braço passou em 94/94 verificações. O ajuste, a carga e as decisões
locais do v2 somaram mais 120 ms. O braço v2 registrou 10,75% menos tokens
de saída e 7,09% menos tempo acumulado que o direto. Frente ao focado fixo,
registrou 9,69% menos saída **usando o mesmo prompt em 6/6 pares**. Não há
como atribuir essa diferença aos pesos. A comparação direta entre as duas
instruções fixas mostra apenas 1,17% menos saída da focada, com seis testes
permanentes a menos.

| Módulo reservado | Direto, saída | Focado fixo, saída | Loran v2, saída |
|---|---:|---:|---:|
| agenda | 11.950 | 15.289 | 12.985 |
| skills | 13.385 | 10.765 | 10.845 |
| temporal | 10.941 | 9.797 | 8.548 |

O MLP secundário escolheu a direta nas três famílias e reproduziu 6/6
entregas completas sobre registros dos controles. Esse resultado corresponde
às mesmas seis execuções diretas da tabela. Não foi um quarto braço ao vivo.

## Piloto v1

| Braço | Reparos aprovados | Teste salvo | Tokens de saída | Duração acumulada |
|---|---:|---:|---:|---:|
| Direto | 6/6 | 6/6 | 50.170 | 1.034,9 s |
| Teste primeiro | 6/6 | 6/6 | 45.260 | 974,0 s |
| Loran v1 ao vivo | 6/6 | 6/6 | 47.727 | 1.008,0 s |

Todos passaram em 96/96 verificações por braço. O v1 usou o mesmo prompt do
direto nos seis pares após desempatar pela ordem. Os módulos do piloto foram
style_memory, graph e policy. Não comparar sua duração com a dos módulos
reservados como se a dificuldade fosse a mesma.

## O que foi testado

O gateway passou a definir `windows.sandbox=mxc` por processo na sonda e na
execução. A sonda local confirmou escrita no diretório autorizado e bloqueio
de escrita fora dele. Um turno real gravou o conteúdo esperado. Não houve
mudança global de permissões. A CLI solicitou `gpt-6-luna` com esforço `max`,
sem fallback. O retorno não atestou de modo independente a rota efetiva.

Os agentes trabalharam em cópias de módulos existentes, sem mutação artificial
de defeitos. Cada controle original passou nos testes públicos e falhou nas
regressões novas. O avaliador executou a suíte original e as regressões externas
em Docker, sem rede, com montagens somente para leitura. Cada nota primária
também exige escopo válido e execução concluída. O critério adicional de
entrega exige teste permanente que carrega nos dois ambientes, falha antes do
reparo e passa depois, sem pular testes.

Os horários são locais. O tempo acumulado de cada braço soma as durações
individuais, incluindo sonda e avaliação primária. A medição complementar
dos testes salvos é externa a essas durações. Houve processos concorrentes.
Os tokens vieram da CLI e não representam uma fatura observada.

## Treino com chamadas novas

| Estratégia fixa | Sucesso primário | Com teste permanente válido | Tokens de saída | Soma das durações |
|---|---:|---:|---:|---:|
| Direta | 5/5 | 5/5 | 40.038 | 838 s |
| Focada com verificação em memória | 5/5 | 0/5 | 30.762 | 653 s |

Com os dez reparos aprovados, o primeiro treino teve apenas sinal de custo.
Na validação em `perception` ambos passaram e a escolha do modelo de custo
foi mais cara, com 7.669 tokens de saída contra 5.993 da direta. O segundo
treino teve cinco rótulos positivos e cinco negativos. A instrução pedia
verificação em memória na estratégia focada e não exigia salvar testes em
nenhum dos braços. Por isso esse segundo alvo mede também o efeito da redação.
Nenhum registro do piloto v1 foi usado para treinar.

- O primeiro ONNX usa o encoder v2, seis unidades ReLU fixas e três coeficientes
  treinados por regressão regularizada. O erro quadrático no treino caiu de
  0,005417 para 0,002653. Arquivo `loran-v2-utility-dev.onnx`,
  SHA-256 `d12b8734baac2c8ecb1237b56c3afc94f7288e8743cb4b6fede442d1f70d5e13`.
- O MLP de entrega usa `train_v2.fit`, 96 entradas, oito unidades ocultas e
  100 épocas. O melhor ponto na única família de validação foi a época 100.
  Arquivo `delivery/loran-v2-saved-regression-dev.onnx`,
  SHA-256 `0a5ca1edff90781b59f426631c811433163f7f871bc1418f3b05bd6cce4a923d`.
  Só a reprodução das escolhas sobre os controles medidos usa este modelo.
  A calibração em uma família não sustenta probabilidades confiáveis.
- Os dois modelos mudaram em relação à inicialização e tiveram erro máximo
  observado de 0 entre NumPy e ONNX nas sondas de exportação. Esta rodada usa
  APIs de ajuste para desenvolvimento. Ela não passa pelos mínimos do conjunto
  confirmatório de cinco famílias e 100 decisões por divisão.

## Por que mais épocas não resolvem

O v1 empata e depende da posição. O v2 separa os vetores e altera as
pontuações, mas mantém a decisão constante. Mantidos os demais campos deste
protocolo, as contagens de funções e testes públicos são as únicas entradas
variáveis de estado. O encoder satura ambas em 128. A enumeração de 129 × 129
combinações pelo encoder e pelos dois ONNX encontrou o seguinte.

| Objetivo | Escolha em 16.641 estados | Diferença de escore da focada menos direta | Empates |
|---|---|---:|---:|
| Aprovação com custo de saída | Focada | +0,03979 a +0,07645 | 0 |
| Aprovação com teste permanente | Direta | −16,59883 a −16,51542 | 0 |

Essa enumeração não acrescenta trabalhos reais. Logo, para a mesma entrada
e a mesma realização aleatória do executor, trocar o roteador por sua regra
constante preserva o prompt. Diferenças entre duas chamadas com prompt idêntico
não identificam efeito dos pesos.

## Correção da instrução

Depois dos três primeiros pares de treino, um ensaio adicional exigiu o teste
salvo de ambos os lados. Foram seis chamadas em três módulos já conhecidos.
As seis correções passaram e os testes detectaram os defeitos. Uma nova
auditoria repetiu as 12 execuções de testes no Docker.

| Saída em tokens | Direta com teste | Focada com teste |
|---|---:|---:|
| solver | 5.574 | 7.047 |
| policy | 4.228 | 4.020 |
| graph | 11.537 | 9.422 |
| **Total** | **21.339** | **20.489** |

A diferença descritiva de −3,98% ocorreu com duração acumulada de 431,0 s
contra 460,3 s. A focada gastou mais no solver. O resultado é de instrução,
em casos revisitados, com uma tentativa de cada lado e sem participação do
modelo. Pedir uma regressão permanente e verificar seu efeito é a mudança de
processo diretamente aproveitável.

## Entrega prática e conferência

O arquivo `v2-dev-01/review/brain-repairs.patch` reúne a repetição identificada
como 1 do braço direto em cada um dos nove módulos. A regra exigiu sucesso
primário e teste permanente válido. Entraram os nove reparos, cada um com
seu arquivo de testes. O patch é uma proposta para revisão e não foi aplicado
ao checkout. Inclui mudanças de contrato, como a rejeição de definições
mutáveis de skills e de `fold=1` em horários sem segunda ocorrência.

O conjunto passou em `git apply --check`, em 153/153 verificações públicas
e externas dos nove módulos e nos 42 testes novos juntos. As cópias mínimas
iniciais não continham todas as dependências da suíte de runtime. Após incluir
os módulos auxiliares e os artefatos locais do projeto na cópia, o MXC executou
304 testes com sucesso, incluindo os 42 novos. A suíte do Brain no checkout
original, com os experimentos, teve 475 aprovações e um teste de symlink
pulado no Windows. Os totais são de suítes sobrepostas e não devem ser somados.

Os relatórios ficam sob `local/brain/runtime/brain-loran/codex-study/`. Cada diretório
contém protocolo, registros por turno, resultados de testes e auditoria.

| Diretório | Evidência principal |
|---|---|
| `mxc-03` | 18 registros e 36 repetições isoladas de testes salvos |
| `v2-dev-01` | 30 registros, dois ajustes reproduzidos e 24 repetições isoladas |
| `saved-test-01` | 6 registros e 12 repetições isoladas |

Às 17h55min03s locais, com zero chamadas reservadas concluídas, o arquivo de
decisões já tinha SHA-256 `739b554f615767e576b31f3616cb8b21c4a8c30a7d32070b12277173100be68f`.
O hash foi reconferido depois. A cronologia usa observação e registros locais,
sem certificação externa. O [protocolo de desenvolvimento](DEVELOPMENT.md)
contém os comandos para repetir as auditorias.

## Decisão

O resultado vale para os dois prompts, os sinais e as tarefas medidos. Não
cobre coordenação geral de especialistas. Todas as tarefas passaram, então
estes dados não permitem aprender redução de falhas primárias. Para justificar
mais treino, primeiro buscar tarefas em que o controle direto realmente falha
e uma segunda ação resolve o problema. Medir se o estado anterior à decisão
permite prever esses casos melhor do que uma regra simples. As três famílias
reservadas desta rodada já foram vistas e devem ficar fora de uma nova
confirmação.
