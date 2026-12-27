# Roadmap Brain / Loran

Brain é o runtime e o ambiente de treino, avaliação e entrega. Loran é seu
primeiro modelo, uma política de coordenação de especialistas. Esta página
substitui o roadmap anterior centrado em memória pessoal como objetivo principal.

## Estado observado

- Loran está identificado como **0.0-alpha.1**; ainda não há lançamento estável
  nem aprovação de produção.
- Rótulos `v1` e `v2` em estudos são nomes de experimentos/checkpoints, não
  versões de produto.
- O checkpoint v1 do piloto sintético empatou com regra fixa e dependeu de um
  sinal explícito disponível ao baseline. Não é evidência de qualidade prática.
- Checkpoints chamados v2 no estudo de manutenção fizeram escolhas constantes
  no domínio medido; uma regra fixa reproduziu as escolhas. Não foi isolado
  ganho causado pelos pesos.
- O treinador candidate-level posterior ainda não possui dataset contrafactual
  suficientemente diverso e elegível para treinamento.
- Estudos reais de código foram pequenos, interrompidos ou não terminaram as
  tarefas. Não comprovam ganho replicado de qualidade nem de velocidade.
- `braincore/` é o runtime Python ativo do workspace, mas não tem Loran integrado.
  `runtime/` é um protótipo Rust independente, versão 0.1.8, também sem pesos
  Loran.

## O gargalo agora

Treinar mais épocas ou coletar mais repetições das mesmas poucas famílias não
resolve o problema observado. Nos ensaios atuais, Loran frequentemente escolheu
uma estratégia fixa; isso deixa pouco ou nenhum sinal para aprender seleção
adaptativa. Em outros ensaios, modelos especialistas consumiram mais chamadas,
tokens e tempo sem ganho demonstrado de conclusão. A disponibilidade do provedor
também interrompeu matrizes práticas.

O próximo passo é testar se existe uma decisão útil para aprender antes de
treinar outro checkpoint. Em tarefas reais e variadas, comparar o resultado de
estratégias executadas sobre estados equivalentes. Se uma regra simples empatar
ou vencer, manter a regra e parar o treino naquele domínio. Só treinar quando
houver candidatos que discordem de forma repetível e outcomes verificáveis que
mostrem qual escolha melhora qualidade e custo.

## Sequência de trabalho

1. **Fixar o contrato de avaliação.** Definir famílias de tarefas reais,
   baseline direto e melhor baseline fixo, grader independente, limite de
   recursos e medidas de qualidade/tempo/custo antes de executar. Distinguir
   falha operacional do provedor de falha de tarefa.
2. **Fazer um piloto prático pequeno.** Usar poucas tarefas reais e tarefas
   distintas, com snapshots e ferramentas iguais entre braços. O propósito é
   confirmar que o grader discrimina resultados e que a carga termina; o piloto
   não promove versão.
3. **Medir valor das escolhas antes de treinar.** Executar estratégias
   candidatas e registrar outcomes por candidato. Parar se as escolhas úteis
   não variarem entre estados ou se a política fixa alcançar o mesmo resultado
   com menos custo.
4. **Treinar só com sinal real suficiente.** Separar famílias de treino,
   validação e teste; congelar o teste; comparar Loran com a regra fixa e o
   agente direto. Pesos só ficam elegíveis se melhorarem o resultado prático
   replicado sem regressão de segurança.
5. **Testar operação controlada.** Depois do ganho de qualidade, medir custo e
   latência ponta a ponta. Integrar inicialmente em shadow, com fallback,
   observabilidade e rollback; manter a rota existente isolada até os critérios
   de implantação serem aprovados.

## Regra de versão

A versão do modelo representa desempenho prático comprovado, não número de
épocas, tamanho do checkpoint, mudança de arquitetura ou pontuação sintética.
Uma avaliação real pode justificar avanço, regressão ou nenhuma mudança. Os
nomes internos dos experimentos devem permanecer separados da versão lançada.
Critérios concretos de qualidade, velocidade, replicação e regressão devem ser
registrados antes de promover uma versão.

## Documentos de evidência

- [Diagnóstico dos pesos e custo](../../models/loran/RESULTS.md)
- [Plano e gates históricos da avaliação](../../models/loran/PLAN.md)
- [Estudos práticos de manutenção](../../models/loran/evaluation/codex/MXC_RESULTS.md)
- [Estudo de projeto amplo interrompido](../../models/loran/evaluation/codex/COMPLEX_PROJECT_RESULTS.md)

Resultados sintéticos, testes de unidade e benchmarks de componentes continuam
úteis para depurar implementação. Eles não demonstram qualidade do modelo em
tarefas reais nem promovem uma versão do Loran.
