# Loran

Loran é a primeira política de coordenação planejada para a Brain. Deve
selecionar especialistas e ações permitidas, alocar esforço e decidir quando
verificar, perguntar, continuar ou parar. Especialistas continuam donos do
conhecimento de domínio e da linguagem final. A política ainda não está ligada
a um host de produção.

## Estado

- Identificador de trabalho inicial: `0.0-alpha.1`.
- Nenhuma versão está aprovada para produção nem integrada ao runtime ativo.
- O runtime Rust `0.1.8` é uma versão de runtime separada, não de Loran.
- O checkpoint sintético v1 empatou com a regra fixa. As medições de
  orquestração disponíveis não demonstram vantagem causal dos pesos.
- Gate B permanece fechado: a pré-checagem confirmatória mais recente foi
  interrompida por falha do provedor, antes de qualquer score.
- A meta 4× continua sendo hipótese. Os gates em [`PLAN.md`](PLAN.md) são a
  regra de promoção; os números e limites observados estão em
  [`RESULTS.md`](RESULTS.md).

## Navegação

- [`contracts/`](contracts/): esquema experimental de observação e ação.
- [`training/`](training/): coleta, features, treino, inferência e testes de
  desenvolvimento.
- [`evaluation/codex/`](evaluation/codex/): protocolos práticos de tarefas de
  código e revisão do executor.
- Pesos e checkpoints locais: `../../../local/brain/models/loran/`.
- Resultados de execução local: `../../../local/brain/experiments/`.

## Próxima direção

Não ampliar o treino com os dados atuais. Primeiro sustentar a carga do
provedor e completar a Fase A do plano; só então coletar outcomes pareados de
candidatos `(estratégia, esforço)` em famílias práticas independentes. Manter
separados o valor incremental dos pesos contra uma regra fixa e o desempenho
operacional da orquestração completa. Treinar apenas após ter splits e holdout
por família, custo e latência observados, graders validados e critérios
pré-registrados. Se as escolhas do modelo não superarem a regra, manter Loran
como experimental e parar o treino nesse domínio.
