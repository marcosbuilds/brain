# Experimentos Brain

Este diretório contém estudos que não pertencem ao runtime ou a um modelo
específico. O trabalho próprio do Loran fica em [`../models/loran/`](../models/loran/).

## Categorias

| Área | Conteúdo |
|---|---|
| [`baselines/`](baselines/) | Baselines preservados para comparação histórica |
| [`benchmarks/`](benchmarks/) | Probes e medições organizados por percepção, retrieval, esforço, política, tempo, integração de provedor e orquestração |
| [`evaluations/`](evaluations/) | Estudos de atribuição de memória, trabalho prático, esforço e regressão |
| [`integrations/`](integrations/) | Bridges e gateways de pesquisa |
| [`protocols/`](protocols/) | Pacotes e preflights E25, E26 e E27 |
| [`fixtures/`](fixtures/) | Exemplos e dados pequenos versionados |
| [`support/`](support/) | Helpers compartilhados pelos experimentos |

## Regras de colocação

- Código reutilizável do runtime pertence a `../braincore/`, não aqui.
- Cada estudo conserva seu ID e mantém protocolo, artefatos versionados e
  interpretação junto da categoria correspondente.
- Baselines e resultados históricos permanecem em sua categoria histórica;
  mover arquivos não promove o resultado nem torna um experimento vigente.
- Execuções, datasets baixados, modelos, workspaces temporários e logs ficam
  em `../../local/brain/experiments/` ou em uma categoria específica dentro
  de `../../local/brain/`.
- Evidência precisa distinguir código executado, score, falha de infraestrutura,
  hipótese e prontidão de produto.
