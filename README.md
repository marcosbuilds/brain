# Brain

Brain é um projeto independente de runtime, modelos e pesquisa. Loran é seu
primeiro modelo de coordenação planejado, sujeito a gates de evidência e
integração com um host. Nenhum produto hospedeiro está integrado hoje.

## Mapa do projeto

| Área | Conteúdo |
|---|---|
| `braincore/` | Runtime Python ativo do laboratório |
| `runtime/rust/` | Protótipo Rust separado, versão `0.1.8`; não é Loran |
| `models/` | Planejamento, contratos, treino e avaliação de cada modelo |
| `experiments/benchmarks/` | Medições e probes por tema |
| `experiments/evaluations/` | Estudos de esforço, memória, trabalho prático e regressão |
| `experiments/protocols/` | Pacotes de protocolo E25, E26 e E27 |
| `experiments/integrations/` | Pontes e gateways experimentais |
| `services/api/` | Adaptador HTTP da Brain, isolado de qualquer API hospedeira |
| `lab/` | Ferramentas locais de interação, browser e terminal |
| `data/`, `docs/`, `skills/`, `tests/` | Dados de referência versionados, documentação, skills e testes |

Comece em [modelos da Brain](models/README.md), [planejamento do Loran](models/loran/README.md), [experimentos](experiments/README.md) ou [handoff](docs/handoff.md).

## Estado de Loran

- Identificação de trabalho: `Loran 0.0-alpha.1`; não há release estável nem
  versão aprovada para produção.
- Os nomes `v1` e `v2` identificam checkpoints ou rodadas de pesquisa, não
  versões lançadas.
- O primeiro checkpoint ONNX empatou com uma regra fixa nos dados sintéticos.
  Os estudos de desenvolvimento ainda não demonstram vantagem dos pesos.
- A coleta atual não contém outcomes contrafactuais e famílias independentes
  suficientes para o treino novo. A avaliação confirmatória mais recente
  interrompeu na pré-checagem por falha do provedor, sem score.
- A meta de 4× é hipótese de avaliação, não resultado. Gate B permanece fechado
  e nenhuma promoção está aprovada.

O [plano e os gates](models/loran/PLAN.md) definem o trabalho seguinte. Os
[resultados](models/loran/RESULTS.md) separam evidência observada, falhas
operacionais e limites. Código e avaliações ficam organizados em
`models/loran/`; pesos e execuções locais ficam em `local/brain/models/loran/`
e `local/brain/experiments/`.

## Limites entre runtime e modelo

- `braincore/` executa regras, memória e ferramentas do laboratório. Não
  carrega os pesos de Loran como controlador neural integrado.
- `runtime/rust/` é um protótipo experimental distinto; `0.1.8` identifica o
  runtime, não o modelo.
- `models/loran/` é dono do contrato experimental, código de treino e
  avaliações. Um arquivo ou benchmark aqui não implica integração.
- `services/api/` anuncia o runtime Brain e se adapta ao CLI. Não publica o
  modelo Loran como pronto.

## Estado local

Arquivos locais e gerados da Brain ficam em `local/brain/`: datasets e modelos
em `data/` e `models/`, estado de runtime em `runtime/`, e estudos em
`experiments/`. Nada dessa pasta é fonte de deploy. A saída Rust fica em
`local/build-artifacts/brain/rust-target/`.

## Verificação local

No PowerShell, prepare o ambiente e execute a partir da raiz do repositório:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m unittest discover -s experiments\baselines\v04\tests -v
```

Os testes de software verificam contratos e regressões; não demonstram ganho
prático, qualidade geral ou prontidão de Loran. Para instalar um ambiente
isolado da Brain, crie `.venv/` na raiz do repositório e instale
`requirements.txt` nele.
