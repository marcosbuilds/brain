# Auditoria de conversão da baseline v0.4

> Registro histórico redigido: nomes de persona e de produto foram removidos.
> A auditoria abaixo descreve o estado observado em 16/12/2026 e não representa
> o contrato atual do namespace compartilhado.
> Alguns identificadores de fixture e variáveis da baseline foram neutralizados
> nesta limpeza; os arquivos não são mais byte a byte idênticos à cópia anterior.

Data da vistoria: 16/12/2026. Escopo: componentes-fonte e fluxo ativo do laboratório local. “Convertido” nesta tabela significa que há uma implementação nova no runtime atual ou que o componente foi deliberadamente retirado do runtime. **Não** significa que dados de banco, histórico de conversa ou comportamento semântico tenham sido migrados automaticamente.

**Veredito:** todos os sete módulos-fonte Python da baseline foram inventariados,
mas a conversão não tem paridade completa. `core.py` recebeu substituição
estrutural; recuperação associativa e agenda foram convertidas parcialmente;
VCL foi retirada em favor de operações limitadas; `models.py` tem apenas
handoff; a demo continua arquivada. Dados e histórico do backend não foram
migrados. Portanto, não certifico “todo componente histórico convertido” como
equivalência funcional ou migração de dados.

| Componente histórico | Estado da fonte antiga | Caminho ativo correspondente | Estado real da conversão |
|---|---|---|---|
| `Store`/`Runtime` e engramas textuais | Preservados em `experiments/baselines/v04/brain/core.py` | `braincore/graph.py`, `pipeline.py`, `memory_scope.py` | Substituição do mecanismo ativo por nós/arestas tipados, owner-scoped, com relações e orçamento. Banco legado e engramas antigos não foram importados. |
| Recuperação associativa por texto/vetor | Preservada em `.../brain/associative.py` | `braincore/encoder.py`, `graph.py`, `agenda.py` | Substituição parcial de arquitetura: encoder aponta conceitos; expansão recupera triplas tipadas por lacuna. Não preserva todas as capacidades de segmentos/engramas da baseline, nem transforma automaticamente prosa histórica em fatos. |
| Agenda e planner em linguagem livre | Preservados em `.../brain/agenda.py` | `braincore/agenda.py`, `solver.py`, `pipeline.py` | A recuperação por lacunas tipadas e o plano de slots/permissões têm implementações novas. O planner generativo que propunha requisitos livres não foi migrado; lacunas dependem da percepção/registros estruturados. |
| VCL-IR/VCL | Preservada em `.../brain/vcl.py` | Fluxo Python delimitado em `pipeline.py` e contratos em `solver.py` | Deliberadamente substituída por operações fixas e limitadas. Não há interpretador, `eval`, executor de JSON arbitrário ou conversão de programas VCL antigos. |
| Transporte de modelos, budget, rate-card e uso | Preservados em `.../brain/models.py` | `BrainModelAdapter` em `braincore/pipeline.py` | Apenas o gate e a interface de handoff foram mantidos em nova forma. O transporte do runtime atual é injetado; não há seleção/configuração real de fornecedor nem contabilização de tokens/custos no caminho ativo. |
| Experimentos e testes v0.4 | Preservados em `experiments/baselines/v04/experiments/` e `.../tests/` | `tests/` e experimentos atuais | A baseline continua executável para comparação; testes novos cobrem o runtime atual. Fixture/resultados históricos não foram convertidos em conhecimento persistente do agente. |
| Relógio, agenda e diário temporais | Não pertenciam ao caminho textual v0.4 | `braincore/temporal.py` | Protótipo separado. Guarda títulos/notas na fonte temporal e **não** é consultado pelo `BrainGate`; portanto não é parte do grafo associativo sem texto. |
| Manifesto universal legado | Não havia namespace equivalente fechado | `data/universal/shared.json`, `memory_scope.py` | O manifesto legado de identidade foi removido. O contrato atual mantém um namespace compartilhado vazio, versionado, somente de leitura e separado da memória pessoal. |
| Política universal de comportamento | Não havia componente separado equivalente | `data/universal/behavior-v1.json`, `behavior.py` | Manifesto versionado, curado e separado da identidade. É contexto/instrução para o leitor; não é ajuste de pesos nem treinamento do modelo. |
| Estilo pessoal e solucionista | Implementações antigas arquivadas; escopo atual ampliado | `style_memory.py`, `solver.py` | Adaptação estreita de concisão/detalhe por owner após sinais de correção da resposta anterior; não aprende de uso passivo nem de personalidade ampla. O plano tipado enumera slots ausentes e uma checagem planejada; não formula perguntas nem executa ações. Nenhum deles interpreta autorização livre em linguagem natural. |
| Agentes | Não há equipe de LLMs na baseline ativa atual | `braincore/team.py` | Sete papéis locais determinísticos. Em um turno E25, dois subagentes Codex reais revisaram escopo/evidência e outro compôs manualmente a saída; isso foi orquestração experimental do coordenador, não integração durável de agentes no runtime. |
| PolicyIR / aprendizagem de seleção | Experimentos E14 foram preservados | `braincore/policy.py` | A classe simbólica existe no pacote, mas `BrainGate` não a consulta. O experimento v0.4 importa essa classe atual. `VerifiedOutcome.verified` e `verifier` são declarações do chamador, não atestação independente dentro do módulo. Não é treinamento online nem controlador ativo do Brain. |
| Histórico do backend e bancos históricos | Mantidos nos sistemas de origem | Sem adaptador/migração Brain | **Não convertido.** `OrbitMemoryStore` e histórico do backend não foram alterados. Nenhum banco local antigo foi importado. |

## Conferência por arquivo-fonte v0.4

Esta conferência inclui todos os módulos Python em
`experiments/baselines/v04/brain/`; “substituído” designa uma nova
implementação ativa e não promete compatibilidade de dados nem igualdade de
comportamento em linguagem livre.

| Arquivo legado | Destino e classificação | O que falta para equivalência/migração |
|---|---|---|
| `core.py` (`Store`, `Runtime`, escopo, budget, lexical, empacotamento) | `braincore/graph.py`, `pipeline.py`, `memory_scope.py` — **substituição estrutural** | Importação dos engramas/bancos antigos; equivalência de leitura lexical genérica. |
| `associative.py` (encoder, fragmentos e packet) | `braincore/encoder.py`, `graph.py`, `agenda.py` — **substituição parcial** | Preservar segmentos/fragments antigos e extrair grafo de prosa histórica automaticamente. |
| `agenda.py` (requirements, planner por modelo, parser e runtime) | `braincore/agenda.py`, `solver.py` — **conversão tipada parcial** | Decomposição aberta de tarefa, parsing de requisitos livres e criação linguística de perguntas. |
| `vcl.py` (executor de plano) | `braincore/pipeline.py`, `solver.py` — **substituição limitada** | Conversão de planos VCL existentes; execução geral é deliberadamente retirada. |
| `models.py` (adapters, rate-card, budget/reservation e usage) | `BrainModelAdapter` — **só contrato de handoff** | Provedor ativo, reserva de orçamento, rate-card e reconciliação de tokens/uso. |
| `demo.py` | Permanece executável na baseline — **demo arquivada** | Não é componente do runtime e não foi portada como demo equivalente. |
| `__init__.py` | Pacote legado preservado na baseline — **sem comportamento a converter** | Nenhum. |

Os experimentos `e14_policy.py`, E16/E17 e `model_smoke.py` permanecem como
baseline; eles não são runtime. A classe `StructuredPolicy` não é consumida
pelo `BrainGate`. Os testes da baseline cobrem o código antigo; os testes do
runtime cobrem contratos diferentes e não provam paridade semântica completa.

## O que fica persistido no caminho ativo

O grafo pessoal guarda IDs e relações tipadas, estado, validade, confiança e referências opacas de evidência. A tabela de estilo guarda owner, dimensão/valor, hashes e instantes, sem mensagens. A memória universal tem outro banco. O turno atual existe transitoriamente em memória de processo e acompanha o pedido até o leitor. A fonte temporal é a exceção explícita: pode persistir texto de título/diário em seu repositório separado e não está conectada ao gate. Os arquivos de transcrição E25 guardam prompts sintéticos do experimento, não são memória do runtime.

## Diagnóstico do diretório duplicado

O workspace anterior tinha uma pasta de projeto e um pacote Python com o mesmo nome. No Brain standalone, o pacote ativo é `braincore/`, e o código v0.4 permanece sob `experiments/baselines/v04/brain/`. Não há caminho de importação ativo que dependa do nome externo do workspace.

## Conclusão da auditoria

O **fluxo do laboratório observado na data desta auditoria** estava convertido para o gate/grafo tipado nas partes indicadas; a base v0.4 permanece como baseline. Não é correto afirmar que “todo o histórico já foi convertido” ou que o runtime aprende de todo conteúdo acumulado. A migração de históricos exige uma etapa separada: export autorizado, parser/versionamento, mapeamento para candidatos, revisão de conflitos, checagem de escopo e backfill reversível com reconciliação. Nenhum desses passos foi executado no host.
