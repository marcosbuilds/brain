# Loran / Codex: trabalho verificável em código real

> Nomes como `loran_v1` identificam braços experimentais congelados neste
> protocolo. Não são versões lançadas do Loran e os resultados não promovem uma
> versão sem ganho prático replicado de qualidade e velocidade.

## Pergunta e autorização

O usuário pediu um time GPT-6 Luna com esforço máximo, um gateway Codex e uma
comparação prática com e sem Loran, seguida de correção/treino orientados por
evidência. Isso autoriza este laboratório local; não autoriza declarar ganho
antes de observá-lo nem promover pesos para produção.

Os hashes dos arquivos efetivamente copiados são registrados por execução.
Cada protocolo identifica a árvore de fontes usada, inclusive alterações locais.

## Evidência inicial

- Runtime canônico: `braincore/`; Rust permanece protótipo inativo.
- Há pesos v1 em `local/brain/runtime/brain-loran/models/`, ainda sem integração ao
  runtime. A auditoria existente mostra empate com regra fixa e dependência do
  bit explícito de correspondência de capacidade.
- Existe um checkpoint utilitário de desenvolvimento, `v2-dev-01`, ajustado em
  seis pares e marcado `promotion_eligible=false`. Ele não é um controlador
  validado nem checkpoint do treinador candidate-level atual. As matrizes
  práticas anteriores executaram perfis Gemini, sem inferência ONNX.
- Baseline canônico observado nesta sessão: 262 testes passaram em 22,318 s
  com o ambiente Python de pesquisa ativo. O comando foi `python -m unittest
  discover -s tests -v`, executado da raiz de Brain.
- Defeitos reproduzidos no código atual: normalização de embedding grande
  resulta em vetor zero; a memória de estilo conta duas representações de um
  mesmo hash como evidências distintas; o percebedor aceita lote incompleto do
  encoder e falha somente durante uso; cosseno de valores grandes transborda.

## Fronteiras e critérios

1. Código novo restrito a `experiments/integrations/codex_gateway/` e
   `models/loran/evaluation/codex/`, mais correções documentais pontuais. Snapshots,
   saídas, pesos e logs ficam em `local/`. Nenhum deploy ou alteração do runtime.
2. Modelo solicitado e esforço: `gpt-6-luna`, `max`, sem troca automática.
   Falta de acesso, timeout ou erro de provedor são falhas operacionais; não
   recebem rótulo de qualidade inventado.
3. Candidatos usam a mesma capacidade ampla de edição de repositório, arquivos
   iniciais, ferramentas, timeout e testes. Prompts de estratégia são
   congelados antes da execução. Não se reduz artificialmente o baseline.
4. O agente direto pode ler, editar, criar seus testes e verificar normalmente.
   O grader do host usa testes independentes e os testes originais preservados;
   código do grader não entra no prompt nem no snapshot de trabalho.
5. Principal medida: conclusão com todos os critérios passando. Relatar tempo
   ponta a ponta, tokens conhecidos, falhas, modificações e inferência local.
   Nenhum julgamento de qualidade pelo próprio modelo.
6. Comparar também com estratégia fixa. Inferência ONNX deve ocorrer realmente
   antes da escolha e ter hash/entrada/saída registrados. Empate ou fallback não
   será apresentado como decisão aprendida útil.
7. Dados contrafactuais vêm de execuções próprias em cópias separadas, nunca de
   recompensas terminais duplicadas por passo. Registrar múltiplos aprovados e
   nenhum aprovado, sem fabricar vencedor único.
8. A fase inicial é um piloto de instrumento e discriminação, não confirmatória.
   Famílias pequenas, defeitos selecionados por inspeção e tarefas correlatas
   não sustentam superioridade geral. Repetições não viram famílias novas.
9. Treino novo exige dados válidos, diversidade e sinal de escolha. Holdout não
   pode orientar treino, limiar ou seleção de seed. Não reduzir silenciosamente
   os requisitos existentes de `train_v2.py`; não promover pesos experimentais.
10. Se o executor não sustenta a carga, se os braços não divergem ou se os pesos
    não distinguem candidatos, registrar essa descoberta e corrigir o desenho.
    Não rodar até obter um resultado favorável nem chamar infraestrutura de
    ganho neural.

## Decisão após a revisão adversarial

Aceito para implementação do piloto local sob o pedido do usuário: três famílias
de correção, duas repetições, braços `direct`, `fixed_test_first` e `loran_v1`.
O arquivo `protocol.json` é gravado antes das chamadas e fixa tarefas, fontes,
hashes dos prompts, seed, ordem dos 18 runs e timeout comum. Não há teto de tokens
ou de cobrança exposto pela CLI; isso é limite do desenho, não orçamento igual
comprovado. O retorno da CLI aceita a configuração solicitada, mas não atesta
separadamente a rota de modelo efetiva.

Os scores do v1 são registrados antes de despachar o agente. Quando iguais,
`select_candidate` conserva seu comportamento existente de selecionar o primeiro
candidato. O resultado registra `first_candidate_tie_break`; essa regra fixa não
é aprendizado de estratégia. O braço é uma ablação do artefato legado fora da
distribuição de treino, não um controlador v2 validado.

Logs novos persistem somente metadados allowlisted: estado, uso conhecido, hashes,
recibos e diffs. Não persistir reasoning, cadeias de pensamento, corpos de erro
do provedor, cabeçalhos ou credenciais. Timeout encerra a árvore do processo CLI.
Snapshots e sandbox de escrita reduzem interferência; omitir grader do contexto
não demonstra isolamento de leitura contra um agente malicioso. O grader Docker
separado usa rede desabilitada e código montado somente para leitura.

Não treinar neste conjunto pequeno: os requisitos existentes do loader v2
permanecem cinco famílias e 100 decisões por split. Os novos registros serão
evidência exploratória e incluirão razões explícitas de inelegibilidade. Dados
discordantes motivam uma coleta ampliada; não autorizam promoção de pesos nem
reclassificação retroativa como holdout.

## Time e revisão

Três sessões distintas `gpt-6-luna/max`, primeira rodada somente leitura:
`/root/loran_research`, `/root/loran_adversary`, `/root/codex_gateway`.
Primeiros relatórios separados antes de compartilhar conclusões. Segunda rodada
contesta o desenho; revisão final deve ser feita por alguém além do implementador.
O coordenador mantém a decisão e a integração. Nenhum revisor vota para provar
qualidade; a conclusão depende dos resultados observados.

## Pesquisa que orienta, sem provar Loran

- [BEST-Route, ICML 2025](https://proceedings.mlr.press/v267/ding25d.html):
  roteamento conjunto de modelo e quantidade de amostras apresentou economia
  nos benchmarks estudados. Motiva medir qualidade e recursos conjuntamente.
- [Smit et al., ICML 2024](https://proceedings.mlr.press/v235/smit24a.html):
  debate multiagente não superou de forma confiável alternativas sem tuning;
  mais agentes não constitui evidência de melhoria.
- [Cemri et al., 2025](https://arxiv.org/abs/2503.13657): falhas de desenho,
  coordenação e verificação são categorias distintas. Um controlador precisa
  ser avaliado sobre falhas observadas, não sobre nomes de papéis.

Os Gates A–E e a meta anterior de 4× em `loran_model/PLAN.md` não são declarados
cumpridos por este piloto nem substituídos por critérios mais fáceis.
