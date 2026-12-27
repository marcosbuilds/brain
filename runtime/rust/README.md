# Brain Runtime Rust Lab 0.1.8

**Estado:** runtime Rust experimental de laboratório, isolado do produto.
`braincore/` continua sendo o runtime canônico; nenhum serviço de produção
importa este pacote. Brain é o runtime e o ambiente de treino/avaliação/entrega;
Loran é seu primeiro modelo e coordena agentes especialistas. Esta versão Rust
`0.1.8` é uma versão do runtime, não uma versão do Loran. **O protótipo não
inclui pesos próprios nem um artefato executável de Loran.**

O runtime recupera memórias por busca semântica e lexical, mantém objetivos e
eventos de execução em SQLite por ambiente e proprietário e expõe planos e
evidências pelo contrato NDJSON `brain-session-event-v5`. O encoder multilingual
MiniLM é congelado. O backend de linguagem configurado gera texto e raciocínio
neste protótipo; ele não é o modelo Loran.

Este protótipo controla memória, formato de plano, política de perguntas,
privacidade, orquestração de esforço e regras de evidência. `solver` e `humanizer` são
políticas compactas, não modelos treinados. `high`, `extra` e `max` fazem
chamadas sequenciais com papéis delimitados ao mesmo modelo configurado; isso
não equivale a especialistas independentes. Eventos de progresso mostram a
etapa observada e os contadores de uso que o provedor retornar.

Com `BRAIN_TASK_MEMORY_MODE=host_events`, o runtime persiste o objetivo,
solicitações recentes, passos propostos e estados informados pelo host. Após
reiniciar, o consumidor envia o mesmo `task_id` para recuperar esse estado. Um
plano não significa que uma ação aconteceu. Um evento `succeeded` exige uma
referência de evidência, fornecida pelo host. Os eventos podem ser consultados
com `task-events` e removidos com `forget-task`.

Cada mensagem pode incluir `platform_context` com `platform_id`, `version`,
instruções e skills. O runtime limita o tamanho e fixa a versão ao `task_id`
quando a memória de tarefa está ativa. O host ainda autentica `owner` e decide
aprovações e ações; o runtime NDJSON local não fornece autenticação de rede.
Uma API hospedada continua sendo trabalho futuro, usando o mesmo contrato com
identidade de tenant e chaves do provedor mantidas no servidor.

O campo opcional `effort_level` aceita `low`, `medium`, `high`, `extra` ou
`max`; se a plataforma não o enviar, o runtime usa `medium`. Os limites
agregados de saída são 512, 768, 1.536, 3.072 e 4.864 tokens, respectivamente.
`extra` tem teto de 4× medium; `max`, 6,33×. `high` usa planner, critic e
sintetizador; `extra` acrescenta especialista da tarefa; `max` acrescenta
especialista de skills e amplia os limites. Tetos somam os pedidos de saída por
etapa, mas o provedor pode usar menos; cada etapa repete parte da entrada. O
runtime valida o JSON dos relatórios intermediários e bloqueia síntese após
relatório inválido ou truncado. Esse arranjo prova o fluxo e o orçamento
configurado, não ganho de qualidade. Ainda falta avaliação pareada em tarefas
retidas. Nenhum peso próprio de Loran é treinado nesta versão.

O namespace geral é compartilhado apenas dentro do mesmo ambiente. Memória
pessoal também é limitada por proprietário; o host precisa autenticar a pessoa
antes de chamar o runtime. Para recuperação remota, registros locais são
filtrados antes da busca lexical.

O encoder usa CPU por padrão. `BRAIN_EMBEDDING_THREADS` limita threads de 1 a
64; `BRAIN_EMBEDDING_DEVICE=directml` habilita o caminho experimental no
Windows quando compilado com `--features directml`. DirectML pode enviar alguns
operadores à CPU. No recorte local de 24 perguntas do LongMemEval, DirectML
preservou MRR, Recall@10 e a primeira posição em todas as perguntas; o top 10
completo coincidiu em 23/24. O tempo medido foi 113 s contra 230 s no CPU.
Esse recorte mede compatibilidade e desempenho, não substitui a avaliação de
105 perguntas nem certifica qualidade geral.

## Executar o binário local

A partir da raiz do repositório, inspecione o modelo compilado:

```powershell
local\runtime\brain-loran\build\release\brain.exe model
```

O runtime aceita GPT, Claude, Gemini, DeepSeek e NVIDIA, além de servidores
locais com API compatível. Claude usa a Messages API; os demais usam o formato
OpenAI Chat Completions. O modo `local` restringe o endpoint ao loopback e não
encaminha `BRAIN_MODEL_API_KEY`. Exemplo com servidor local compatível:

```powershell
$env:BRAIN_MODEL_PROVIDER = "local"
$env:BRAIN_MODEL_ID = "qwen-model-id"
$env:BRAIN_MODEL_BASE_URL = "http://127.0.0.1:11434/v1"
$env:BRAIN_PRIVACY_MODE = "local_only"
$env:BRAIN_TASK_MEMORY_MODE = "host_events"
local\runtime\brain-loran\build\release\brain.exe chat local owner
```

Para provedores remotos, use `BRAIN_PRIVACY_MODE=remote_allowed` e coloque a
chave em `BRAIN_MODEL_API_KEY` no processo. O runtime não a grava. O encoder
precisa estar no caminho fixado mostrado por `brain doctor`; o binário não baixa
os pesos automaticamente.

## Evidência desta versão

`cargo fmt -- --check`, `cargo clippy --all-targets -- -D warnings` e
`cargo test` passaram; a suíte tem 59 testes. O binário de release compila em
`local/brain/runtime/brain-loran/build/release/brain.exe`.

O contrato de etapa aceita valores JSON não nulos dentro de listas limitadas,
serializando-os em texto compacto; itens nulos, campos desconhecidos, listas
excessivas e respostas truncadas continuam bloqueando a síntese. Com o Gemini,
uma pergunta de calibração completou `medium` em uma chamada e `max` em cinco;
as cinco etapas `max` terminaram com `stop`. Esse caso específico valida o fluxo
e a resposta sobre tetos, não comprova ganho geral de qualidade nem pesos próprios
do Loran. `max` registrou 8.923 tokens de entrada e 1.374 de saída porque cada
etapa repete parte do contexto. Em outra repetição, uma etapa retornou um relatório
que o validador rejeitou; a síntese foi bloqueada. Uma execução aprovada não prova
confiabilidade geral do formato produzido pelo provedor.

O smoke controlado de continuidade usa um backend falso local e dois processos:
o runtime propõe uma ação, o segundo processo registra a evidência do host,
recupera o objetivo original e responde com essa evidência. O teste também
envia `max` na primeira sessão e omite o campo na segunda, verificando a
recuperação do objetivo e o padrão `medium`. O banco termina com dois eventos.
Isso verifica contratos e persistência, não qualidade de um modelo de
linguagem.

Um smoke anterior de seis turnos com Gemini não provou pesos do Loran e expôs
uma identificação incorreta do runtime como modelo. O manifesto, o prompt e o
contrato de sessão foram corrigidos para separar `runtime_id`,
`language_model_id` e o estado dos pesos de Loran. Um diálogo sintético
separado de 25 turnos fez 25 chamadas e recuperou `ORBIT-7421` após 24 mensagens
de distração, ignorando três códigos parecidos. Esse é um único recorte de
memória episódica, não um benchmark geral. Os relatórios ficam em
`local/brain/runtime/brain-loran/` e não incluem credenciais.

O próximo gate está no manifesto: cenários retidos de continuidade e uma
comparação pareada de esforço com repetição e pontuação independente. Precisamos
medir falsas alegações de conclusão, vazamentos, efeitos duplicados, estado
após reinício, tokens, latência e custo. Loran continua sem pesos próprios
treinados; os estágios de agente pertencem ao runtime e chamam o backend
configurado.

O comando `session` aceita um evento JSON por linha. Exemplo da primeira etapa:

```powershell
@'
{"type":"user_message","task_id":"task-demo","text":"Abra a página solicitada no navegador.","effort_level":"medium","platform_context":{"platform_id":"web","version":"lab.1","instructions":"Use o navegador isolado da plataforma.","skills":[]}}
{"type":"end_session"}
'@ | local\runtime\brain-loran\build\release\brain.exe session lab owner session-1
```

O host executa o plano e, ao retomar o processo, envia um `host_execution_event`
com o mesmo `task_id`, `action_id`, `source_sequence` crescente e evidência se
teve sucesso. Para inspecionar e apagar a continuidade:

```powershell
local\runtime\brain-loran\build\release\brain.exe task-events lab owner task-demo local
local\runtime\brain-loran\build\release\brain.exe forget-task lab owner task-demo
```

## Avaliação de recuperação

Na raiz do repositório, o comando abaixo reproduz a fatia selecionada do
LongMemEval-S. Para avaliar o arquivo local completo, remova os parâmetros de
amostragem.

```powershell
cargo run --manifest-path runtime/rust/Cargo.toml --release --bin loran_retrieval_eval -- --sample-modulus 5 --sample-remainder 2 --output local/brain/runtime/brain-loran/loran-v012-longmemeval-r2.json
```

O runner usa o caminho híbrido de recuperação e compara resultados com ranking
semântico exato, BM25 e fusão de ranks. Registra o hash do dataset, intervalos
bootstrap pareados e a taxa de fallback de busca exata. O benchmark não envia
texto à NVIDIA e não treina nem ajusta parâmetros.

### Reexecução local registrada em 24/12/2026

Um binário local `loran_retrieval_eval.exe` avaliou 105 perguntas selecionadas
entre 500 entradas de `longmemeval_s_cleaned.json` (SHA-256
`d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`):

| Métrica | Híbrido | BM25 lexical | Baseline semântica exata |
|---|---:|---:|---:|
| MRR | 0,902 | 0,912 | 0,715 |
| Recall-any@10 | 0,981 | 0,990 | 0,943 |
| Recall-all@10 | 0,933 | 0,895 | 0,781 |

O intervalo bootstrap de 95% para a diferença de MRR entre híbrido e baseline
semântica exata foi `[0,131; 0,250]`. Para híbrido menos BM25, foi
`[-0,060; 0,039]`, que inclui zero; esta amostra não demonstra vantagem de MRR
sobre o lexical. O fallback exato ocorreu em 18,1% das consultas.

O executável local está em `local/brain/runtime/brain-loran/build/release/` e tem
SHA-256 `46334cd3aab55d374f31a616a2e4cbf8103cf80880e933d74d993eebca370d66`.
O relatório reexecutado, `local/brain/runtime/brain-loran/loran-v012-longmemeval-r2-rechecked.json`,
tem SHA-256 `8db87cec4d683195d1504344294079fe57bb636b3f6cd2638e10307c6e79fbcd`.

**Limite de proveniência:** o executável avaliado foi compilado em 23/12/2026,
antes da alteração observada em `src/main.rs` em 24/12. `cargo` não estava
disponível no `PATH` para recompilar a fonte neste ambiente. Portanto, os
números identificam esse artefato local e não certificam a fonte atual. O
benchmark cobre recuperação em inglês; não mede geração de respostas nem
estabelece qualidade em português.

`src/bin/research_ranker.rs` é outro utilitário de pesquisa que ajusta um
pequeno ranking por consulta. O Brain Runtime não o carrega e esta versão não
inclui pesos do modelo Loran.
