# E31 — terminal experimental do Brain

## Estado desta execução

O terminal chama o `BrainGate` e o `BrainTeam` localmente e envia o pacote
resultante ao cliente NVIDIA já usado pelo backend. URL base e chave vêm da
configuração do backend; o laboratório só aceita o host NVIDIA por HTTPS. O
modelo padrão é `nvidia/nemotron-3.5-lightning-30b-a3b`, com opção de selecionar
outro modelo via `BRAIN_MODEL_ID`. Não há inicialização de Qwen
local nem fallback para outro provedor.

O Nemotron Ultra configurado pelo backend apareceu no endpoint `/models`, mas
uma solicitação de chat recebeu HTTP 400: a função de inferência daquele modelo
estava degradada. O modelo Lightning respondeu ao teste sintético em 3,7 s
(medição única, com até 512 tokens permitidos). O teste de ponta a ponta pelo
terminal, com BrainGate e BrainTeam, também retornou resposta; o processo
completo levou cerca de 5 s. O raciocínio fica desligado apenas nessa chamada
do laboratório. Essas medições únicas comprovam o caminho da API, não uma
comparação de velocidade estatisticamente válida. A configuração do modelo do
backend não foi alterada.

O terminal mantém a conversa na memória do processo. Para dar continuidade ao
diálogo, ele envia à NVIDIA a mensagem atual, até oito mensagens recentes e o
contexto tipado que o Brain preparou. Não grave a resposta ou o prompt bruto em
arquivos de evidência. Isso é um experimento remoto opt-in, não uma configuração
de privacidade adequada para produção.

## Evidência do experimento de atribuição MSC

O terminal carrega o artefato ONNX que consta no registro do experimento MSC. Ele
confere os hashes do cabeçote, encoder, tokenizer e contrato de features e usa
`CPUExecutionProvider`. O gerador de conversa é o Nemotron; o cabeçote de atribuição não é um
LLM e não compõe respostas.

O primeiro par do holdout MSC executou inferência de verdade:

| Rótulo | Score | Limiar | Resultado |
|---:|---:|---:|---|
| 1 | 0,516 | 0,201 | correto |
| 0 | 0,416 | 0,201 | falso positivo |

Ambos os exemplos receberam classificação positiva. O resultado comprova que
os artefatos registrados foram carregados e executados; dois exemplos não
validam qualidade geral, conhecimento factual ou memória em português. O
relatório agregado `local/brain/data/brain-lab/memory-attribution-terminal-inference.json` não
contém os textos do holdout.

## Limites

- O perfil Chrome usa diretório isolado e DevTools em loopback. A página aberta
  ainda tem acesso à rede; o modelo não controla o navegador nesta versão.
- Não há conexão com WhatsApp, Instagram, backend de produção, frontend ou
  serviços publicados.
- Os pacotes `maintainer` e `codigo-limpo` são skills de engenharia. Não
  representam conhecimento geral nem comportamento de atendimento.
- O ledger de correções registra skills comportamentais revisadas, com matriz
  de regressão por plataforma. Um registro global fica inativo até todos os
  casos exigidos passarem com referência de evidência.
- Conhecimento geral factual ainda não tem um fluxo dedicado de correção,
  fontes, validação e recuperação. Isso deve ser uma camada separada das skills
  comportamentais e da memória pessoal.
- O runtime permanece experimental; nenhuma rota de produção foi alterada.

## Verificação local

- Suíte do Brain: 116 testes passaram.
- Protocolo de atribuição MSC: 7 testes passaram.
- Execução de ponta a ponta: o terminal carregou o cabeçote de atribuição com hashes
  conferidos, consultou a API NVIDIA e respondeu a um pedido sintético.
- Conversa e prompt de verificação foram sintéticos; nenhum texto foi gravado
  no relatório agregado do experimento MSC.
