# Experimento MSC de atribuição de memória

Experimento arquivado de uma tarefa estreita. O cabeçote estima se um fato
candidato pertence à persona do falante no protocolo MSC. **Não é Loran**: não
coordena agentes, não decide esforço, não escreve respostas e não autoriza
ferramentas.

## Implementação e dados

O encoder MiniLM de 384 dimensões permanece congelado. A parte treinada é um
cabeçote logístico binário em NumPy, exportado para ONNX; não houve fine-tuning
do encoder nem treino de um modelo de linguagem. A entrada combina o embedding
do histórico e fala atual, o embedding do fato candidato, diferença absoluta,
produto elemento a elemento e similaridade cosseno. O contrato completo está em
[`FEATURE_CONTRACT.json`](FEATURE_CONTRACT.json).

O corpus é o Multi-Session Chat (MSC), em inglês e com role-play. O teste
congelado contém 501 conversas e 22.492 pares balanceados artificialmente.
Conversas, não pares, foram separadas entre treino, validação e teste.

## Resultado e limite

No teste MSC, a seed registrada obteve F1 **0,7133**, contra **0,6687** para a
similaridade cosseno; o ganho agrupado por conversa foi **0,0446**, IC 95%
**[0,0365; 0,0529]**. As outras duas seeds também superaram o baseline neste
recorte. Isso sustenta somente o resultado de atribuição de persona no MSC;
não demonstra memória em português, coordenação de agentes, qualidade de
conversa, isolamento de produção ou vantagem de Loran.

O registro e os hashes do bundle ficam em
[`model-registry.json`](model-registry.json). Os dados e artefatos estão em
`local/` e não são parte de deploy.

## Reproduzir

Execute a partir da raiz de Brain com o ambiente Python do projeto ativo:

```powershell
python -m unittest discover -s experiments\evaluations\memory_attribution -p test_protocol.py -v
python -m experiments.evaluations.memory_attribution.train --data local\brain\data\memory-attribution\msc --output local\brain\models\memory-attribution\exp-msc-temporal-v1 --encoder-cache local\brain\runtime\fastembed-cache --batch-size 512 --bootstrap-samples 2000
```

O treino abre o teste depois de congelar seleção, thresholds e três seeds com
`train`/`valid`. Não use este experimento para afirmar que o modelo neural de
coordenação Loran está treinado.

Fontes: [artigo ACL do MSC](https://aclanthology.org/2022.acl-long.356/),
[página de dados ParlAI](https://parl.ai/projects/msc/) e
[model card do encoder Qdrant](https://huggingface.co/Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q).
