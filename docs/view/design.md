# Brain View

Direção visual solicitada, especificação proposta. As duas artes conceituais em `art/overview.png` e `art/interior.png` são estudos de atmosfera com visão geral e interior. Não são assets de malha 3D, interface final ou prova de funcionamento.

## Marca conceitual para vídeo

![Proposta de marca conceitual do Brain](../../art/brain-mark-concept-proposal.png)

`../../art/brain-mark-concept-proposal.png` é uma proposta visual para comunicação em vídeo: quatro formas independentes conectadas por poucos caminhos representam, como metáfora gráfica, os planos de memória, execução, regulação e projeção descritos em [architecture.md](../core/architecture.md). Não é uma logo oficial aprovada, um cérebro anatômico, uma interface nem evidência de integração do Brain em produção. Mantenha o arquivo separado da marca, do símbolo circular e do personagem do produto hospedeiro.

Preto #050505, creme ósseo #F4EBDD, terracota #B96B4E, petróleo #4B7B87, pigmento aquarelado e teia cósmica. Volumes orgânicos, não cartões flutuantes; pontos agregados por zoom; filamentos seguem relações efetivas. Volume/densidade representam quantidade e agrupamento de dados permitidos, não inteligência, qualidade ou status social. Brain vazio é legítimo. Não premiar captura excessiva.

## Interação

Desktop web e Windows: canvas 3D central com orbit/pan/zoom, pesquisa/filtros, painel de detalhe, adicionar nota/instrução/fonte/compartimento, revisão e correção. Conectores mostram escopo e estado, segredos fora da projeção. Mobile: miniatura ou 2D opcional, lista e busca prioritárias, mesmos direitos de editar/excluir/revogar. Alternativa textual completa e movimento reduzido em todas as superfícies.

## Eventos e dados

Contrato futuro de projeção: snapshot com versão, agrupamentos autorizados, nós agregados, arestas, tipo e estado; eventos `source.changed`, `engram.confirmed`, `retrieval.selected`, `job.started/completed/failed`, `policy.revoked`. Eventos são operacionais reais, sem expor cadeia privada de pensamento. Animação não simula agente ativo. Não revelar contagens de registros proibidos. Inspector mostra fonte, fragmento e motivo operacional resumido, não a cadeia interna do modelo.

## Performance

LOD por zoom, layout estável, paginação/subgrafo por demanda, limite de partículas, redução de efeitos em hardware fraco. Validar WebGL/WebGPU conforme compatibilidade, possível componente web comum em Windows. Medir p95 frame time, memória GPU/CPU, bateria, tempo até interação; propor 30 fps como mínimo de laboratório em dispositivos-alvo, não garantia. Fallback lista funcional quando GPU falhar. Nenhum renderizador implementado; primeiro protótipo usa dados sintéticos e projeção derivada do mesmo contrato de memória.

## Projeção temporal (proposta v0.2)

Adicionar controle de tempo com hoje, próximos compromissos e passado, sem transformar o cérebro em calendário flutuante. Eventos elegíveis aparecem como núcleos ou órbitas temporais ligados a Engrams; distinguir previsto, confirmado, cancelado e ocorrido por estado e texto acessível, não somente cor. Atividades passadas sem evidência não aparecem como concluídas. Timeline/diário com fonte e precisão temporal; mostrar fuso e estado de sincronização quando relevante. Desktop e mobile oferecem lista cronológica, busca e controles de privacidade equivalentes. Snapshot stale/partial aparece como tal; nenhuma animação de preparação fictícia. Conteúdo pessoal só no escopo autorizado. Implementação visual ainda pendente.
