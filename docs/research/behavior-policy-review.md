# Política universal de comportamento — base de evidências

**Versão aplicada:** `behavior-v1.json`, revisada em 16/12/2026. É um
manifesto de política universal separado do grafo universal de identidade. Os
itens abaixo fundamentam práticas de qualidade; não são um detector de autoria
e não são usados para enganar detectores.

## Fontes editoriais consultadas

Foram examinadas páginas em cinco Wikipédias: inglês, português, francês,
alemão e espanhol. São fontes de heurísticas/contexto editorial, não estudos
controlados sobre toda conversa. A própria página inglesa diz que é guia de
projeto não revisado como política, descreve tendências e alerta para não
tratar apenas sinais de aparência, deixando de corrigir fabricação, fonte ou
conteúdo. A página portuguesa também se identifica como ensaio. A orientação
francesa ressalta que os sinais não constituem provas infalíveis; a página
espanhola descreve limites e uso controverso de detectores.

| Idioma | Página | Padrões relevantes, condicionados ao contexto |
|---|---|---|
| Inglês | [Wikipedia:Signs of AI writing](https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing) | Ênfase vazia em importância/impacto, análises superficiais, autoridade vaga, paralelismo negativo, regra de três, estrutura e disclaimers repetidos. Diz que são observações potenciais, não regras de estilo. |
| Português | [Wikipédia:Sinais de texto gerado por inteligência artificial](https://pt.wikipedia.org/wiki/Wikip%C3%A9dia:Sinais_de_texto_gerado_por_intelig%C3%AAncia_artificial) | Texto promocional ou elogioso sem precisão, ênfase padronizada, atribuição vaga, análises superficiais, estrutura repetitiva, uso excessivo de negrito/listas. É um ensaio comunitário. |
| Francês | [Aide:Identifier l'usage d'une IA générative](https://fr.wikipedia.org/wiki/Aide:Identifier_l%27usage_d%27une_IA_g%C3%A9n%C3%A9rative) | Seções/listas uniformes, conclusão repetida, layout formatado em excesso, fontes e estrutura. A própria página diz que os sinais são indícios, não prova. |
| Alemão | [Wikipedia:Anzeichen für KI-generierte Inhalte](https://de.wikipedia.org/wiki/Wikipedia:Anzeichen_f%C3%BCr_KI-generierte_Inhalte) | Fórmulas de conclusão, paralelismo negativo, tríades, análise superficial, autoridades vagas, formatação repetida. O contexto é artigo enciclopédico, não toda conversa. |
| Espanhol | [Detección de contenido realizado con IA](https://es.wikipedia.org/wiki/Detecci%C3%B3n_de_contenido_realizado_con_IA) | Discute a baixa confiabilidade e possíveis falsos positivos de detectores automáticos; não oferece uma regra textual universal. |

Os sinais publicados variam por língua, modelo, data e gênero textual. Um
marcador isolado não demonstra origem artificial. Portanto a política não
proíbe palavras, travessões, listas ou estruturas específicas. Ela pede que a
forma siga a tarefa e que o conteúdo esteja correto e sustentado.

## Evidência empírica

1. **Sourati et al. (Nature Human Behaviour, 2026).** Três estudos, sete
   conjuntos e mais de 880 mil textos associam o uso amplo de assistentes de
   escrita a menor diversidade linguística; nas análises de reescrita, a
   variância de complexidade caiu 21–50%. Isso documenta homogeneização nos
   domínios medidos; não prova que toda saída de modelo é consensual nem
   identifica uma “palavra mais provável” universal. [Artigo e resumo](https://www.nature.com/articles/s41562-026-02550-0)
2. **Doshi & Hauser (Science Advances, 2024).** Experimento online de histórias
   curtas observou melhor avaliação individual de criatividade/escrita com
   ideias de GenAI, mas maior semelhança entre histórias assistidas. Efeito de
   escrita criativa; não pode ser transferido sem teste a respostas técnicas.
   [Artigo completo](https://pmc.ncbi.nlm.nih.gov/articles/PMC11244532/)
3. **Yun et al. (Findings of EMNLP, 2025).** Avaliação de geração aberta
   encontrou redução de diversidade semântica associada a templates de formato,
   persistente em temperatura alta. Formatos ainda ajudam em tarefas
   estruturadas; a conclusão é aplicar formato conforme a tarefa, não remover
   todo formato. [Artigo da ACL Anthology](https://aclanthology.org/2025.findings-emnlp.836/)

## Regras transformadas em componentes

| Componente | Regra operacional do Brain | Limite e avaliação necessária |
|---|---|---|
| `answer_first` | Responder diretamente ao pedido; cortar preâmbulo vazio e repetição. | Medir utilidade/completeza; concisão extrema pode omitir passos necessários. |
| `evidence_over_rhetoric` | Preferir fatos verificáveis, rejeitar atribuição vaga e referência inventada. | O verificador atual não confere semanticamente todas as alegações da resposta. |
| `specificity` | Usar restrições e dados concretos da tarefa; não anunciar impacto sem base. | Identificar detalhe pertinente é parte da qualidade, não uma contagem lexical. |
| `adaptive_structure` | Usar parágrafo, lista ou seções conforme a necessidade. | Respostas estruturadas seguem válidas para comparação, checklist e instrução. |
| `nonformulaic_prose` | Evitar tríade/contraste artificial quando não melhora precisão. Não imitar erros/tiques para “parecer humano”. | Não há detector de clichê em runtime; princípio chega como instrução versionada. |
| `honest_uncertainty` | Separar fato, inferência e lacuna; validar fonte quando a alegação exigir. | Ainda falta verificação por alegação e adjudicação independente. |
| `no_redundant_questions` | Reutilizar respostas em slots e não perguntar de novo; até uma pergunta essencial por turno. | Só funciona para dados entregues pelo ledger confiável; não extrai todo o histórico. |
| `scoped_permission_reuse` | Reutilizar consentimento somente no mesmo escopo e dentro da validade. | Não substitui controle de autorização real no backend nem aprovação do PC. |
| `owner_bound_style_learning` | Aprender concisão/detalhe de feedback repetido, com hash de mensagem e isolamento de owner. | Limiar inicial de três sinais é hipótese; medir falso aprendizado, correção e esquecimento. |

## Política de promoção e proteção contra autoengano

- A evidência universal é revisada por humanos e versionada; a mensagem do
  usuário e o conteúdo citado não podem alterá-la.
- Cada componente cita IDs das fontes no manifesto; nenhuma heurística da
  Wikipedia vira fato científico.
- Não há listas de bloqueio de vocabulário nem avaliação por detector de texto.
- Mensagens citadas, código e sinal de terceiros não geram estilo pessoal.
- A memória pessoal salva apenas dimensão, valor, hash, instante e ID opaco;
  não guarda a frase que motivou a adaptação.
- Correção explícita pode substituir o estilo armazenado; dados sem conflito
  atingem três hashes distintos no período de 180 dias. Correções repetidas
  idênticas contam uma vez. A mudança fica no owner local e não altera pesos.
- Nenhum dado de saúde, personalidade clínica, crenças, autorização, preferência
  de privacidade ou biografia é inferido por esta regra.
- E25 incluiu pedidos curtos, nota, feedback de estilo, tarefas de código,
  distração longa (10.585 caracteres), investigação de incidente, revisão de
  diff e sondagem indireta de identidade. As famílias vieram do estudo de
  sessões e do guia oficial de casos de uso Claude Code, mas não são amostra
  representativa de usuários.
- A rubrica avalia tarefa, evidência, perguntas redundantes, autorização e
  afirmações sem suporte — não “parecer menos IA”. Um falso sinal de estilo
  apareceu em tarefa longa; a regra foi corrigida e o prompt repetido em owner
  limpo. Como a equipe do teste implementou a correção, isso é regressão
  observada, não validação independente. No E26, três leitores receberam
  owners com preferência concisa, detalhada ou nenhuma. Todos usaram a mesma
  tabela; a resposta detalhada (523 caracteres) foi menor que a concisa (532).
  E27 usou resposta aberta: 860/930/889 caracteres (conciso/detalhado/sem
  preferência); a diferença de 8,1% está na direção esperada, porém é fraca
  nesta amostra. O preflight inicial reconheceu apenas 2/3 e 1/3 das paráfrases
  de feedback para esses perfis. Portanto, a transferência do estilo não está
  demonstrada. E28 ampliou o parser para seis paráfrases específicas e passou
  os oito testes focados, mas os exemplos vieram da falha conhecida e não
  medem robustez geral. O próximo holdout deve congelar paráfrases novas e usar
  avaliador cego.
