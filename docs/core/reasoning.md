# Raciocínio orientado à lacuna

**Especificação experimental.** A inovação candidata não é aumentar agentes; é transformar uma tarefa em requisitos de evidência e selecionar computações pelo ganho marginal esperado. Não prometer raciocínio humano, consciência ou acesso ao pensamento interno do modelo.

## Estado implementado v0.9

`ReasoningAgenda` e `AgendaRuntime` v0.4 estão preservados em `experiments/baselines/v04/brain/agenda.py`. No runtime novo, `braincore/solver.py` cria um `SolutionPlan` determinístico a partir de slots e permissões estruturadas fornecidos pelo chamador confiável. Ele lista evidências conhecidas, slots ausentes, um ID de slot essencial ainda não perguntado e checagens planejadas. Não formula a pergunta nem executa essas checagens. Um slot conhecido ou já perguntado não reaparece. A permissão só é marcada reutilizável se owner/ação/recurso/finalidade coincidirem e a validade estiver atual. Isso não prova que o slot é semanticamente correto, não executa ações, não dispensa aprovação do PC e não substitui validação do backend.

E02-pilot executa 12 casos do fixture antigo, sem partição independente. Agenda por lacuna e top-6 global empatam em exatidão e recall; não há evidência de redução de caracteres/tokens. E14 repete os três braços para alimentar a política simbólica, mas continua em amostra de treino. Ver [resultados v0.4](../research/results.md).

## Agenda cognitiva

Um requisito possui id, pergunta verificável, tipo de evidência, escopo, prioridade, dependências e estado (`open`, `supported`, `conflicted`, `unknown`, `closed`). A agenda guarda resultados externos (fatos, cálculos, testes), não cadeia de pensamento. Um quadro de evidências aceita contribuições imutáveis identificadas por operação, fonte e versão; hipóteses separadas dos fatos. Especialistas leem apenas referências pertinentes.

Exemplo: "Qual banco usar no Brain e por quê?" decompor em estado atual, requisitos de volume, isolamento, custo de migração e alternativas. Buscar estado atual; calcular custos com código; investigar alternativas; pedir Crítico apenas se decisão material; devolver recomendações condicionais. Não pesquisar marca nem estudos. O LLM pode propor a decomposição; o runtime valida e limita operações.

## Algoritmo alvo

1. Criar agenda com uma ou mais lacunas, distinguir pergunta sem memória.
2. Buscar pistas autorizadas por lacuna. Ranquear por relevância, frescor, evidência e custo de materialização; não usar uma média única de confiança sem calibração.
3. Escolher próxima operação maximizando ganho esperado de cobertura dividido por custo marginal, com cotas de tempo, tokens e profundidade. Empate estável por ID. Estimativa de ganho é hipótese, não garantia.
4. Executar operações independentes em paralelo somente se não duplicarem trabalho; dependências em DAG, chaves de idempotência.
5. Verificar se requisitos foram sustentados por fonte/cálculo válido. Contradições abrem lacunas adicionais; resultados inválidos são descartados.
6. Parar se agenda satisfeita, ganho esperado abaixo do mínimo, orçamento esgotado ou cancelamento. Diferenciar completo, parcial e abstenção. Nunca emitir certeza por falta de recursos.
7. Materializar pacote pequeno com citações e limites; revalidar autorização e versões; o compositor sintetiza. Persistir artefatos úteis apenas se permitido.

## Mecanismos candidatos

- Alocação por lacuna: garantir pelo menos uma pista por intenção antes de distribuir orçamento excedente; evita que assunto dominante suprima o secundário.
- Aprendizagem de utilidade: registrar se evidência foi usada e confirmada, não só se foi recuperada; evitar reforço circular de popularidade.
- Cache de resultados por versão, escopo e objetivo normalizado; invalidação por dependências e política. Cache de hipótese não equivale a fato.
- Verificação por ferramenta quando possível (testes, aritmética, consultas), crítica por modelo em casos ambíguos. Modelos iguais podem compartilhar erros; verificar fonte independente quando relevante.
- Escalonamento adaptativo: código -> índices/classificadores -> modelo pequeno -> modelo mais capaz -> equipe paralela, se orçamento e valor justificarem.

## Controle simbólico: aprendizado sem linguagem natural

`braincore/policy.py` implementa `PolicyIR` v1 como tabela finita de estado×ação. O estado usa somente enumerações (`single|multi`, densidade, flag temporal, flag de contradição e faixa de orçamento); ações atuais são `top3_global`, `per_gap` e `top6_global`. A API `AgendaRuntime.run_controlled` v0.4 permanece na baseline. O `BrainGate` atual não chama `StructuredPolicy`; essa política simbólica está fora do caminho E25 e não interpreta texto nem atualiza pesos durante a resposta.

O update posterior aceita objetos estruturados que declaram vir de gold determinístico, revisão humana ou ferramenta independente. O módulo não autentica quem verificou nem impede replay de um resultado; esse campo é entrada confiável e ainda não foi ligado ao gate. Calcula F1 de precisão/recall e mantém somas de qualidade, tokens e latência por estado/ação. Só aplica custo de tokens quando todos os braços elegíveis têm contagem real; tokens ausentes ficam ausentes e caracteres não os substituem. O `SolutionPlan` guarda campos estruturados, nunca cadeia de pensamento. A adaptação experimental B36 de estilo é distinta: valores tipados owner-scoped, sem texto, com limiar e expiração. Coleta em background, perfil psicológico e treino de pesos seguem fora do escopo.

Não é um modelo de linguagem treinado nem uma “linguagem de aprendizagem”. É um controlador simbólico restrito para decidir onde buscar e quanto orçamento dedicar. E14 é apenas replay descritivo em fixture conhecido; ele não mede generalização e, sem tokens do provedor, não demonstra redução de custo.

## Primeira implementação e próxima falha

O runtime v0.1 implementa busca lexical, três sementes iniciais, expansão dirigida com limite de arestas/profundidade, rechecagem de elegibilidade e pacote de referências/texto. v0.3 acrescenta distribuição determinística por lacuna; o piloto no mesmo corpus mostra 12/12 exatos tanto para per-gap quanto para top-6, contra 11/12 do top-3. Isso não demonstra ganho geral nem economia. Ainda não há planejamento de operações, concorrência, verificador semântico ou julgamento real de cobertura. O próximo teste deve usar corpus reservado, incluir falsos positivos/casos simples e manter o mesmo teto de pacote. Não ajustar ao fixture e chamar isso de generalização.

## Lacunas temporais

`ReasoningAgenda` é o nome alvo da estrutura de lacunas; `Calendar` designa agenda temporal. ClockSnapshot vem do gateway, não do Planner. Exemplos de requisitos: intervalo civil de hoje, fonte de compromissos atualizada, evento cancelado, evidência de atividade concluída. A preparação diária pode fornecer pistas antes da pergunta, mas Attention decide se a agenda ou o diário deve ser consultado. Se irrelevante, zero conteúdo de agenda no pacote. Se stale/partial, manter lacuna aberta ou responder com ressalva; nunca deduzir “livre” por ausência de dados. Referencial de entrada estável; rechecagem antes de efeitos externos. Contrato e casos em [time.md](time.md).
