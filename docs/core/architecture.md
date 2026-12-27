# Arquitetura cognitiva

**Escopo:** esta página descreve subsistemas e hipóteses do runtime Brain em pesquisa; não define o objetivo completo de uma implantação. Brain é o runtime e o ambiente para treinar, avaliar e entregar modelos. Loran é seu primeiro modelo e coordena agentes especialistas. Os componentes de memória, regras e recuperação descritos aqui são capacidades candidatas do runtime; só fazem parte da solução final se ajudarem Loran e os agentes a melhorar qualidade ou velocidade em tarefas reais.

**Hipótese**, exceto invariantes em decisions.md. Os rótulos v0.x abaixo identificam fases históricas de implementação, não um modelo treinado, uma reprodução biológica ou versões de Loran.

## Diferencial a testar: computação orientada à lacuna

RAG retorna documentos parecidos. Um agente tradicional pode ler, refletir e consultar novamente. Nossa hipótese combina (1) pistas pequenas, (2) agenda explícita de requisitos de evidência, (3) execução limitada de especialistas, (4) passagem de referências verificáveis, (5) consolidação e invalidação temporal. Não alegamos que componentes isolados sejam novos. O objetivo é obter mais respostas corretas por dólar e menor exposição de dados.

```
Entrada autorizada -> percepção -> candidatos -> revisão/commit -> repositório
                                                                |
Solicitação -> atenção -> agenda de lacunas -> memória/index/grafo
                               |                   |
                               +-> operações -> evidências
                                       ^          |
                                       +-- verificar lacunas
                                                  |
                                      pacote mínimo -> Loran
                                                  |
                                     resultados observáveis -> manutenção
```

Quatro planos independentes: memória (fatos, origem e relações), execução (agenda, operações, limites), regulação (autorização, orçamento, consistência), projeção (Brain View). Nenhum cliente escreve políticas. Nenhum agente recebe credenciais de outros serviços. O armazenamento é canônico, índices são reconstruíveis, visualização é derivada.

## Protótipo Rust separado

runtime/ contém um protótipo de pesquisa independente em Rust. Ele não define a arquitetura ativa, não é consumido pelo terminal experimental e não está conectado ao backend. A implementação Python de referência permanece em braincore/.

## Caminhos

**Leitura**: autenticar no gateway futuro, determinar proprietário e finalidade, delimitar escopos, construir agenda, recuperar pistas, expandir somente relações autorizadas e úteis, materializar evidências, avaliar lacunas, verificar novamente versões/política, compor. Se não houver evidência, responder sem memória ou reconhecer ausência.

**Escrita**: evento autorizado -> deduplicação -> extração de candidatos -> classificação -> detecção de segredo -> política de confirmação -> commit transacional -> índices/visualização. Os especialistas propõem, o serviço de commit valida. Nunca usar texto gerado como verdade sem fonte. Job de ingestão não tem acesso a outras contas.

**Manutenção**: trabalhos pequenos, idempotentes, limitados por orçamento diário, disparados por eventos; consolidação não apaga fonte. Revogação incrementa versão de política e cancela trabalhos dependentes; revalidar antes do envio e commit. Em produção, usar filas duráveis e outbox transacional; não implementado.

## Separação de estados

Sessão efêmera: objetivos, requisitos, referências, candidatos, artefatos e resultados. Conhecimento durável: fatos e fontes autorizadas, versões, relações, instruções confirmadas. Telemetria: ações, duração, IDs permitidos, contadores e estados; não armazenar cadeia de pensamento. Identidade: fornecida por camada externa, não faz parte do Brain.

## Escala

Começar em processo único e SQLite. O protótipo varre registros permitidos, portanto cresce aproximadamente com o corpus e não é arquitetura de produção. Depois testar PostgreSQL com filtros/índice textual e pgvector, índices por partição, vizinhança limitada e fila. Banco de grafos separado só com vantagem medida. Contrato lógico deve sobreviver à troca de infraestrutura.

## Tempo como infraestrutura transversal (v0.2–v0.4)

[Temporal Runtime](time.md) atravessa os quatro planos existentes, não cria outra autoridade de memória. Clock fornece o referencial ao gateway; Calendar e Diary consultam ou propõem registros versionados; Temporal Context materializa referências sob demanda. Agenda cognitiva recebe lacunas temporais apenas quando necessárias. A preparação por gatilhos é hipótese e respeita B12/B15; fallback síncrono obrigatório. O cache não substitui o serviço de commit/autorização.

Na implementação atual, ClockSnapshot, revisões locais de evento/diário, TemporalSnapshot de referências e cache efêmero estão em `braincore/temporal.py`. A agenda antiga permanece em `experiments/baselines/v04/brain/agenda.py`; a política simbólica está em `braincore/policy.py`. São protótipos locais com chamador confiável e fixtures sintéticos. O módulo temporal não está conectado ao BrainGate. Coverage/sync real, revalidação pelo gateway, cache persistente e preparação em background continuam pendentes.

## Substrato associativo v0.6 (experimento)

O caminho de memória estruturada implementado em `braincore/graph.py` usa tabelas
SQLite de nós e arestas. Cada aresta tem proprietário, sujeito, predicado
tipado, objeto, confiança, instante observado, janela de validade, estado e
referência opaca da evidência. O caminho não grava frases de conversa, resumos
em Markdown ou texto livre nos nós. A fonte original permanece fora do grafo;
uma camada autorizada poderá resolver a referência se uma resposta precisar
de citação ou revalidação.

O fluxo experimental ativo é `mensagem atual -> parser/encoder -> conceitos e
candidatos -> recuperação limitada por proprietário/tempo/relação -> plano de
solução -> equipe determinística -> triplas JSON + relatórios -> adaptador do
modelo leitor`. Os glossários são descrições curtas da ontologia, não histórico
de usuário. Uma ambiguidade pode ativar mais de um conceito; nenhuma dessas
ativações, isoladamente, é fato.

O perfil persistente é uma rede de preferências, metas e restrições por
proprietário. Fatos e preferências persistentes permanecem `candidate`; o grafo
exige confirmação explícita antes de promovê-los. A exceção B36 aprende apenas
estilo de resposta de baixo risco após correções distintas repetidas e em uma
tabela owner-scoped sem prosa. O estado emocional atual é separado de
preferência estável e recebe validade curta. Correções
fecham a validade anterior, preservando a consulta histórica. Isso segue o
contrato atual de consentimento da memória pessoal. `ConversationIngestor` já
converte o turno efêmero em candidatos tipados com hash de origem e versão do
parser; o vocabulário de regras permanece limitado e não resolve entidades,
eventos e datas em diálogo livre com qualidade medida.

## Memória de escopo legado, memória pessoal e equipe local (v0.9)

**Nota de legado:** a implementação v0.9 usava `UniversalMemory` em um banco
SQLite dedicado, separado do grafo pessoal. O manifesto fechado mantinha uma
persona e uma associação de implantação. O namespace era reservado; a API do
grafo rejeitava escritas e gatilhos SQLite bloqueavam insert/update/delete após
a instalação. Cada leitura revalidava o manifesto e o conjunto exato de fatos.
Esses fatos não pertencem ao contrato independente do Brain. O código e os dados
da memória universal ainda precisam de migração antes de o runtime corresponder
integralmente a esta fronteira.

Na implementação de legado, o leitor recebia JSON com `universal_read_only` e
`personal_owner_scoped` em campos separados. A política comportamental ficava
em manifesto versionado independente do grafo de fatos. O histórico não era
serializado para o grafo. `ConversationIngestor` examinava a entrada atual;
referências persistidas continham hash, hora, parser e proprietário, sem a frase
original. Preferências ficavam como candidatas e estados emocionais tinham
validade curta. Memória pessoal não era copiada para a parte universal.

`BrainTeam` executa oito papéis locais determinísticos antes da composição:
proteção/prioridade, afeto, razão/tarefa, seleção de competência, recuperação
universal, recuperação pessoal, memória candidata e verificação. Os papéis
locais recebem campos estruturados; o texto do pedido segue ao compositor
depois do gate. Um caminho E29 separado pode chamar, sob demanda, três
especialistas NVIDIA com entradas temporárias e saídas fechadas por allowlists.
Ele não roda no `BrainGate`, não grava memória e não autoriza ferramentas. Os
oito papéis locais não são oito modelos ou processos autônomos.

As competências ficam em `braincore/skills.py`, associadas por IDs exatos de
tarefas locais. O roteador remoto só escolhe entre competências já ativadas
pelo Brain ou `none`. O revisor de plano só pode devolver fatos, checagens,
slots e áreas presentes no turno; o crítico só pode usar códigos e referências
permitidos. O cliente do modelo final pertence ao host e deve ser acessado por
um contrato neutro, versionado e configurado pelo chamador. E29 continua um
runner de laboratório específico de provedor, exige execução explícita e envia
apenas fixture sintético; não define o contrato de integração do Brain.

No caminho legado, o adaptador acrescentava uma regra de apresentação e validava
a saída para bloquear alguns rótulos explícitos. O detector era baseado em
padrões e não cobria paráfrases semânticas; essa política de persona não é um
controle geral do Brain e deve sair do runtime independente.

Essas mudanças fazem o armazenamento compartilhado ser um grafo com escopo
fechado, não uma coleção de arquivos de conversa. Ainda não implementam
consolidação longitudinal automática, ingestão aberta completa ou ganho
comprovado por volume de dados. Uma preferência pessoal segue dependendo de
evidência e confirmação; mais dados podem aumentar custo de ingestão e consulta,
e os limites de busca precisam ser medidos.

“Reptiliano, límbico e neocórtex” serão usados somente como metáfora de três
funções que cooperam: prioridade/proteção (risco, urgência, privacidade),
estado afetivo e metas/razão executiva. Não serão três cérebros artificiais
independentes. A hipótese das camadas anatômicas triúnicas é rejeitada pela
neurociência contemporânea; redes funcionais descritas como sobrepostas e
dinâmicas dão uma analogia de software mais segura.

O runtime Python ativo está em `braincore/`. O antigo `core.py`, Store,
recuperação associativa textual, agenda e IR ficam em
`experiments/baselines/v04/`; não são importados pelo runtime atual.
E16/E17 seguem executáveis como comparação. Nenhum banco histórico local foi
migrado. `braincore/temporal.py` mantém registros de fonte de agenda/diário em
repositório separado e não está ligado ao `BrainGate`.
