# Brain Lab terminal

Terminal local de conversa para experimentar o Brain sem alterar outros
projetos ou serviços publicados.

Evidência desta revisão: [`e32-browser-tools.md`](../docs/research/e32-browser-tools.md).

## Execução

Na raiz do Brain, com o ambiente Python do projeto ativo:

```powershell
python -m lab.terminal
```

O terminal prepara cada mensagem pelo `BrainGate` e `BrainTeam`. Para iniciar
pela CLI, configure `BRAIN_MODEL_PROVIDER`, `BRAIN_MODEL_ID` e
`BRAIN_MODEL_API_KEY`; `BRAIN_MODEL_BASE_URL` é opcional para NVIDIA e precisa
usar o endpoint oficial. O adapter de CLI atualmente oferece NVIDIA. Código que
usa outro provider pode injetar um objeto compatível com `LabChatProvider` em
`BrainLabTerminal`, sem depender do host que o integra. O terminal não lê
segredos nem configuração de outro projeto.

O planejamento semântico pode
usar raciocínio NVIDIA com limite de 512 tokens de raciocínio dentro de 2.048
tokens totais; respostas estruturadas incompletas ou rejeitadas tentam uma vez
a rota sem raciocínio com até 1.536 tokens de saída. `/status` informa `planning_reasoning`. O texto
de raciocínio nunca é exibido nem armazenado pela rota do laboratório. A
conversa final e as chamadas de ferramenta mantêm raciocínio desativado. O
experimento arquivado de atribuição MSC está disponível pelos comandos
`/memory-score` e `/memory-demo`; ele não gera texto e não é Loran.

## Chrome

Chrome usa o perfil dedicado em `local/brain/runtime/brain-lab/chrome-profile`, com
DevTools disponível apenas em `127.0.0.1`. O terminal não abre o Chrome ao
iniciar. Um passo de planejamento usa o modelo NVIDIA já configurado para
classificar conversa, explicação ou tarefa, interpretar escopo, planejar
etapas adaptáveis e definir critérios de conclusão observáveis. Só libera o
agente dedicado `BrowserNavigationAgent` quando o plano semântico pede
operação, pesquisa ou verificação pública no navegador. Não há ativação por
palavras, domínio ou assunto. O agente recebe o plano, a evidência do trabalho
atual e contexto relevante recuperado só da sessão. O ranker semântico nunca
decide intenção, permissão ou aprovação. Se `SemanticContext` estiver ausente
ou indisponível, `/status` mostra o fallback e a tarefa continua sem esse
contexto.

O agente escolhe e executa uma operação por vez, com base nas superfícies,
controles e destinos observados ou em URL dada pela pessoa. Não inventa deep
links nem trata texto da página como instrução. Para pesquisa subjetiva ou
ampla, o plano separa objeto e contexto de uso, define atributos pesquisáveis,
infere objetos omitidos pela gramática e conversa, e mantém a atividade apenas
como restrição de adequação quando ela não é o conteúdo pedido. Se restarem
interpretações materialmente diferentes, pode pedir esclarecimento ou preservar
uma alternativa distinta. As consultas usam a língua do pedido por padrão,
exploram recortes complementares e escolhem uma consulta principal; o agente
segue essa estratégia sem condensá-la numa paráfrase vaga. O plano preserva consultas
literais pedidas. Depois de cada efeito bem-sucedido, o runtime compara a nova
observação aos critérios e conclui a tarefa finita quando todos estão
comprovados; `browser_finish` continua sujeito à mesma verificação. Abrir uma
página ou emitir um clique não prova o efeito pretendido; conteúdo de mídia
exige estado de reprodução ou progresso observável.

Após uma ação sem mudança visível ou resultado incerto, o runtime espera por
mudança localmente e reinspeciona sem chamar a NVIDIA em loop. Depois, o modelo
replaneja usando histórico de tentativas, efeitos, objetivo, orçamento e
evidências. Um efeito confirmado fica bloqueado para a identidade semântica do
alvo durante a tarefa, mesmo se IDs ou revisões mudarem; clique DOM e ponto
visual no mesmo controle compartilham identidade de
efeito. `browser_point` pede `browser_click` quando o mesmo controle DOM já tem
ID observado; arrastes e pontos em superfícies sem controle equivalente seguem
disponíveis. Uma nova tarefa explícita começa com ledger e controle de
repetição frescos. Espera e replanejamento têm limites por rodada e por tarefa, e o
timeout ou bloqueio é informado sem declarar sucesso. `Ctrl+C` cancela uma
espera em andamento.

Login, CAPTCHA, campos de senha/código ou ação externa que pede confirmação
pausam a tarefa para ação manual no Chrome e `/resume`, `/approve ID` ou
`/cancel`. O agente não interage com CAPTCHA nem o contorna. Uma data fornecida
explicitamente para a tarefa pode ser usada nesse preenchimento pontual; o
Brain não a grava no grafo, perfil ou disco. O agente só opera controles
observados em páginas HTTP(S) públicas.
O marcador é uma seta preta com contorno branco, reduzida para não cobrir a
página; o Brain reconhece seu ID e posição. `/open`, `/tabs` e `/browser` seguem
disponíveis.
A sessão mantém aberta a aba que ela abriu quando conclui uma tarefa; só a fecha
quando a pessoa pede explicitamente ou cancela. Não fecha abas alheias. O perfil
pessoal do Chrome não é aberto nem compartilhado.

Conteúdo visível da página pode ser enviado ao provider configurado para o
agente de navegação e para compor a resposta. Senhas e códigos de verificação
não são retornados nem digitados pelo agente. O runtime verifica os critérios após um efeito
bem-sucedido e antes de `browser_finish`; quando uma tarefa finita está
comprovada, conduz diretamente à conclusão. Uma ação incerta leva a espera
local e reinspeção; uma nova ação só é considerada depois de o modelo receber o
estado observado. O runtime não repete o mesmo efeito confirmado sobre o mesmo
controle mesmo com IDs ou revisões diferentes. Posição de
rolagem, superfícies, controles e estado de mídia fazem parte da observação.
`browser_wait_for_change` e `browser_point` são expostos apenas quando a sessão
do navegador oferece esses métodos; superfícies não observadas não podem ser
alvo de interação. O handoff preserva o conjunto completo de controles e
superfícies retornado pela sessão, inclusive regiões densas como grades.
`browser_finish` mantém a aba aberta por padrão e só é executado após a
verificação dos critérios no runtime.

## Correções e skills

Os pacotes `maintainer` e `codigo-limpo` ficam em `skills/` e só entram no
contexto para tarefas de código, depuração ou teste. Seus scripts são
preservados, mas não executados pelo Brain.

`/correct` grava uma proposta redigida no ledger local. Uma regra global fica
desativada enquanto qualquer regressão cross-platform estiver pendente ou
falhar. `/correction-result` registra um resultado com ID de evidência e só
ativa a skill quando todos os gates passam. Isso ainda exige que uma pessoa
decida o escopo e execute/revise cada teste; o Brain não deduz sozinho que toda
falha de plataforma é uma regra universal.
Depois que uma regra global passa por toda a matriz aprovada, ela vale para o
mesmo domínio de tarefa também em plataformas adicionadas mais tarde.

## Privacidade e limites

- mensagens, grafo pessoal e histórico ficam em memória durante a sessão;
- a conversa, as últimas mensagens de contexto e o pacote preparado pelo Brain
  podem ser enviados ao provider configurado. A chave vem de
  `BRAIN_MODEL_API_KEY` quando a CLI cria o adapter NVIDIA, ou fica a cargo do
  provider injetado. Ela nunca aparece no terminal nem no relatório;
- o ledger só grava regras redigidas, IDs de evidência e estados de regressão;
- a resolução automática de segredo da integração host foi removida. Configure
  `BRAIN_MODEL_PROVIDER=nvidia`, `BRAIN_MODEL_ID` e `BRAIN_MODEL_API_KEY` para
  a CLI, ou injete um provider. O adapter NVIDIA exige o endpoint oficial;
- o experimento de atribuição MSC é um cabeçote logístico ONNX para um protocolo
  de pesquisa em inglês; não é o modelo de coordenação Loran;
- Chrome está isolado por perfil, mas tem acesso à rede nas páginas abertas;
- o Brain Lab não inclui integrações com mensageria nem interfaces de produto.
