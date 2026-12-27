# E32 — ferramentas de navegador no Brain Lab

> Registro histórico redigido: a persona e a marca do host foram substituídas
> por nomes neutros nesta cópia. O registro descreve uma demonstração de
> laboratório, não uma integração de produção.

## Escopo

O runtime usa `BrowserNavigationAgent` como papel dedicado à operação do Chrome.
O Brain prepara o turno e habilita a capacidade quando percebe uma tarefa de
operação; o agente decide se precisa navegar e escolhe as ferramentas. Ele
recebe somente o pedido atual e os resultados da própria sessão, não recebe a
memória conversacional do agente nem compõe a resposta final. O agente recebe um
handoff com os resultados observados e responde depois. O agente só dispõe de
ferramentas tipadas para abrir páginas públicas, inspecionar controles
acessíveis, clicar, preencher campos não secretos, rolar e concluir tarefas; não
recebe acesso direto ao CDP. URLs HTTP(S) são validadas. A aba criada permanece
aberta após a conclusão e só é fechada por pedido explícito ou cancelamento.

Um pedido explícito de navegação habilita ferramentas e pode solicitar uma
chamada se o modelo responder só com texto; não força sempre `browser_open`. O
agente executa uma operação por resposta, observa o resultado e só então decide
o próximo passo. A navegação inicial aguarda até 12 segundos por uma página
HTTP(S) carregada; uma página ainda vazia vira resultado incerto.

O Chrome não inicia junto com o terminal. A IA decide se a tarefa pede
navegação e seleciona primeiro plano ou segundo plano. Um pedido para abrir só o
Chrome pode usar a nova guia padrão; um destino HTTP(S) é carregado diretamente
em uma guia. Pedidos para abrir/ver/acompanhar o Chrome escolhem primeiro plano;
o runtime também traz a janela à frente se login, campo secreto ou ação externa
exigir a pessoa. A sessão aguarda `/resume`, `/approve ID` ou `/cancel` quando
há intervenção humana. Senhas e códigos não são lidos nem preenchidos pelo
modelo. Uma data de nascimento fornecida explicitamente para a tarefa pode ser
digitada uma vez e não é gravada no grafo, perfil ou disco. Conteúdo visível
pode ser enviado à NVIDIA. Uma ação com resultado incerto é reinspecionada sem
repetir o efeito automaticamente.

CAPTCHA, reCAPTCHA, hCaptcha, Turnstile e verificações de humanidade pausam o
agente antes de qualquer interação. A pessoa precisa concluir manualmente no
Chrome e depois usar `/resume`; o agente não contorna verificações nem tenta
novamente o site.

Pedidos de ação na web são reconhecidos mesmo quando a pessoa não diz
explicitamente “abra o navegador”. O runtime não fecha uma sessão ativa só
porque o modelo devolveu texto final: o agente precisa chamar `browser_finish`
depois de concluir ou diante de um pedido explícito para parar. `browser_finish`
mantém a aba aberta por padrão. Se depender da pessoa, a sessão permanece aberta.
Mensagens de continuação reutilizam a sessão
ativa e voltam a expor as ferramentas ao modelo. Enquanto a aba de tarefa está
ativa, uma tentativa de responder só com texto recebe até duas instruções de
continuação; cada tentativa seguinte exige uma chamada de ferramenta. A aba fica
aberta ao atingir esse limite. Repetições idênticas sem mudança observada param
com a aba preservada; uma revisão nova da página reinicia o contador.

Uma ação que não altera a evidência visível devolve `no_progress`. O runtime
permite até duas alternativas de rolagem com parâmetros diferentes e bloqueia
uma repetição idêntica. Um clique sem mudança visível não é repetido, pois o
efeito externo pode ter ocorrido sem atualizar a página. A assinatura de
operação ignora `snapshot_id`, por isso um snapshot novo não transforma o mesmo
clique ou a mesma rolagem em uma ação diferente.

Uma observação inclui posição da janela, posição do contêiner rolável e uma
impressão digital opaca do vídeo ativo. Assim, rolagem em feed virtualizado conta
como avanço mesmo quando o texto da página não muda. Em uma tarefa explícita de
rolagem de feed de vídeo, se o modelo repetir apenas `browser_inspect`, o
runtime avança a página até duas vezes e entrega os novos snapshots. Esse avanço
não clica em conta, curte, segue nem publica conteúdo.

## Auditoria do contexto enviado aos modelos

Os caminhos ativos do Brain Lab montam prompts em código Python e serializam
estado tipado em JSON. `SkillPackageLoader` lê Markdown de skills apenas para
verificar tamanho e calcular hashes; o prompt recebe regras JSON compactas
definidas no código. O agente de navegação também usa instruções em Python e
recebe registros JSON das ferramentas. O compositor recebe um aviso explícito
de que o agente separado tinha ferramentas e recebe as evidências de navegação.
Quando uma página foi confirmada, uma recusa de ferramenta ou saudação genérica
não substitui o resultado observado.

Os experimentos E26/E27 incluem `protocol.md` no manifesto de hashes, não no
pacote de mensagens. E25 lê uma solicitação de `transcript.md`, mas seu preflight
não chama modelo leitor. E29 constrói os contextos dos papéis com instruções em
Python e dados JSON. Não foi encontrado caminho que envie o conteúdo Markdown
dos documentos do Brain diretamente ao modelo em execução.

O runtime bloqueia a navegação automatizada para `chess.com` e seus subdomínios.
O acordo de usuário do Chess.com exige autorização escrita para outros usos
automatizados de IA do conteúdo do serviço. Essa regra deve ser reavaliada se
os termos mudarem; o usuário ainda pode navegar manualmente em outra janela.
Fonte: <https://www.chess.com/legal/user-agreement>.

O ponteiro de ações tem o identificador estável `brain-lab-cursor` e a
silhueta arredondada da referência, reduzida para não cobrir a página,
preenchida em preto absoluto
(`#000000`), com contorno branco (`#ffffff`) e halo suave. Não há texto ou
símbolo ao lado. A posição vai no estado `ai_cursor`; `browser_move` aponta para
um controle sem ativá-lo.

Skills e correções permanecem compactos. O pacote de engenharia usa regras
curtas com orçamento de 1.600 caracteres; no máximo quatro correções aprovadas
entram no contexto com o mesmo orçamento. Depois de passar a matriz
cross-platform aprovada, uma correção global vale também para plataformas
adicionadas depois, dentro do mesmo domínio de tarefa.

## Verificação

### Registro da implementação inicial E32

- `compileall` passou para `lab` e `braincore` pelo CMD.
- Na rodada inicial: 189 testes do Brain passaram.
- Suíte do backend: 49 testes passaram; há três avisos de depreciação em
  dependências e inicialização FastAPI já existentes.
- A verificação de inicialização usou um script do host que não pertence a
  este repositório. A entrada standalone atual é `python -m lab.terminal`; o
  resultado histórico não valida esse comando.
- Saudação real via NVIDIA (`oi ne`): respondeu `Olá.` sem iniciar o Chrome ou
  chamar ferramenta de navegador.
- Teste local com Chrome real: abriu `https://example.com/`, aguardou o título
  `Example Domain`, testou estado de segundo plano via CDP e encerrou a aba criada.
- Teste local do cursor em Chrome real: moveu o marcador para um controle
  acessível, leu ID `brain-lab-cursor`, owner `Brain` e coordenadas; a
  captura confirmou o ponteiro triangular de 27×30 px, preto com borda branca,
  com curva inferior côncava e sem etiqueta.
- Rodada sintética completa com BrainGate, BrainTeam, API NVIDIA e Chrome real
  em `www.iana.org`: chamadas observadas `browser_open`, `browser_inspect`,
  `browser_move` e `browser_finish`; a sessão terminou e não deixou a aba da
  tarefa aberta.
- Nenhum login ou movimento de xadrez foi executado nesta rodada.

### Reteste do agente de navegação

- Em 2026-12-20, `python -m unittest discover -s tests` passou: 160 testes; `compileall` passou.
- O reteste histórico iniciou o laboratório por um script do host que não faz parte deste repositório. A entrada standalone atual é `python -m lab.terminal`; o comando antigo não valida essa entrada.
- Fluxo real pela API e pelo Chrome isolado abriu `https://example.com/` e devolveu o título observado `Example Domain`. Esse teste histórico encerrou a aba da tarefa antes da mudança do contrato para mantê-la aberta.
- Testes sintéticos confirmaram que uma página com pedido de verificação humana pausa sem clicar nem devolver o texto da página ao modelo. Não abri nem tentei contornar um CAPTCHA real.

### Reteste geral em 22/12/2026

A suíte atual do Brain passou: 262 testes. Esse total cobre o pacote ativo e os testes de laboratório presentes no checkout; a compilação Release do cliente Windows e os testes do backend foram executados separadamente.

### Correção de ciclo e progresso

- `python -m unittest discover -s tests -q` na raiz de Brain: 173 testes passaram.
- `python -m compileall -q lab braincore` passou.
- A verificação do antigo script de inicialização do host não testa o terminal standalone atual.
- NVIDIA e Chrome isolado abriram `https://example.com/`; o runtime confirmou a navegação, respondeu que a página ficou aberta e o alvo permaneceu inspecionável após concluir.
- No mesmo terminal e no mesmo alvo, uma segunda mensagem pediu o título de `example.com`; a NVIDIA respondeu `Example Domain` sem pedir `continue` e deixou a guia aberta.
- NVIDIA, Chrome e compositor abriram `https://www.iana.org/domains/reserved`; a resposta citou o título observado `IANA-managed Reserved Domains` e manteve a aba aberta.
- Rolagem real no Chrome mudou `window_y` de 0 para 388 e `document_height` de 917 para 1423; a resposta foi `status=ok` e a revisão de página avançou de 1 para 2.
- Teste de regressão com sentinel confirmou que os arquivos Markdown de skills são lidos e hashados, mas seu conteúdo não aparece no payload do modelo. E25/E26/E27 usam Markdown só como entrada local ou hash; não enviam esses arquivos como prompt.
- Esses fluxos usaram páginas públicas sem login. A reprodução específica de TikTok não foi executada; se o site exigir login ou verificação humana, o runtime continuará pausando para ação manual.

## Limites

Esta mudança é código de runtime do laboratório. Não houve treinamento nem
recompilação do cabeçote de atribuição MSC; o artefato de pesquisa registrado permanece o mesmo.
O navegador opera controles DOM acessíveis, incluindo `gridcell` e campos ARIA,
mas ainda não interpreta capturas de tela nem arrasta peças em canvas. Portanto,
esta evidência confirma o caminho NVIDIA e o controle de sessão, não a operação
completa de qualquer jogo ou site. Nenhuma integração de produção foi alterada.
