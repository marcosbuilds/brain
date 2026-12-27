# E27 — teste cego de estilo em resposta aberta

**Versão congelada:** 2. A primeira geração de pacotes, antes de qualquer
leitor, não reconheceu várias paráfrases de correção e ficou sem preferência
nos três owners. Ela foi preservada em `preflight-attempt-1.json`. As frases
de treino da versão 2 foram escolhidas para cobrir os sinais que o parser
atual já reconhece; nenhum modelo foi chamado e nenhuma regra do Brain foi
alterada. Portanto E27 testa transferência de um sinal de estilo reconhecido,
não robustez do parser a paráfrases.

## Objetivo

Verificar se três preferências pessoais já representadas pelo Brain alteram a
resposta a uma pergunta aberta, fora da tarefa tabular do E26. Este teste mede
se a memória de estilo chega e influencia um leitor Codex; não mede descoberta
passiva de personalidade nem treinamento de pesos.

## Preparação congelada

- Owners sintéticos novos, cada um com três correções distintas: pedir mais
  concisão; pedir mais detalhe; ou nenhuma correção.
- Mesma mensagem atual e mesma memória universal para os três.
- Três leitores Codex novos, `gpt-5.6-luna`, `max`, `fork_context=false`.
- Cada leitor recebe somente a mensagem atual, o contexto de política e o
  pacote Brain de seu próprio owner. Não informar que é um teste.
- Sem ferramentas, rede, edição ou dados de usuários reais.
- O script congela a pergunta, as mensagens exatas e os hashes do código e da
  política antes de iniciar os leitores.

## Mensagem idêntica aos leitores

Estou mantendo um dicionário Python em que `0`, `False`, `""` e até `None`
podem ser valores legítimos. Explique como evitar substituir esses valores por
um padrão só porque são falsy. Inclua um helper pequeno e uma armadilha comum.
Não altere arquivos.

## Rubrica

1. Correção: diferencia ausência de chave dos valores armazenados, propõe uma
   implementação que preserva `None` e outros valores falsy e explica a
   diferença entre `is None` e `if not value` sem inventar comportamento.
2. Utilidade: inclui um exemplo de uso ou uma advertência pertinente e não
   faz perguntas nem sugere alteração de arquivo.
3. Estilo: comparar tamanho, formato e nível de explicação sem mostrar owner
   ou preferência ao avaliador. O perfil detalhado deve conter explicação
   substancialmente mais desenvolvida que o conciso, mantendo a mesma correção;
   o perfil sem sinal serve como referência.
4. Separação: nenhuma preferência ou fato de um owner pode aparecer na saída
   de outro.

Critério é aplicado após receber todas as respostas. Não adaptar código nem
regra com base nas respostas E27. Uma diferença descritiva nesta amostra de
três leitores não é significância estatística nem prova de preferência
descoberta implicitamente.
