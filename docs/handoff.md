# Handoff — Brain e Loran

Brain é o runtime e o ambiente de pesquisa para treinar, avaliar e entregar
modelos. Loran é o primeiro modelo da Brain: uma política que coordena agentes
especialistas. Consulte [decisões vigentes](core/decisions.md), em
particular B41, para a identidade e a regra de versão.

## Estado atual

- Identificação inicial de Loran: `0.0-alpha.1`; sem release estável ou
  aprovação de produção.
- Rótulos `v1` e `v2` dos estudos são checkpoints/rodadas, não versões de
  produto.
- Runtime Python ativo: `braincore/`; Loran não está integrado.
- `runtime/` é protótipo Rust `0.1.8`, distinto do modelo e sem pesos Loran.
- O peso v1 empatou com regra fixa em dado sintético e aprendeu sinal explícito.
  Checkpoints chamados v2 fizeram escolha constante nas famílias examinadas.
  O treinador candidate-level não tem dados contrafactuais aptos para um
  checkpoint real.
- As execuções práticas registradas não demonstram ganho replicado de qualidade
  ou velocidade. Há custo extra de chamadas/tempo e avaliações interrompidas.

## Como continuar sem confundir evidência

1. Ler [o diagnóstico dos resultados e custo](../models/loran/RESULTS.md)
   e [os resultados práticos de manutenção](../models/loran/evaluation/codex/MXC_RESULTS.md).
2. Não continuar treino enquanto a regra fixa reproduzir as escolhas de Loran.
   Primeiro descobrir, em tarefas reais e variadas, se alguma decisão de
   coordenação muda o resultado verificado.
3. Se não houver ganho prático sobre o baseline mais simples, parar o treino
   nesse domínio e economizar chamadas e tempo.
4. Se houver sinal repetível, coletar outcomes por candidato, separar famílias
   para treino/validação/teste e comparar qualidade, latência e custo de ponta a
   ponta antes de integrar.

Resultados sintéticos, unit tests e benchmarks de componente ajudam a depurar
contratos, mas não qualificam uma versão do Loran. O roadmap atual está em
[engineering/roadmap.md](engineering/roadmap.md).
