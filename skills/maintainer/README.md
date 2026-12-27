# Maintainer

Skill instalável para agentes que precisam trabalhar em código real com segurança e julgamento técnico.

## O que ela faz

- estabelece baseline antes de editar;
- distingue fato, hipótese, preferência e evidência;
- classifica risco;
- preserva comportamento durante refatorações;
- escolhe testes pelo risco, não por uma meta de cobertura;
- revisa código gerado por modelos com validação independente;
- audita documentação, ADRs, schemas e pacotes;
- entrega relatórios objetivos com riscos e próximo passo.

## Princípio central

Código limpo não é código que segue uma estética única. É código que torna a próxima mudança correta compreensível, testável e acessível.

## Instalação

Extraia este diretório para o diretório de skills do agente, preservando:

```text
maintainer/
  SKILL.md
  agents/openai.yaml
  references/
  scripts/
  templates/
```

Depois, carregue a skill pelo nome `maintainer`.

## Scripts

Os scripts são deliberadamente independentes da linguagem e não precisam de dependências externas:

- `scripts/scan_repo.py` — inventário e sinais de hotspots;
- `scripts/audit_docs.py` — auditoria de Markdown, links, IDs e campos;
- `scripts/audit_change.py` — sinais de risco no diff do Git.

Eles produzem sinais, não veredictos de qualidade.
