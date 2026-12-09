# AGENTS.md

Instruções para agentes que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev]"
irrigacao resumo
irrigacao relatorio
pytest
ruff check .
ruff format .
```

## Regras

- **Nunca esconder que o CSV é determinístico.** R² = 1 aqui é propriedade dos dados,
  não do modelo; o relatório precisa dizer isso.
- **Teste de normalidade só quando há variância.** Desvio < 1e-9 significa resíduo zero;
  o teste é inaplicável e o código deve dizer isso, não inventar p-valor.
- **Cenário com ruído é documentado**: percentual e semente em `dados.py`, nunca
  escolhidos para produzir um resultado bonito.
- Métricas em notação científica quando forem muito pequenas.
- Nenhum número à mão no relatório: tudo vem de `src/irrigacao/`.
- Mudança de comportamento exige teste.

## Estrutura

```text
src/irrigacao/dados.py      leitura, validação, ruído
src/irrigacao/perfil.py     descritivas e correlação
src/irrigacao/modelo.py     regressão e métricas
src/irrigacao/residuos.py   resíduos e normalidade
src/irrigacao/graficos.py   figuras (Agg)
src/irrigacao/relatorio.py  Markdown
src/irrigacao/cli.py        argparse
```

## Armadilhas conhecidas

- O CSV não tem ruído: resíduos ~1e-12. Não interprete como "modelo perfeito".
- Ruído multiplicativo gera heterocedasticidade — Shapiro rejeita, e está certo.
- `prever` usa DataFrame com o nome da coluna para evitar aviso de feature names.
- O notebook é executado pela CI; mantenha-o executável e com saídas atualizadas.
