# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [Não lançado]

## [0.1.0] - 2026-12-09

### Adicionado

- Leitura e validação do CSV de irrigação (299 registros, 3 colunas).
- Estatísticas descritivas, correlação de Pearson e Spearman e análise de
  proporcionalidade entre horas e área.
- Regressão linear simples com divisão treino/teste reprodutível, equação da reta,
  MSE, MAE, RMSE e R².
- Análise de resíduos com Shapiro-Wilk, Jarque-Bera e D'Agostino, com guarda de
  aplicabilidade para resíduos numericamente zero.
- Cenário com 5% de ruído de medição, documentado e reprodutível, para demonstrar
  heterocedasticidade e o papel do diagnóstico de resíduos.
- Relatório em Markdown e sete figuras geradas por código.
- CLI `irrigacao resumo` e `irrigacao relatorio`.
- Notebook executável validado pela CI.
- 46 testes e CI em Python 3.10–3.13.

[Não lançado]: https://github.com/diegobelarmino/ml-irrigacao/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/diegobelarmino/ml-irrigacao/releases/tag/v0.1.0
