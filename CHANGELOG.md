# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [Não lançado]

### Adicionado

- Diagnóstico de outliers por IQR em todas as variáveis.
- Inferência estatística com OLS: erro padrão, IC 95% da inclinação, p-valor,
  teste F e R² ajustado.
- Intervalo de confiança da média e intervalo de previsão de uma observação.
- Comandos `irrigacao prever --horas N` e `irrigacao treinar` (persistência com joblib).
- Figuras de boxplot, mapa de calor de correlação e real × previsto por observação.
- Seção de comparação com a resolução oficial, com as lacunas documentadas.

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
- 46 testes e CI em Python 3.12–3.13.

[Não lançado]: https://github.com/diegobelarmino/ml-irrigacao/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/diegobelarmino/ml-irrigacao/releases/tag/v0.1.0
