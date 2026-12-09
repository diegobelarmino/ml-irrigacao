# Análise de irrigação agrícola

Pipeline completo sobre o CSV de irrigação: EDA, correlação, outliers, regressão linear, inferência estatística, resíduos, normalidade, intervalo de previsão e predição — com o que o dado permite concluir e o que ele não permite.

## Resumo

| Item | Resultado |
| --- | --- |
| Registros | 299 linhas, 3 colunas |
| Relação entre as variáveis | linear exata: área por ângulo = 66,6667 × horas (desvio da razão 1,16e-14) |
| Correlação de Pearson | 1,000000 |
| Equação da reta | `y = 66,6667x + 0,0000` |
| MSE / MAE no teste | 2,16e-24 / 1,04e-12 |
| R² / R² ajustado | 1,000000 / 1,000000 |
| p-valor da inclinação | < 0,0001 |
| Normalidade dos resíduos | resíduos numericamente zero (desvio 1,20e-12): o modelo é exato e não há distribuição para testar |
| Predição para 15 horas | 1.000,0000 (IC 95%: 1.000,0000–1.000,0000) |

> **Achado principal:** o CSV é determinístico — não há ruído de medição. `área por ângulo` é exatamente proporcional a `horas`, então R² = 1 e MSE ≈ 0 não são mérito do modelo: são consequência dos dados. A análise abaixo mostra isso explicitamente e repete o pipeline num cenário com erro de medição, que é onde as métricas e os testes de normalidade passam a significar algo.

## 1. Dados

| Coluna | n | média | desvio | mínimo | mediana | máximo |
| --- | --- | --- | --- | --- | --- | --- |
| horas | 299 | 150,0000 | 86,4581 | 1,0000 | 150,0000 | 299,0000 |
| area | 299 | 15.000,0000 | 8.645,8082 | 100,0000 | 15.000,0000 | 29.900,0000 |
| area_angulo | 299 | 10.000,0000 | 5.763,8722 | 66,6667 | 10.000,0000 | 19.933,3333 |

Sem valores nulos, sem duplicatas, sem valores não positivos. A razão área/horas tem desvio de 1,16e-14 — constante até o limite de ponto flutuante.

### Outliers (regra de Tukey)

| Coluna | Q1 | Q3 | IQR | Limite superior | Outliers | % |
| --- | --- | --- | --- | --- | --- | --- |
| horas | 75,5000 | 224,5000 | 149,0000 | 448,0000 | 0 | 0,00% |
| area | 7.550,0000 | 22.450,0000 | 14.900,0000 | 44.800,0000 | 0 | 0,00% |
| area_angulo | 5.033,3333 | 14.966,6667 | 9.933,3333 | 29.866,6667 | 0 | 0,00% |

Zero outliers nas três variáveis: a distribuição é uniforme no intervalo observado e não há ponto fora da reta. O boxplot de cada variável está no relatório — é a leitura que o IQR sozinho não mostra.

### Correlação

| Par | Pearson | Spearman |
| --- | --- | --- |
| horas × area_angulo | 1,000000 | 1,000000 |
| horas × area | 1,000000 | 1,000000 |

Correlação 1,000000 nas duas medidas: as três colunas carregam a mesma informação em escalas diferentes (`area` = 1,5 × `area_angulo`).

## 2. Modelo

Divisão: 239 para treino e 60 para teste (20%, semente 42). A divisão é aleatória porque as observações são independentes — horas de irrigação não formam uma série temporal.

| Métrica | Valor |
| --- | --- |
| Coeficiente angular | 66,6667 |
| Intercepto | 1,82e-12 |
| Equação | `y = 66,6667x + 0,0000` |
| MSE | 2,16e-24 |
| MAE | 1,04e-12 |
| RMSE | 1,47e-12 |
| R² | 1,000000 |

## 3. Inferência estatística

O scikit-learn dá os coeficientes; o OLS do statsmodels diz se eles são estatisticamente diferentes de zero.

| Estatística | Valor |
| --- | --- |
| Inclinação | 66,6667 |
| Erro padrão | 8,39e-16 |
| t | 79.474.480.622.064.704,0000 |
| p-valor | < 0,0001 |
| IC 95% da inclinação | 66,6667 a 66,6667 |
| R² ajustado | 1,000000 |
| p-valor do teste F | < 0,0001 |

p-valor < 0,0001 e intervalo [66,6667; 66,6667] excluindo zero: a inclinação é distinguível de zero, mas com dados determinísticos esse teste é quase tautológico — ele confirma a proporção que o próprio CSV impõe. O intervalo é mais estreito que 1e-4, consequência da variância residual nula.

## 4. Resíduos e normalidade

| Estatística | Valor |
| --- | --- |
| n | 60 |
| média | -8,63e-13 |
| desvio | 1,20e-12 |
| mínimo | -3,64e-12 |
| máximo | 3,64e-12 |
| assimetria | 0,2923 |
| curtose | 3,0072 |

**Testes de normalidade:** resíduos numericamente zero (desvio 1,20e-12): o modelo é exato e não há distribuição para testar.

Um teste de normalidade compara a forma dos resíduos com a curva normal. Aqui os resíduos são zero (diferença de arredondamento), então não existe distribuição para comparar: o p-valor seria artefato numérico. Reportar `p = 0,42` ou `p = 0,00` seria igualmente inventado.

### O mesmo pipeline com erro de medição

Para mostrar o que a etapa de normalidade faz quando existe sinal, o pipeline é repetido numa cópia com ruído gaussiano multiplicativo de 5% (semente fixa, documentada em `dados.py`).

| Métrica | Determinístico | Com ruído (5%) |
| --- | --- | --- |
| MSE | 2,16e-24 | 441.163,6997 |
| MAE | 1,04e-12 | 432,2355 |
| R² | 1,000000 | 0,986292 |
| Normalidade dos resíduos | não aplicável (resíduo zero) | rejeita a normalidade |

Com ruído, o R² continua alto (0,9863), mas o teste **rejeita** a normalidade (Shapiro-Wilk p = 0,0001). Isso não é falha do teste: o ruído é multiplicativo, então a variância do erro cresce junto com o nível de irrigação. Os resíduos ficam **heterocedásticos** — e um teste de normalidade detecta isso corretamente.

O diagnóstico aponta o próximo passo: modelar `log(área)` ou usar mínimos quadrados ponderados. O erro seria manter o modelo linear, ver R² de 0,99 e concluir que está tudo bem — que é exatamente o que a métrica agregada esconde.

## 5. Predição de 15 horas

| Medida | Valor |
| --- | --- |
| Previsão pontual | 1.000,0000 |
| IC 95% da média | 1.000,0000 a 1.000,0000 |
| Intervalo de previsão (95%) | 1.000,0000 a 1.000,0000 |
| Mesmo cálculo no cenário com ruído | 1.015,7639 |

Com resíduo numericamente zero, a variância residual é nula e os dois intervalos colapsam no valor pontual — outra assinatura do dataset determinístico. No cenário com ruído eles abrem, como deveriam.

O intervalo da média diz onde está a reta; o intervalo de previsão diz onde deve cair **uma medição individual**, e é sempre mais largo. Reportar só o número pontual esconde a incerteza que existe em qualquer previsão.

## 6. Comparação com a resolução oficial

A resolução de referência está publicada em `rocketseat-education/ia-para-produtos-desafio-regressao-linear`. O que ela faz e o que fica de fora:

| Item | Resolução de referência | Este projeto |
| --- | --- | --- |
| Origem dos dados | gera o DataFrame no próprio notebook e grava o CSV | carrega o CSV versionado, com validação |
| EDA | describe, scatter, boxplots, heatmap de Pearson | os mesmos gráficos + outliers por IQR e proporcionalidade |
| Métricas | MSE e MAE calculados à mão | MSE, MAE, RMSE e R², com divisão reprodutível |
| Resíduos | o texto afirma normalidade, mas o código não calcula nenhum teste | Shapiro-Wilk, Jarque-Bera, D'Agostino, com guarda de aplicabilidade |
| Inferência | importa `statsmodels` e não usa | OLS com erro padrão, IC 95%, p-valor e R² ajustado |
| Predição | valor pontual para 15 horas | valor pontual + IC da média + intervalo de previsão |
| Real × previsto | plota por índice, escondendo o X | por índice e por valor, com linha ideal |
| Reprodutibilidade | notebook apenas | pacote + CLI + 60 testes + notebook executado na CI |

A diferença mais séria não é de ferramenta: é de método. A referência declara "resíduos aproximadamente normais" sem calcular nada — a conclusão não tem respaldo no código. Aqui a mesma conclusão só é permitida quando o teste é aplicável, e o relatório mostra o caso em que ele não é.

## 7. Limitações

- O CSV original não tem ruído: as métricas de erro são ~0 e não avaliam capacidade preditiva. Elas apenas confirmam a proporção embutida nos dados.
- O ruído sintético é gaussiano e multiplicativo. Ruído real de campo costuma ter outliers, sazonalidade e erro correlacionado com a hora do dia.
- O modelo tem uma única variável. Em irrigação real, entram tipo de solo, cultura, evapotranspiração e clima — e a relação deixa de ser uma reta.
- Predição fora do intervalo observado (1 a 299 horas) é extrapolação: a reta continua, a física pode não continuar.

## 8. Figuras

### Dispersão com a reta ajustada

![Dispersão com a reta ajustada](dispersao.png)

### Distribuição das três variáveis

![Distribuição das três variáveis](boxplots.png)

### Mapa de calor da correlação

![Mapa de calor da correlação](heatmap_correlacao.png)

### Real × previsto (por observação)

![Real × previsto (por observação)](real_previsto_indice.png)

### Real × previsto (por valor)

![Real × previsto (por valor)](real_previsto.png)

### Resíduos × previsto

![Resíduos × previsto](residuos.png)

### Q-Q plot dos resíduos (caso determinístico)

![Q-Q plot dos resíduos (caso determinístico)](qq_residuos.png)

### Histograma dos resíduos

![Histograma dos resíduos](histograma_residuos.png)

### Cenário com 5% de erro de medição

![Cenário com 5% de erro de medição](dispersao_com_ruido.png)

### Q-Q dos resíduos com ruído

![Q-Q dos resíduos com ruído](qq_residuos_com_ruido.png)

## 9. Como reproduzir

```bash
pip install -e ".[dev]"
irrigacao resumo
irrigacao relatorio
irrigacao prever --horas 15
pytest
```

