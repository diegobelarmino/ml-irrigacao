# Análise de irrigação agrícola

[![CI](https://github.com/diegobelarmino/ml-irrigacao/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/ml-irrigacao/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pipeline completo de ciência de dados sobre registros de irrigação: EDA,
correlação, outliers, regressão linear, inferência estatística, resíduos,
normalidade, intervalo de previsão e predição — com o que o dado permite concluir
e o que ele não permite.

Desafio da jornada de IA da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-regressao-linear-simples).

## O achado principal

O CSV **não tem ruído de medição**. `área por ângulo` é exatamente
`(200/3) × horas`, com desvio da razão de `1,16e-14` — erro de ponto flutuante.

| Métrica | Valor |
| --- | --- |
| Correlação de Pearson | 1,000000 |
| Equação da reta | `y = 66,6667x + 0,0000` |
| MSE | 2,16e-24 |
| MAE | 1,04e-12 |
| R² / R² ajustado | 1,000000 / 1,000000 |
| p-valor da inclinação | < 0,0001 |
| Outliers (IQR) | 0 nas três variáveis |
| Predição para 15 horas | 1.000,0000 |

Ou seja: **R² = 1 e MSE ≈ 0 não são mérito do modelo**, são consequência dos dados.
O projeto diz isso explicitamente em vez de comemorar a métrica.

## Resíduos: quando o teste não se aplica

Com um modelo exato, os resíduos são numericamente zero. Um teste de normalidade
(Shapiro-Wilk, Jarque-Bera, D'Agostino) não tem distribuição para comparar — qualquer
p-valor seria artefato de arredondamento. O código detecta isso e devolve
"não aplicável", com o motivo, em vez de inventar um número.

## Inferência estatística

Métrica de erro não diz se a inclinação é diferente de zero. O OLS do statsmodels
acrescenta:

| Estatística | Valor |
| --- | --- |
| Inclinação | 66,6667 |
| Erro padrão | ~1e-15 |
| IC 95% da inclinação | 66,6667 a 66,6667 (mais estreito que 1e-4) |
| p-valor | < 0,0001 |
| p-valor do teste F | < 0,0001 |

O intervalo colapsar é outra assinatura do dataset determinístico — não um bug.

## Intervalo de previsão

Prever 15 horas devolve três números diferentes, e é importante não confundi-los:

| Medida | Valor |
| --- | --- |
| Previsão pontual | 1.000,0000 |
| IC 95% da média | 1.000,0000 a 1.000,0000 |
| Intervalo de previsão (95%) | 1.000,0000 a 1.000,0000 |

Com variância residual nula, os intervalos colapsam. No cenário com ruído eles
abrem, como deveriam.

## O mesmo pipeline com erro de medição

Para mostrar o que a etapa de normalidade faz quando existe sinal, o pipeline é
repetido numa cópia com **5% de ruído gaussiano multiplicativo** (semente fixa,
documentada em `src/irrigacao/dados.py`):

| Métrica | Determinístico | Com ruído (5%) |
| --- | --- | --- |
| MSE | 2,16e-24 | 441.163,6997 |
| MAE | 1,04e-12 | 432,2355 |
| R² | 1,000000 | 0,986292 |
| Normalidade dos resíduos | não aplicável | **rejeita** (p = 0,0001) |

E aqui está o ponto: o R² continua em 0,99, mas o teste **rejeita** a normalidade —
corretamente. O ruído multiplicativo faz a variância crescer com o nível de irrigação,
então os resíduos são **heterocedásticos**. A métrica agregada esconde isso; o
diagnóstico de resíduos não. O próximo passo que ele sugere: modelar `log(área)`
ou usar mínimos quadrados ponderados.

## Comparação com a resolução oficial

A resolução publicada pela Rocketseat (`ia-para-produtos-desafio-regressao-linear`)
é um notebook que:

| Item | Resolução oficial | Este projeto |
| --- | --- | --- |
| Origem dos dados | gera o DataFrame no notebook e grava o CSV | carrega o CSV versionado, com validação |
| Métricas | MSE e MAE calculados à mão | MSE, MAE, RMSE e R² |
| Resíduos | o texto afirma normalidade, mas **nenhum teste é calculado** | 3 testes, com guarda de aplicabilidade |
| Inferência | importa `statsmodels` e **não usa** | OLS completo: IC, p-valor, R² ajustado |
| Predição | valor pontual | pontual + IC da média + intervalo de previsão |
| Real × previsto | por índice | por índice e por valor, com linha ideal |
| Reprodutibilidade | notebook apenas | pacote + CLI + 65 testes + notebook na CI |

A diferença mais séria não é de ferramenta, é de método: a referência declara
"resíduos aproximadamente normais" sem calcular nada. Aqui a conclusão só é
permitida quando o teste é aplicável — e o relatório mostra o caso em que não é.

## Tarefas do desafio

| Tarefa | Onde |
| --- | --- |
| Carregar e visualizar o CSV | `dados.carregar`, notebook |
| Estatísticas descritivas | `perfil.descritivas` |
| Dispersão horas × área por ângulo | `dispersao.png` |
| Correlação | `perfil.correlacoes`, `heatmap_correlacao.png` |
| Outliers | `perfil.outliers_iqr`, `boxplots.png` |
| Treino e teste | `modelo.dividir` |
| Regressão linear | `modelo.treinar` |
| Equação da reta | `Resultado.equacao` |
| MSE e MAE | `modelo.avaliar` |
| Real × previsto | `real_previsto.png`, `real_previsto_indice.png` |
| Resíduos | `residuos.calcular`, `residuos.png` |
| Normalidade | `residuos.normalidade`, Q-Q e histograma |
| Predição de 15 horas | `modelo.prever`, `inferencia.intervalo_previsao` |

## Como rodar

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -e ".[dev]"
irrigacao resumo                    # números principais
irrigacao relatorio                 # reports/relatorio.md + 10 figuras
irrigacao prever --horas 15         # previsão com intervalo de confiança
irrigacao treinar                   # salva o modelo em models/
```

Sem o console script: `python -m irrigacao relatorio`.

## Notebook

`notebooks/desafio.ipynb` — 26 células, execução passo a passo das tarefas, com as
saídas salvas. A CI executa o notebook inteiro a cada push: se uma célula quebrar,
o build fica vermelho.

## Estrutura

```text
src/irrigacao/
  dados.py        leitura, validação, cenário com ruído
  perfil.py       descritivas, correlação, outliers
  modelo.py       divisão, treino, métricas, equação, predição
  inferencia.py   OLS: IC, p-valor, R² ajustado, intervalo de previsão
  residuos.py     resíduos e testes de normalidade
  persistencia.py salvar e carregar modelo (joblib)
  graficos.py     10 figuras
  relatorio.py    reports/relatorio.md
  cli.py          irrigacao resumo | relatorio | prever | treinar
tests/            65 testes
reports/          relatorio.md + figuras
notebooks/        desafio.ipynb executado
```

## Decisões de método

- **Divisão aleatória**, porque as observações são independentes (não é série temporal).
  Em série temporal, seria cronológica.
- **Teste de normalidade com guarda de aplicabilidade**: desvio abaixo de `1e-9`
  significa resíduo zero, não distribuição normal.
- **Cenário com ruído documentado**: semente e percentual no código, para o resultado
  ser reproduzível e não um exemplo escolhido a dedo.
- **Métricas com notação científica** quando necessário: `2,16e-24` é mais honesto que
  arredondar para `0,00`.
- **Nada de número digitado à mão** no relatório.

## Limitações

- O CSV original não permite avaliar capacidade preditiva: as métricas medem a
  proporção embutida nos dados, não generalização.
- O ruído sintético é gaussiano e multiplicativo; ruído real de campo tem outliers,
  sazonalidade e erro correlacionado com a hora do dia.
- Uma variável só. Irrigação real depende de solo, cultura, evapotranspiração e clima.
- Predição fora de 1–299 horas é extrapolação: a reta continua, a física pode não.

## Licença

MIT
