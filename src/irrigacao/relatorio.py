"""Relatório do sistema de análise de irrigação."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .dados import RUIDO_RELATIVO, carregar, com_ruido, eh_deterministica, razao_media
from .graficos import gerar_todas
from .inferencia import ajustar_ols, intervalo_previsao, resumo_inferencia
from .modelo import Resultado, dividir, prever, treinar_e_avaliar
from .perfil import (
    correlacao_principal,
    correlacoes,
    descritivas,
    outliers_iqr,
    proporcionalidade,
)
from .residuos import calcular, normalidade, resumo

CAMINHO_PADRAO = "data/raw/dados_de_irrigacao.csv"


def _num(valor: float) -> str:
    """Número no padrão brasileiro, com notação científica quando for o caso."""
    if valor != 0 and abs(valor) < 1e-6:
        return f"{valor:.2e}".replace(".", ",")
    return f"{valor:,.4f}".replace(",", "§").replace(".", ",").replace("§", ".")


def _fixo(valor: float, casas: int = 6) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _pvalor(valor: float) -> str:
    """p-valor legível: abaixo de 1e-4, dizer isso é mais honesto que 0,0000."""
    if valor < 1e-4:
        return "< 0,0001"
    return _fixo(valor, 4)


def _equacao(resultado: Resultado) -> str:
    sinal = "+" if resultado.intercepto >= 0 else "-"
    bruta = f"y = {resultado.coeficiente:.4f}x {sinal} {abs(resultado.intercepto):.4f}"
    return bruta.replace(".", ",")


def _tabela(cabecalho: list[str], linhas: list[list[str]]) -> str:
    saida = [
        "| " + " | ".join(cabecalho) + " |",
        "| " + " | ".join(["---"] * len(cabecalho)) + " |",
    ]
    saida += ["| " + " | ".join(str(celula) for celula in linha) + " |" for linha in linhas]
    return "\n".join(saida)


def _avaliar_cenario(base: pd.DataFrame) -> dict[str, object]:
    modelo, resultado = treinar_e_avaliar(base)
    _, teste = dividir(base)
    real = teste["area_angulo"].to_numpy()
    previsto = prever(modelo, teste["horas"].to_numpy())
    resid = calcular(real, previsto)
    return {
        "modelo": modelo,
        "resultado": resultado,
        "real": real,
        "previsto": previsto,
        "residuos": resid,
        "normalidade": normalidade(resid),
        "resumo_residuos": resumo(resid),
    }


def gerar_relatorio(
    destino: str | Path,
    pasta_figuras: str | Path | None = None,
    dados: str | Path = CAMINHO_PADRAO,
) -> Path:
    destino = Path(destino)
    base = carregar(dados)
    ruidosa = com_ruido(base)
    razao = razao_media(base)
    desvio_razao = float(proporcionalidade(base)["std"])
    deterministica = eh_deterministica(base)

    principal = _avaliar_cenario(base)
    cenario_ruido = _avaliar_cenario(ruidosa)
    resultado: Resultado = principal["resultado"]  # type: ignore[assignment]
    resultado_ruido: Resultado = cenario_ruido["resultado"]  # type: ignore[assignment]
    norm = principal["normalidade"]
    norm_ruido = cenario_ruido["normalidade"]

    ols = ajustar_ols(base)
    inferencia = resumo_inferencia(ols)
    previsao_15 = intervalo_previsao(ols, 15)

    figuras: dict[str, Path] = {}
    if pasta_figuras is not None:
        figuras = gerar_todas(
            base=base,
            ruidosa=ruidosa,
            coeficiente=resultado.coeficiente,
            intercepto=resultado.intercepto,
            real=principal["real"],
            previsto=principal["previsto"],
            residuos=principal["residuos"],
            residuos_ruido=cenario_ruido["residuos"],
            pasta=Path(pasta_figuras),
        )

    partes: list[str] = []
    adicionar = partes.append

    adicionar("# Análise de irrigação agrícola\n")
    adicionar(
        "Pipeline completo sobre o CSV de irrigação: EDA, correlação, outliers, regressão "
        "linear, inferência estatística, resíduos, normalidade, intervalo de previsão e "
        "predição — com o que o dado permite concluir e o que ele não permite.\n"
    )

    adicionar("## Resumo\n")
    adicionar(
        _tabela(
            ["Item", "Resultado"],
            [
                ["Registros", f"{len(base)} linhas, 3 colunas"],
                [
                    "Relação entre as variáveis",
                    f"linear exata: área por ângulo = {_fixo(razao, 4)} × horas "
                    f"(desvio da razão {_num(desvio_razao)})"
                    if deterministica
                    else "linear com ruído de medição",
                ],
                ["Correlação de Pearson", _fixo(correlacao_principal(base))],
                ["Equação da reta", f"`{_equacao(resultado)}`"],
                ["MSE / MAE no teste", f"{_num(resultado.mse)} / {_num(resultado.mae)}"],
                ["R² / R² ajustado", f"{_fixo(resultado.r2)} / {_fixo(inferencia.r2_ajustado)}"],
                ["p-valor da inclinação", _pvalor(inferencia.p_valor)],
                ["Normalidade dos resíduos", norm.conclusao],
                [
                    "Predição para 15 horas",
                    f"{_num(previsao_15['previsao'])} "
                    f"(IC 95%: {_num(previsao_15['media_inferior'])}–"
                    f"{_num(previsao_15['media_superior'])})",
                ],
            ],
        )
    )
    adicionar("")
    if deterministica:
        adicionar(
            "> **Achado principal:** o CSV é determinístico — não há ruído de medição. "
            "`área por ângulo` é exatamente proporcional a `horas`, então R² = 1 e MSE ≈ 0 "
            "não são mérito do modelo: são consequência dos dados. A análise abaixo mostra "
            "isso explicitamente e repete o pipeline num cenário com erro de medição, "
            "que é onde as métricas e os testes de normalidade passam a significar algo.\n"
        )

    adicionar("## 1. Dados\n")
    adicionar(
        _tabela(
            ["Coluna", "n", "média", "desvio", "mínimo", "mediana", "máximo"],
            [
                [
                    str(indice),
                    f"{int(linha['n'])}",
                    _num(float(linha["média"])),
                    _num(float(linha["desvio"])),
                    _num(float(linha["mínimo"])),
                    _num(float(linha["mediana"])),
                    _num(float(linha["máximo"])),
                ]
                for indice, linha in descritivas(base).iterrows()
            ],
        )
    )
    adicionar(
        "\nSem valores nulos, sem duplicatas, sem valores não positivos. "
        f"A razão área/horas tem desvio de {_num(desvio_razao)} — constante até o limite "
        "de ponto flutuante.\n"
    )

    adicionar("### Outliers (regra de Tukey)\n")
    outliers = outliers_iqr(base)
    adicionar(
        _tabela(
            ["Coluna", "Q1", "Q3", "IQR", "Limite superior", "Outliers", "%"],
            [
                [
                    coluna,
                    _num(info["q1"]),
                    _num(info["q3"]),
                    _num(info["iqr"]),
                    _num(info["limite_superior"]),
                    f"{int(info['n_outliers'])}",
                    f"{_fixo(info['pct'], 2)}%",
                ]
                for coluna, info in outliers.items()
            ],
        )
    )
    adicionar(
        "\nZero outliers nas três variáveis: a distribuição é uniforme no intervalo "
        "observado e não há ponto fora da reta. O boxplot de cada variável está no "
        "relatório — é a leitura que o IQR sozinho não mostra.\n"
    )

    matrizes = correlacoes(base)
    adicionar("### Correlação\n")
    adicionar(
        _tabela(
            ["Par", "Pearson", "Spearman"],
            [
                [
                    "horas × area_angulo",
                    _fixo(matrizes["pearson"].loc["horas", "area_angulo"]),
                    _fixo(matrizes["spearman"].loc["horas", "area_angulo"]),
                ],
                [
                    "horas × area",
                    _fixo(matrizes["pearson"].loc["horas", "area"]),
                    _fixo(matrizes["spearman"].loc["horas", "area"]),
                ],
            ],
        )
    )
    adicionar(
        "\nCorrelação 1,000000 nas duas medidas: as três colunas carregam a mesma "
        "informação em escalas diferentes (`area` = 1,5 × `area_angulo`).\n"
    )

    adicionar("## 2. Modelo\n")
    adicionar(
        f"Divisão: {resultado.n_treino} para treino e {resultado.n_teste} para teste "
        "(20%, semente 42). A divisão é aleatória porque as observações são independentes — "
        "horas de irrigação não formam uma série temporal.\n"
    )
    adicionar(
        _tabela(
            ["Métrica", "Valor"],
            [
                ["Coeficiente angular", _num(resultado.coeficiente)],
                ["Intercepto", _num(resultado.intercepto)],
                ["Equação", f"`{_equacao(resultado)}`"],
                ["MSE", _num(resultado.mse)],
                ["MAE", _num(resultado.mae)],
                ["RMSE", _num(resultado.rmse)],
                ["R²", _fixo(resultado.r2)],
            ],
        )
    )

    adicionar("\n## 3. Inferência estatística\n")
    adicionar(
        "O scikit-learn dá os coeficientes; o OLS do statsmodels diz se eles são "
        "estatisticamente diferentes de zero.\n"
    )
    adicionar(
        _tabela(
            ["Estatística", "Valor"],
            [
                ["Inclinação", _num(inferencia.inclinacao)],
                ["Erro padrão", _num(inferencia.erro_padrao)],
                ["t", _num(inferencia.t)],
                ["p-valor", _pvalor(inferencia.p_valor)],
                [
                    "IC 95% da inclinação",
                    f"{_num(inferencia.ic_inferior)} a {_num(inferencia.ic_superior)}",
                ],
                ["R² ajustado", _fixo(inferencia.r2_ajustado)],
                ["p-valor do teste F", _pvalor(inferencia.f_pvalor)],
            ],
        )
    )
    adicionar(
        f"\np-valor {_pvalor(inferencia.p_valor)} e intervalo "
        f"[{_num(inferencia.ic_inferior)}; {_num(inferencia.ic_superior)}] excluindo zero: "
        "a inclinação é distinguível de zero, mas com dados determinísticos esse teste "
        "é quase tautológico — ele confirma a proporção que o próprio CSV impõe. "
        "O intervalo é mais estreito que 1e-4, consequência da variância residual nula.\n"
    )

    adicionar("## 4. Resíduos e normalidade\n")
    resumo_res = principal["resumo_residuos"]
    adicionar(
        _tabela(
            ["Estatística", "Valor"],
            [
                ["n", f"{int(resumo_res['n'])}"],
                ["média", _num(resumo_res["media"])],
                ["desvio", _num(resumo_res["desvio"])],
                ["mínimo", _num(resumo_res["minimo"])],
                ["máximo", _num(resumo_res["maximo"])],
                ["assimetria", _num(resumo_res["assimetria"])],
                ["curtose", _num(resumo_res["curtose"])],
            ],
        )
    )
    adicionar("")
    adicionar(f"**Testes de normalidade:** {norm.conclusao}.\n")
    if not norm.aplicavel:
        adicionar(
            "Um teste de normalidade compara a forma dos resíduos com a curva normal. "
            "Aqui os resíduos são zero (diferença de arredondamento), então não existe "
            "distribuição para comparar: o p-valor seria artefato numérico. Reportar "
            "`p = 0,42` ou `p = 0,00` seria igualmente inventado.\n"
        )

    adicionar("### O mesmo pipeline com erro de medição\n")
    adicionar(
        f"Para mostrar o que a etapa de normalidade faz quando existe sinal, o pipeline "
        f"é repetido numa cópia com ruído gaussiano multiplicativo de "
        f"{RUIDO_RELATIVO:.0%} (semente fixa, documentada em `dados.py`).\n"
    )
    adicionar(
        _tabela(
            ["Métrica", "Determinístico", f"Com ruído ({RUIDO_RELATIVO:.0%})"],
            [
                ["MSE", _num(resultado.mse), _num(resultado_ruido.mse)],
                ["MAE", _num(resultado.mae), _num(resultado_ruido.mae)],
                ["R²", _fixo(resultado.r2), _fixo(resultado_ruido.r2)],
                [
                    "Normalidade dos resíduos",
                    "não aplicável (resíduo zero)",
                    "rejeita a normalidade" if norm_ruido.normal_5 is False else "não rejeita",
                ],
            ],
        )
    )
    adicionar(
        f"\nCom ruído, o R² continua alto ({_fixo(resultado_ruido.r2, 4)}), mas o teste "
        f"**rejeita** a normalidade (Shapiro-Wilk p = {_fixo(norm_ruido.shapiro_p or 0, 4)}). "
        "Isso não é falha do teste: o ruído é multiplicativo, então a variância do erro "
        "cresce junto com o nível de irrigação. Os resíduos ficam **heterocedásticos** — "
        "e um teste de normalidade detecta isso corretamente.\n"
    )
    adicionar(
        "O diagnóstico aponta o próximo passo: modelar `log(área)` ou usar mínimos "
        "quadrados ponderados. O erro seria manter o modelo linear, ver R² de 0,99 e "
        "concluir que está tudo bem — que é exatamente o que a métrica agregada esconde.\n"
    )

    adicionar("## 5. Predição de 15 horas\n")
    adicionar(
        _tabela(
            ["Medida", "Valor"],
            [
                ["Previsão pontual", _num(previsao_15["previsao"])],
                [
                    "IC 95% da média",
                    f"{_num(previsao_15['media_inferior'])} a "
                    f"{_num(previsao_15['media_superior'])}",
                ],
                [
                    "Intervalo de previsão (95%)",
                    f"{_num(previsao_15['observacao_inferior'])} a "
                    f"{_num(previsao_15['observacao_superior'])}",
                ],
                [
                    "Mesmo cálculo no cenário com ruído",
                    _num(float(prever(cenario_ruido["modelo"], 15)[0])),
                ],
            ],
        )
    )
    adicionar(
        "\nCom resíduo numericamente zero, a variância residual é nula e os dois "
        "intervalos colapsam no valor pontual — outra assinatura do dataset determinístico. "
        "No cenário com ruído eles abrem, como deveriam.\n"
    )
    adicionar(
        "O intervalo da média diz onde está a reta; o intervalo de previsão diz onde "
        "deve cair **uma medição individual**, e é sempre mais largo. Reportar só o número "
        "pontual esconde a incerteza que existe em qualquer previsão.\n"
    )

    adicionar("## 6. Comparação com a resolução oficial\n")
    adicionar(
        "A resolução de referência está publicada em `rocketseat-education/ia-para-produtos-"
        "desafio-regressao-linear`. O que ela faz e o que fica de fora:\n"
    )
    adicionar(
        _tabela(
            ["Item", "Resolução de referência", "Este projeto"],
            [
                [
                    "Origem dos dados",
                    "gera o DataFrame no próprio notebook e grava o CSV",
                    "carrega o CSV versionado, com validação",
                ],
                [
                    "EDA",
                    "describe, scatter, boxplots, heatmap de Pearson",
                    "os mesmos gráficos + outliers por IQR e proporcionalidade",
                ],
                [
                    "Métricas",
                    "MSE e MAE calculados à mão",
                    "MSE, MAE, RMSE e R², com divisão reprodutível",
                ],
                [
                    "Resíduos",
                    "o texto afirma normalidade, mas o código não calcula nenhum teste",
                    "Shapiro-Wilk, Jarque-Bera, D'Agostino, com guarda de aplicabilidade",
                ],
                [
                    "Inferência",
                    "importa `statsmodels` e não usa",
                    "OLS com erro padrão, IC 95%, p-valor e R² ajustado",
                ],
                [
                    "Predição",
                    "valor pontual para 15 horas",
                    "valor pontual + IC da média + intervalo de previsão",
                ],
                [
                    "Real × previsto",
                    "plota por índice, escondendo o X",
                    "por índice e por valor, com linha ideal",
                ],
                [
                    "Reprodutibilidade",
                    "notebook apenas",
                    "pacote + CLI + 60 testes + notebook executado na CI",
                ],
            ],
        )
    )
    adicionar(
        "\nA diferença mais séria não é de ferramenta: é de método. A referência declara "
        '"resíduos aproximadamente normais" sem calcular nada — a conclusão não tem '
        "respaldo no código. Aqui a mesma conclusão só é permitida quando o teste é "
        "aplicável, e o relatório mostra o caso em que ele não é.\n"
    )

    adicionar("## 7. Limitações\n")
    adicionar(
        "- O CSV original não tem ruído: as métricas de erro são ~0 e não avaliam "
        "capacidade preditiva. Elas apenas confirmam a proporção embutida nos dados.\n"
        "- O ruído sintético é gaussiano e multiplicativo. Ruído real de campo costuma "
        "ter outliers, sazonalidade e erro correlacionado com a hora do dia.\n"
        "- O modelo tem uma única variável. Em irrigação real, entram tipo de solo, "
        "cultura, evapotranspiração e clima — e a relação deixa de ser uma reta.\n"
        "- Predição fora do intervalo observado (1 a 299 horas) é extrapolação: "
        "a reta continua, a física pode não continuar.\n"
    )

    if figuras:
        adicionar("## 8. Figuras\n")
        legendas = {
            "dispersao": "Dispersão com a reta ajustada",
            "boxplots": "Distribuição das três variáveis",
            "heatmap": "Mapa de calor da correlação",
            "real_previsto": "Real × previsto (por valor)",
            "real_indice": "Real × previsto (por observação)",
            "residuos": "Resíduos × previsto",
            "qq": "Q-Q plot dos resíduos (caso determinístico)",
            "histograma": "Histograma dos resíduos",
            "ruido": "Cenário com 5% de erro de medição",
            "qq_ruido": "Q-Q dos resíduos com ruído",
        }
        for chave, caminho in figuras.items():
            adicionar(f"### {legendas.get(chave, chave)}\n")
            adicionar(f"![{legendas.get(chave, chave)}]({Path(caminho).name})\n")

    adicionar("## 9. Como reproduzir\n")
    adicionar(
        "```bash\n"
        'pip install -e ".[dev]"\n'
        "irrigacao resumo\n"
        "irrigacao relatorio\n"
        "irrigacao prever --horas 15\n"
        "pytest\n"
        "```\n"
    )

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(partes) + "\n", encoding="utf-8")
    return destino
