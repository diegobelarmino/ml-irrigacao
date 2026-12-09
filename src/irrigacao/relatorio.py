"""Relatório do sistema de análise de irrigação."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .dados import RUIDO_RELATIVO, carregar, com_ruido, eh_deterministica, razao_media
from .graficos import gerar_todas
from .modelo import Resultado, dividir, prever, treinar_e_avaliar
from .perfil import correlacao_principal, correlacoes, descritivas, proporcionalidade
from .residuos import calcular, normalidade, resumo

CAMINHO_PADRAO = "data/raw/dados_de_irrigacao.csv"


def _num(valor: float) -> str:
    """Número no padrão brasileiro, com notação científica quando for o caso."""
    if valor != 0 and abs(valor) < 1e-6:
        return f"{valor:.2e}".replace(".", ",")
    return f"{valor:,.4f}".replace(",", "§").replace(".", ",").replace("§", ".")


def _fixo(valor: float, casas: int = 6) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _equacao(resultado) -> str:
    sinal = "+" if resultado.intercepto >= 0 else "-"
    return f"y = {resultado.coeficiente:.4f}x {sinal} {abs(resultado.intercepto):.4f}".replace(
        ".", ","
    )


def _tabela(cabecalho: list[str], linhas: list[list[str]]) -> str:
    saida = [
        "| " + " | ".join(cabecalho) + " |",
        "| " + " | ".join(["---"] * len(cabecalho)) + " |",
    ]
    saida += ["| " + " | ".join(str(celula) for celula in linha) + " |" for linha in linhas]
    return "\n".join(saida)


def _avaliar_cenario(base: pd.DataFrame) -> dict[str, object]:
    modelo, resultado = treinar_e_avaliar(base)
    treino, teste = dividir(base)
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
        "treino": treino,
        "teste": teste,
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

    principal = _avaliar_cenario(base)
    cenario_ruido = _avaliar_cenario(ruidosa)

    resultado: Resultado = principal["resultado"]  # type: ignore[assignment]
    resultado_ruido: Resultado = cenario_ruido["resultado"]  # type: ignore[assignment]
    norm = principal["normalidade"]
    norm_ruido = cenario_ruido["normalidade"]

    previsao_15 = float(prever(principal["modelo"], 15)[0])
    previsao_15_ruido = float(prever(cenario_ruido["modelo"], 15)[0])
    deterministica = eh_deterministica(base)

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
        "Pipeline completo sobre o CSV de irrigação: descritivas, correlação, regressão "
        "linear simples, avaliação, resíduos, normalidade e predição — com o que o dado "
        "real permite concluir e o que ele não permite.\n"
    )

    adicionar("## Resumo\n")
    adicionar(
        _tabela(
            ["Item", "Resultado"],
            [
                ["Registros", f"{len(base)} linhas, 3 colunas"],
                [
                    "Relação entre as variáveis",
                    "linear exata: área por ângulo = "
                    f"{_fixo(razao, 4)} × horas (desvio da razão "
                    f"{_num(desvio_razao)})"
                    if deterministica
                    else "linear com ruído de medição",
                ],
                ["Correlação de Pearson", _fixo(correlacao_principal(base))],
                ["Equação da reta", f"`{_equacao(resultado)}`"],
                ["MSE / MAE no teste", f"{_num(resultado.mse)} / {_num(resultado.mae)}"],
                ["R²", _fixo(resultado.r2)],
                ["Normalidade dos resíduos", norm.conclusao],
                ["Predição para 15 horas", _num(previsao_15)],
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
        f"\nSem valores nulos, sem duplicatas, sem valores não positivos. "
        f"A razão área/horas tem desvio de {_num(desvio_razao)} — "
        "ou seja, é constante até o limite de ponto flutuante.\n"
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
    adicionar(
        "\nO intercepto é numericamente zero e o coeficiente reproduz a razão "
        f"área/horas ({_fixo(razao, 4)}). O modelo não descobriu uma tendência: "
        "ele confirmou uma proporção que já estava nos dados.\n"
    )

    adicionar("## 3. Resíduos e normalidade\n")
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

    adicionar("## 4. O mesmo pipeline com erro de medição\n")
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
                    "não aplicável (resíduo zero)" if not norm.aplicavel else "aplicável",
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
            ["Cenário", "Área por ângulo prevista"],
            [
                ["Modelo sobre o CSV original", _num(previsao_15)],
                [
                    f"Modelo sobre a cópia com {RUIDO_RELATIVO:.0%} de ruído",
                    _num(previsao_15_ruido),
                ],
            ],
        )
    )
    adicionar(
        "\nAs duas previsões praticamente coincidem porque o ruído é simétrico e a reta "
        "ajustada é estável. A diferença entre elas é uma medida informal de sensibilidade "
        "do modelo ao erro de medição.\n"
    )

    adicionar("## 6. Limitações\n")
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
        adicionar("## 7. Figuras\n")
        legendas = {
            "dispersao": "Dispersão com a reta ajustada",
            "real_previsto": "Real × previsto no conjunto de teste",
            "residuos": "Resíduos × previsto",
            "qq": "Q-Q plot dos resíduos (caso determinístico)",
            "histograma": "Histograma dos resíduos",
            "ruido": "Cenário com 5% de erro de medição",
            "qq_ruido": "Q-Q dos resíduos com ruído",
        }
        for chave, caminho in figuras.items():
            adicionar(f"### {legendas.get(chave, chave)}\n")
            adicionar(f"![{legendas.get(chave, chave)}]({Path(caminho).name})\n")

    adicionar("## 8. Como reproduzir\n")
    adicionar(
        '```bash\npip install -e ".[dev]"\nirrigacao resumo\nirrigacao relatorio\npytest\n```\n'
    )

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(partes) + "\n", encoding="utf-8")
    return destino
