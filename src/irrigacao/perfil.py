"""Estatísticas descritivas e correlação."""

from __future__ import annotations

import pandas as pd


def descritivas(base: pd.DataFrame) -> pd.DataFrame:
    """Tabela no formato do `describe`, com mediana no lugar do quartil redundante."""
    resumo = base.describe().T
    resumo["mediana"] = base.median()
    resumo["amplitude"] = base.max() - base.min()
    colunas = ["count", "mean", "std", "min", "25%", "mediana", "75%", "max", "amplitude"]
    return resumo[colunas].rename(
        columns={
            "count": "n",
            "mean": "média",
            "std": "desvio",
            "min": "mínimo",
            "25%": "q1",
            "75%": "q3",
            "max": "máximo",
        }
    )


def correlacoes(base: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Matriz de correlação por Pearson e por Spearman."""
    return {
        "pearson": base.corr(method="pearson"),
        "spearman": base.corr(method="spearman"),
    }


def correlacao_principal(base: pd.DataFrame, metodo: str = "pearson") -> float:
    """Correlação entre horas de irrigação e área por ângulo."""
    matriz = base.corr(method=metodo)
    return float(matriz.loc["horas", "area_angulo"])


def proporcionalidade(base: pd.DataFrame) -> pd.Series:
    """Razão área/horas: constante indica relação linear sem intercepto."""
    return (base["area_angulo"] / base["horas"]).describe()


def outliers_iqr(base: pd.DataFrame, fator: float = 1.5) -> dict[str, dict[str, float]]:
    """Conta outliers por variável pela regra de Tukey (Q1 − k·IQR, Q3 + k·IQR)."""
    resumo: dict[str, dict[str, float]] = {}
    for coluna in base.columns:
        serie = base[coluna].astype(float)
        q1, q3 = float(serie.quantile(0.25)), float(serie.quantile(0.75))
        intervalo = q3 - q1
        inferior = q1 - fator * intervalo
        superior = q3 + fator * intervalo
        fora = serie[(serie < inferior) | (serie > superior)]
        resumo[coluna] = {
            "q1": q1,
            "q3": q3,
            "iqr": intervalo,
            "limite_inferior": inferior,
            "limite_superior": superior,
            "n_outliers": float(len(fora)),
            "pct": float(100 * len(fora) / len(serie)),
        }
    return resumo
