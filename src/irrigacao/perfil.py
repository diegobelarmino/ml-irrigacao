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
