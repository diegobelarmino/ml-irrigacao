"""Inferência estatística sobre a reta ajustada.

O `LinearRegression` do scikit-learn devolve coeficientes, mas não diz se eles são
estatisticamente diferentes de zero. Para isso serve o OLS do statsmodels: erro
padrão, t, p-valor, intervalo de confiança e teste F — além do R² ajustado.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .modelo import VARIAVEL_X, VARIAVEL_Y


@dataclass(frozen=True)
class Inferencia:
    """Resumo inferencial do OLS."""

    inclinacao: float
    erro_padrao: float
    t: float
    p_valor: float
    ic_inferior: float
    ic_superior: float
    r2: float
    r2_ajustado: float
    f_pvalor: float
    n: int

    @property
    def significante(self) -> bool:
        """Decisão ao nível de 5%."""
        return bool(self.p_valor < 0.05)


def ajustar_ols(base: pd.DataFrame) -> sm.regression.linear_model.RegressionResultsWrapper:
    """Ajusta o modelo por mínimos quadrados ordinários, com intercepto."""
    X = sm.add_constant(base[[VARIAVEL_X]].astype(float))
    y = base[VARIAVEL_Y].astype(float)
    return sm.OLS(y, X).fit()


def resumo_inferencia(resultado) -> Inferencia:
    """Extrai os números que importam do resultado do statsmodels."""
    intervalo = resultado.conf_int().loc[VARIAVEL_X]

    return Inferencia(
        inclinacao=float(resultado.params[VARIAVEL_X]),
        erro_padrao=float(resultado.bse[VARIAVEL_X]),
        t=float(resultado.tvalues[VARIAVEL_X]),
        p_valor=float(resultado.pvalues[VARIAVEL_X]),
        ic_inferior=float(intervalo[0]),
        ic_superior=float(intervalo[1]),
        r2=float(resultado.rsquared),
        r2_ajustado=float(resultado.rsquared_adj),
        f_pvalor=float(resultado.f_pvalue),
        n=int(resultado.nobs),
    )


def intervalo_previsao(
    resultado,
    horas: float,
    nivel: float = 0.95,
) -> dict[str, float]:
    """Intervalo de confiança da média e intervalo de previsão de uma observação.

    São coisas diferentes: o primeiro diz onde está a reta; o segundo, onde deve
    cair uma medição individual — e é sempre mais largo.
    """
    if not 0 < nivel < 1:
        raise ValueError("O nível de confiança precisa estar entre 0 e 1.")

    entrada = pd.DataFrame({"const": [1.0], VARIAVEL_X: [float(horas)]})
    previsao = resultado.get_prediction(entrada).summary_frame(alpha=1 - nivel)

    return {
        "previsao": float(previsao["mean"].iloc[0]),
        "media_inferior": float(previsao["mean_ci_lower"].iloc[0]),
        "media_superior": float(previsao["mean_ci_upper"].iloc[0]),
        "observacao_inferior": float(previsao["obs_ci_lower"].iloc[0]),
        "observacao_superior": float(previsao["obs_ci_upper"].iloc[0]),
    }


def residuos_ols(resultado) -> np.ndarray:
    """Resíduos do OLS, na ordem original."""
    return np.asarray(resultado.resid, dtype=float)
