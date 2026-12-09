"""Resíduos e testes de normalidade.

Um teste de normalidade responde: "esses resíduos são compatíveis com uma normal?".
Quando o modelo é exato, os resíduos são numericamente zero — e a pergunta perde
sentido. Não é um p-valor ruim: é um teste que não se aplica, e o código diz isso
em vez de reportar um número inventado.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

TOLERANCIA = 1e-9


@dataclass(frozen=True)
class Normalidade:
    """Resultado dos testes, com a decisão de aplicabilidade explícita."""

    aplicavel: bool
    motivo: str
    n: int
    desvio: float
    shapiro_p: float | None = None
    jarque_bera_p: float | None = None
    dagostino_p: float | None = None

    @property
    def normal_5(self) -> bool | None:
        """Decisão ao nível de 5%, ou `None` quando o teste não se aplica."""
        if not self.aplicavel or self.shapiro_p is None:
            return None
        return bool(self.shapiro_p > 0.05)

    @property
    def conclusao(self) -> str:
        if not self.aplicavel:
            return self.motivo
        if self.normal_5:
            return "não se rejeita a normalidade (p > 0,05)"
        return "rejeita-se a normalidade (p ≤ 0,05)"


def calcular(real: np.ndarray, previsto: np.ndarray) -> np.ndarray:
    """Resíduo = valor real − valor previsto."""
    real = np.asarray(real, dtype=float)
    previsto = np.asarray(previsto, dtype=float)
    if real.shape != previsto.shape:
        raise ValueError("Real e previsto precisam ter o mesmo tamanho.")
    return real - previsto


def resumo(residuos: np.ndarray) -> dict[str, float]:
    """Média, desvio, extremos, assimetria e curtose dos resíduos."""
    valores = np.asarray(residuos, dtype=float)
    if valores.size == 0:
        raise ValueError("Resíduos vazios.")
    return {
        "n": float(valores.size),
        "media": float(valores.mean()),
        "desvio": float(valores.std(ddof=1)) if valores.size > 1 else 0.0,
        "minimo": float(valores.min()),
        "maximo": float(valores.max()),
        "assimetria": float(stats.skew(valores)),
        "curtose": float(stats.kurtosis(valores)),
    }


def normalidade(residuos: np.ndarray, tolerancia: float = TOLERANCIA) -> Normalidade:
    """Roda Shapiro-Wilk, Jarque-Bera e D'Agostino, se houver variância.

    Com desvio abaixo de `tolerancia`, os resíduos são considerados numericamente
    zero e os testes são declarados inaplicáveis — evitando p-valores que só
    refletem erro de ponto flutuante.
    """
    valores = np.asarray(residuos, dtype=float)
    if valores.size < 3:
        raise ValueError("São necessários pelo menos 3 resíduos.")

    desvio = float(valores.std(ddof=1))
    if desvio < tolerancia:
        desvio_texto = f"{desvio:.2e}".replace(".", ",")
        return Normalidade(
            aplicavel=False,
            motivo=(
                f"resíduos numericamente zero (desvio {desvio_texto}): o modelo é exato e "
                "não há distribuição para testar"
            ),
            n=int(valores.size),
            desvio=desvio,
        )

    shapiro_p = float(stats.shapiro(valores).pvalue)
    jarque_p = float(stats.jarque_bera(valores).pvalue)
    dagostino_p = float(stats.normaltest(valores).pvalue) if valores.size >= 8 else None

    return Normalidade(
        aplicavel=True,
        motivo="resíduos com variância: testes aplicáveis",
        n=int(valores.size),
        desvio=desvio,
        shapiro_p=shapiro_p,
        jarque_bera_p=jarque_p,
        dagostino_p=dagostino_p,
    )
