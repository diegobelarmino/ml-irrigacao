"""Regressão linear simples: divisão, treino, métricas e equação."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

VARIAVEL_X = "horas"
VARIAVEL_Y = "area_angulo"


@dataclass(frozen=True)
class Resultado:
    """Tudo que o relatório precisa saber sobre o modelo treinado."""

    coeficiente: float
    intercepto: float
    mse: float
    mae: float
    rmse: float
    r2: float
    n_treino: int
    n_teste: int

    @property
    def equacao(self) -> str:
        """Equação da reta no formato `y = ax + b`."""
        sinal = "+" if self.intercepto >= 0 else "-"
        return (
            f"y = {self.coeficiente:.4f}x {sinal} {abs(self.intercepto):.4f} "
            f"(área por ângulo = {self.coeficiente:.4f} × horas {sinal} {abs(self.intercepto):.4f})"
        )


def dividir(
    base: pd.DataFrame,
    fracao_teste: float = 0.2,
    semente: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide em treino e teste.

    Aqui a divisão pode ser aleatória: as observações são independentes (horas de
    irrigação não são uma série temporal). Em série temporal, seria cronológica.
    """
    if not 0 < fracao_teste < 1:
        raise ValueError("A fração de teste precisa estar entre 0 e 1.")
    treino, teste = train_test_split(base, test_size=fracao_teste, random_state=semente)
    return treino.sort_index(), teste.sort_index()


def treinar(treino: pd.DataFrame) -> LinearRegression:
    """Ajusta a reta com horas como X e área por ângulo como Y."""
    modelo = LinearRegression()
    modelo.fit(treino[[VARIAVEL_X]], treino[VARIAVEL_Y])
    return modelo


def prever(modelo: LinearRegression, horas: float | list[float]) -> np.ndarray:
    """Prevê a área por ângulo para uma ou mais horas de irrigação.

    Usa DataFrame com o nome da coluna para evitar o aviso do sklearn de feature
    names e para manter a previsão consistente com o treino.
    """
    valores = np.atleast_1d(np.asarray(horas, dtype=float))
    if valores.size == 0:
        return np.array([], dtype=float)
    quadro = pd.DataFrame({VARIAVEL_X: valores})
    return np.asarray(modelo.predict(quadro))


def avaliar(modelo: LinearRegression, teste: pd.DataFrame) -> dict[str, float]:
    """MSE, MAE, RMSE e R² no conjunto de teste."""
    real = teste[VARIAVEL_Y].to_numpy()
    previsto = prever(modelo, teste[VARIAVEL_X].to_numpy())
    return {
        "mse": float(mean_squared_error(real, previsto)),
        "mae": float(mean_absolute_error(real, previsto)),
        "rmse": float(np.sqrt(mean_squared_error(real, previsto))),
        "r2": float(r2_score(real, previsto)),
    }


def treinar_e_avaliar(
    base: pd.DataFrame,
    fracao_teste: float = 0.2,
    semente: int = 42,
) -> tuple[LinearRegression, Resultado]:
    """Atalho usado pelo relatório e pela CLI."""
    treino, teste = dividir(base, fracao_teste=fracao_teste, semente=semente)
    modelo = treinar(treino)
    metricas = avaliar(modelo, teste)
    resultado = Resultado(
        coeficiente=float(modelo.coef_[0]),
        intercepto=float(modelo.intercept_),
        n_treino=len(treino),
        n_teste=len(teste),
        **metricas,
    )
    return modelo, resultado
