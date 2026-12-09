"""Persistência simples do modelo treinado."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.linear_model import LinearRegression


def salvar_modelo(modelo: LinearRegression, caminho: str | Path) -> Path:
    """Grava o modelo em disco (joblib) e devolve o caminho."""
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, destino)
    return destino


def carregar_modelo(caminho: str | Path) -> LinearRegression:
    """Carrega um modelo salvo; falha claro se o arquivo não existir."""
    origem = Path(caminho)
    if not origem.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {origem}")
    modelo = joblib.load(origem)
    if not isinstance(modelo, LinearRegression):
        raise TypeError("O arquivo não contém um LinearRegression.")
    return modelo
