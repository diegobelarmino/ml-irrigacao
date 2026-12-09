"""Leitura do CSV de irrigação e geração de um cenário com ruído.

O CSV do desafio é **determinístico**: `área por ângulo` é exatamente
(200/3) × `horas`, sem ruído de medição. Isso não é um problema de código, é uma
característica dos dados — e muda o que faz sentido concluir (R² = 1, resíduo
numericamente zero, teste de normalidade degenerado).

Para mostrar como a análise se comporta em dados reais, `com_ruido()` cria uma
versão com erro de medição gaussiano, com semente fixa e percentual documentado.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUNAS_ORIGINAIS = {
    "Horas de Irrigação": "horas",
    "Área Irrigada": "area",
    "Área Irrigada por Ângulo": "area_angulo",
}

RUIDO_RELATIVO = 0.05
SEMENTE = 42


class ErroDeDados(ValueError):
    """O arquivo não tem o formato esperado."""


def carregar(caminho: str | Path) -> pd.DataFrame:
    """Lê o CSV, renomeia as colunas para nomes curtos e valida os dados."""
    origem = Path(caminho)
    if not origem.exists():
        raise ErroDeDados(f"Arquivo não encontrado: {origem}")

    base = pd.read_csv(origem)
    base.columns = [coluna.strip() for coluna in base.columns]
    faltando = [coluna for coluna in COLUNAS_ORIGINAIS if coluna not in base.columns]
    if faltando:
        raise ErroDeDados(f"Colunas ausentes: {', '.join(faltando)}")

    base = base.rename(columns=COLUNAS_ORIGINAIS)
    base = base[list(COLUNAS_ORIGINAIS.values())].apply(pd.to_numeric, errors="coerce")
    validar(base)
    return base.reset_index(drop=True)


def validar(base: pd.DataFrame) -> None:
    """Falha cedo se houver nulo, valor não positivo ou base pequena demais."""
    if base.isna().any().any():
        raise ErroDeDados("A base tem valores nulos ou não numéricos.")
    if (base <= 0).any().any():
        raise ErroDeDados("Todas as variáveis precisam ser positivas.")
    if len(base) < 30:
        raise ErroDeDados("Base pequena demais para treinar e avaliar.")


def com_ruido(
    base: pd.DataFrame,
    ruido_relativo: float = RUIDO_RELATIVO,
    semente: int = SEMENTE,
) -> pd.DataFrame:
    """Devolve uma cópia com erro de medição gaussiano em `area_angulo`.

    O ruído é multiplicativo: cada observação recebe ±`ruido_relativo` em média,
    o que mantém a escala dos dados e permite comparar métricas com o original.
    """
    if ruido_relativo <= 0:
        raise ValueError("O ruído precisa ser positivo.")

    gerador = np.random.default_rng(semente)
    ruidosa = base.copy()
    fator = 1 + gerador.normal(0, ruido_relativo, size=len(base))
    ruidosa["area_angulo"] = ruidosa["area_angulo"] * fator
    return ruidosa


def eh_deterministica(base: pd.DataFrame, tolerancia: float = 1e-9) -> bool:
    """`True` quando `area_angulo` é exatamente proporcional a `horas`."""
    razao = base["area_angulo"] / base["horas"]
    return bool(razao.std() < tolerancia)


def razao_media(base: pd.DataFrame) -> float:
    """Área por ângulo por hora de irrigação (inclinação teórica da reta)."""
    return float((base["area_angulo"] / base["horas"]).mean())
