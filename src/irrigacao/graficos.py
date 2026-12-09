"""Figuras do relatório (backend Agg)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

VERDE = "#2f6f4e"
TERRA = "#b5651d"
CINZA = "#4d4d4d"
FUNDO = "#fbfbfb"


def _estilo() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": FUNDO,
            "axes.facecolor": FUNDO,
            "axes.edgecolor": "#cccccc",
            "axes.labelcolor": CINZA,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "xtick.color": CINZA,
            "ytick.color": CINZA,
            "text.color": CINZA,
            "grid.color": "#e6e6e6",
            "font.family": "DejaVu Sans",
            "figure.autolayout": True,
        }
    )


def _salvar(fig: plt.Figure, destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150)
    plt.close(fig)
    return destino


def dispersao(
    base: pd.DataFrame,
    coeficiente: float,
    intercepto: float,
    destino: Path,
    titulo: str = "Horas de irrigação × área irrigada por ângulo",
) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(9, 5))
    eixo.scatter(
        base["horas"], base["area_angulo"], s=14, color=VERDE, alpha=0.65, edgecolor="none"
    )
    eixo.plot(
        base["horas"],
        coeficiente * base["horas"] + intercepto,
        color=TERRA,
        linewidth=1.8,
        label=f"y = {coeficiente:.2f}x + {intercepto:.2f}",
    )
    eixo.set_title(titulo)
    eixo.set_xlabel("Horas de irrigação")
    eixo.set_ylabel("Área irrigada por ângulo")
    eixo.grid(linestyle=":", alpha=0.6)
    eixo.legend(frameon=False)
    return _salvar(fig, destino)


def real_versus_previsto(real: np.ndarray, previsto: np.ndarray, destino: Path) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(6.5, 6))
    eixo.scatter(real, previsto, s=18, color=VERDE, alpha=0.7, edgecolor="none")
    limite = [min(real.min(), previsto.min()), max(real.max(), previsto.max())]
    eixo.plot(limite, limite, "--", color=CINZA, linewidth=1, label="ideal (y = x)")
    eixo.set_title("Valores reais × previstos (teste)")
    eixo.set_xlabel("Real")
    eixo.set_ylabel("Previsto")
    eixo.grid(linestyle=":", alpha=0.6)
    eixo.legend(frameon=False)
    return _salvar(fig, destino)


def residuos_versus_previsto(previsto: np.ndarray, residuos: np.ndarray, destino: Path) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(9, 4.8))
    eixo.axhline(0, color=CINZA, linewidth=1)
    eixo.scatter(previsto, residuos, s=18, color=TERRA, alpha=0.7, edgecolor="none")
    eixo.set_title("Resíduos × valores previstos")
    eixo.set_xlabel("Previsto")
    eixo.set_ylabel("Resíduo (real − previsto)")
    eixo.grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def qq_plot(residuos: np.ndarray, destino: Path, titulo: str = "Q-Q plot dos resíduos") -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(6.5, 5.5))
    (osm, osr), (inclinacao, intercepto, _) = stats.probplot(residuos, dist="norm")
    eixo.scatter(osm, osr, s=18, color=VERDE, alpha=0.7, edgecolor="none")
    eixo.plot(osm, inclinacao * osm + intercepto, "--", color=TERRA, linewidth=1.4)
    eixo.set_title(titulo)
    eixo.set_xlabel("Quantis teóricos (normal)")
    eixo.set_ylabel("Quantis observados")
    eixo.grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def histograma_residuos(
    residuos: np.ndarray,
    destino: Path,
    titulo: str = "Distribuição dos resíduos",
) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(9, 4.5))
    eixo.hist(residuos, bins=24, color=VERDE, edgecolor="white", density=True)
    if float(np.std(residuos)) > 1e-9:
        x = np.linspace(float(np.min(residuos)), float(np.max(residuos)), 200)
        eixo.plot(x, stats.norm.pdf(x, np.mean(residuos), np.std(residuos)), color=TERRA)
    eixo.set_title(titulo)
    eixo.set_xlabel("Resíduo")
    eixo.set_ylabel("Densidade")
    return _salvar(fig, destino)


def gerar_todas(
    base: pd.DataFrame,
    ruidosa: pd.DataFrame,
    coeficiente: float,
    intercepto: float,
    real: np.ndarray,
    previsto: np.ndarray,
    residuos: np.ndarray,
    residuos_ruido: np.ndarray,
    pasta: Path,
) -> dict[str, Path]:
    pasta = Path(pasta)
    return {
        "dispersao": dispersao(base, coeficiente, intercepto, pasta / "dispersao.png"),
        "real_previsto": real_versus_previsto(real, previsto, pasta / "real_previsto.png"),
        "residuos": residuos_versus_previsto(previsto, residuos, pasta / "residuos.png"),
        "qq": qq_plot(residuos, pasta / "qq_residuos.png"),
        "histograma": histograma_residuos(residuos, pasta / "histograma_residuos.png"),
        "ruido": dispersao(
            ruidosa,
            coeficiente,
            intercepto,
            pasta / "dispersao_com_ruido.png",
            titulo="Cenário com erro de medição (5%)",
        ),
        "qq_ruido": qq_plot(
            residuos_ruido,
            pasta / "qq_residuos_com_ruido.png",
            titulo="Q-Q dos resíduos com ruído de 5%",
        ),
    }
