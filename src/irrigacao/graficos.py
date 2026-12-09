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


def boxplots(base: pd.DataFrame, destino: Path) -> Path:
    """Distribuição das três variáveis, uma por eixo — outliers ficam visíveis."""
    _estilo()
    fig, eixos = plt.subplots(1, 3, figsize=(11, 4))
    for eixo, coluna in zip(eixos, base.columns, strict=True):
        eixo.boxplot(
            base[coluna].astype(float),
            orientation="vertical",
            patch_artist=True,
            widths=0.5,
        )
        eixo.set_title(coluna)
        eixo.set_ylabel("valor")
        eixo.grid(axis="y", linestyle=":", alpha=0.6)
    fig.suptitle("Distribuição das variáveis (regra de Tukey)")
    return _salvar(fig, destino)


def heatmap_correlacao(base: pd.DataFrame, destino: Path) -> Path:
    """Mapa de calor da correlação de Pearson, com valores anotados."""
    _estilo()
    matriz = base.corr(method="pearson")
    fig, eixo = plt.subplots(figsize=(6.5, 5))
    imagem = eixo.imshow(matriz, cmap="YlGn", vmin=-1, vmax=1)
    eixo.set_xticks(range(len(matriz)))
    eixo.set_yticks(range(len(matriz)))
    eixo.set_xticklabels(matriz.columns, rotation=30, ha="right")
    eixo.set_yticklabels(matriz.index)
    for linha in range(len(matriz)):
        for coluna in range(len(matriz)):
            eixo.text(
                coluna,
                linha,
                f"{matriz.iloc[linha, coluna]:.4f}",
                ha="center",
                va="center",
                fontsize=9,
                color="#1b1b1b",
            )
    fig.colorbar(imagem, ax=eixo, shrink=0.8)
    eixo.set_title("Correlação de Pearson")
    return _salvar(fig, destino)


def real_previsto_indice(real: np.ndarray, previsto: np.ndarray, destino: Path) -> Path:
    """Real e previsto por posição no conjunto de teste (visão do enunciado)."""
    _estilo()
    fig, eixo = plt.subplots(figsize=(10, 4.8))
    indices = range(len(real))
    eixo.plot(indices, real, "o", color=VERDE, markersize=5, label="Real")
    eixo.plot(indices, previsto, "x", color=TERRA, markersize=7, label="Previsto")
    eixo.set_title("Valores reais e previstos por observação de teste")
    eixo.set_xlabel("Observação")
    eixo.set_ylabel("Área irrigada por ângulo")
    eixo.grid(linestyle=":", alpha=0.6)
    eixo.legend(frameon=False)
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
        "boxplots": boxplots(base, pasta / "boxplots.png"),
        "heatmap": heatmap_correlacao(base, pasta / "heatmap_correlacao.png"),
        "real_indice": real_previsto_indice(real, previsto, pasta / "real_previsto_indice.png"),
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
