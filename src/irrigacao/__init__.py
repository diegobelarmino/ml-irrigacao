"""Análise de irrigação agrícola com regressão linear simples."""

from .dados import carregar, com_ruido, eh_deterministica, razao_media
from .inferencia import ajustar_ols, intervalo_previsao, resumo_inferencia
from .modelo import Resultado, avaliar, dividir, prever, treinar, treinar_e_avaliar
from .perfil import (
    correlacao_principal,
    correlacoes,
    descritivas,
    outliers_iqr,
    proporcionalidade,
)
from .persistencia import carregar_modelo, salvar_modelo
from .relatorio import gerar_relatorio
from .residuos import calcular, normalidade, resumo

__version__ = "0.1.0"

__all__ = [
    "Resultado",
    "ajustar_ols",
    "avaliar",
    "calcular",
    "carregar",
    "carregar_modelo",
    "com_ruido",
    "correlacao_principal",
    "correlacoes",
    "descritivas",
    "dividir",
    "eh_deterministica",
    "gerar_relatorio",
    "intervalo_previsao",
    "normalidade",
    "outliers_iqr",
    "prever",
    "proporcionalidade",
    "razao_media",
    "resumo",
    "resumo_inferencia",
    "salvar_modelo",
    "treinar",
    "treinar_e_avaliar",
]
