"""Análise de irrigação agrícola com regressão linear simples."""

from .dados import carregar, com_ruido, eh_deterministica, razao_media
from .modelo import Resultado, avaliar, dividir, prever, treinar, treinar_e_avaliar
from .perfil import correlacao_principal, correlacoes, descritivas, proporcionalidade
from .relatorio import gerar_relatorio
from .residuos import calcular, normalidade, resumo

__version__ = "0.1.0"

__all__ = [
    "Resultado",
    "avaliar",
    "calcular",
    "carregar",
    "com_ruido",
    "correlacao_principal",
    "correlacoes",
    "descritivas",
    "dividir",
    "eh_deterministica",
    "gerar_relatorio",
    "normalidade",
    "prever",
    "proporcionalidade",
    "razao_media",
    "resumo",
    "treinar",
    "treinar_e_avaliar",
]
