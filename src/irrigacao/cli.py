"""Linha de comando do sistema de irrigação."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .dados import RUIDO_RELATIVO, carregar, eh_deterministica
from .inferencia import ajustar_ols, intervalo_previsao
from .modelo import prever, treinar_e_avaliar
from .perfil import correlacao_principal
from .persistencia import salvar_modelo
from .relatorio import CAMINHO_PADRAO, gerar_relatorio
from .residuos import calcular, normalidade


def _comando_resumo(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    modelo, resultado = treinar_e_avaliar(base)
    residuos = calcular(base["area_angulo"].to_numpy(), prever(modelo, base["horas"].to_numpy()))
    norm = normalidade(residuos)
    previsao = float(prever(modelo, 15)[0])

    print(f"registros:       {len(base)}")
    print(f"determinístico:  {'sim' if eh_deterministica(base) else 'não'}")
    print(f"correlação:      {correlacao_principal(base):.6f}")
    print(f"equação:         {resultado.equacao.split(' (')[0]}")
    print(f"MSE:             {resultado.mse:.3e}")
    print(f"MAE:             {resultado.mae:.3e}")
    print(f"R²:              {resultado.r2:.6f}")
    print(f"normalidade:     {norm.conclusao}")
    print(f"15 horas:        {previsao:.4f}")
    print()
    print(f"cenário com {RUIDO_RELATIVO:.0%} de ruído: rode `irrigacao relatorio` para comparar")
    return 0


def _comando_prever(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    ols = ajustar_ols(base)
    previsao = intervalo_previsao(ols, args.horas, args.nivel)

    print(f"horas de irrigação: {args.horas:g}")
    print(f"previsão:           {previsao['previsao']:.4f}")
    print(
        f"IC {args.nivel:.0%} da média: {previsao['media_inferior']:.4f} a "
        f"{previsao['media_superior']:.4f}"
    )
    print(
        f"intervalo de previsão: {previsao['observacao_inferior']:.4f} a "
        f"{previsao['observacao_superior']:.4f}"
    )
    return 0


def _comando_treinar(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    modelo, resultado = treinar_e_avaliar(base)
    destino = salvar_modelo(modelo, args.saida)

    print(f"modelo salvo em: {destino}")
    print(f"equação:         {resultado.equacao.split(' (')[0]}")
    print(f"R²:              {resultado.r2:.6f}")
    return 0


def _comando_relatorio(args: argparse.Namespace) -> int:
    destino = gerar_relatorio(
        args.saida,
        None if args.sem_figuras else args.figuras,
        dados=args.dados,
    )
    print(f"relatório: {destino}")
    if not args.sem_figuras:
        print(f"figuras:   {args.figuras}")
    return 0


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="irrigacao",
        description="Análise de irrigação agrícola com regressão linear simples.",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    resumo = sub.add_parser("resumo", help="Números principais no terminal.")
    resumo.add_argument("--dados", default=CAMINHO_PADRAO)
    resumo.set_defaults(func=_comando_resumo)

    relatorio = sub.add_parser("relatorio", help="Gera reports/relatorio.md e as figuras.")
    relatorio.add_argument("--dados", default=CAMINHO_PADRAO)
    relatorio.add_argument("--saida", default="reports/relatorio.md")
    relatorio.add_argument("--figuras", default="reports/figuras")
    relatorio.add_argument("--sem-figuras", action="store_true")
    relatorio.set_defaults(func=_comando_relatorio)

    prever = sub.add_parser("prever", help="Prevê a área para um número de horas.")
    prever.add_argument("--horas", type=float, required=True)
    prever.add_argument("--nivel", type=float, default=0.95)
    prever.add_argument("--dados", default=CAMINHO_PADRAO)
    prever.set_defaults(func=_comando_prever)

    treinar = sub.add_parser("treinar", help="Treina e salva o modelo em disco.")
    treinar.add_argument("--dados", default=CAMINHO_PADRAO)
    treinar.add_argument("--saida", default="models/modelo_irrigacao.joblib")
    treinar.set_defaults(func=_comando_treinar)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _construir_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)

    try:
        return int(args.func(args))
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
