import pytest

from irrigacao.inferencia import (
    ajustar_ols,
    intervalo_previsao,
    residuos_ols,
    resumo_inferencia,
)


class TestOLS:
    def test_inclinacao_e_intervalo(self, base):
        resultado = resumo_inferencia(ajustar_ols(base))

        inclinacao = 200 / 3
        assert resultado.inclinacao == pytest.approx(inclinacao, rel=1e-9)
        # O limite pode cair no último bit do float; a tolerância evita falso negativo.
        assert resultado.ic_inferior <= inclinacao + 1e-9
        assert resultado.ic_superior >= inclinacao - 1e-9
        assert resultado.significante is True

    def test_r2_ajustado(self, base):
        resultado = resumo_inferencia(ajustar_ols(base))

        assert resultado.r2_ajustado == pytest.approx(1.0, abs=1e-9)
        assert resultado.n == 299

    def test_erro_padrao_numericamente_zero(self, base):
        resultado = resumo_inferencia(ajustar_ols(base))

        assert resultado.erro_padrao < 1e-9
        assert abs(resultado.p_valor) < 1e-6

    def test_residuos_do_ols(self, base):
        residuos = residuos_ols(ajustar_ols(base))

        assert len(residuos) == len(base)
        assert max(abs(residuos)) < 1e-9


class TestIntervaloDePrevisao:
    def test_previsao_de_15_horas(self, base):
        ols = ajustar_ols(base)
        previsao = intervalo_previsao(ols, 15)

        assert previsao["previsao"] == pytest.approx(1000.0, rel=1e-9)
        assert previsao["media_inferior"] <= previsao["previsao"] <= previsao["media_superior"]
        assert (
            previsao["observacao_inferior"]
            <= previsao["previsao"]
            <= previsao["observacao_superior"]
        )

    def test_intervalos_colapsam_com_residuo_zero(self, base):
        previsao = intervalo_previsao(ajustar_ols(base), 15)

        largura_media = previsao["media_superior"] - previsao["media_inferior"]
        largura_obs = previsao["observacao_superior"] - previsao["observacao_inferior"]

        assert largura_media < 1e-6
        assert largura_obs < 1e-6

    def test_nivel_invalido(self, base):
        ols = ajustar_ols(base)

        with pytest.raises(ValueError):
            intervalo_previsao(ols, 15, nivel=1.5)

    def test_nivel_menor_estreita_o_intervalo(self, base):
        ols = ajustar_ols(base)
        largo = intervalo_previsao(ols, 15, nivel=0.99)
        estreito = intervalo_previsao(ols, 15, nivel=0.80)

        largura_larga = largo["observacao_superior"] - largo["observacao_inferior"]
        largura_estreita = estreito["observacao_superior"] - estreito["observacao_inferior"]

        assert largura_estreita <= largura_larga
