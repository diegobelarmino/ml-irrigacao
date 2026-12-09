import numpy as np
import pytest

from irrigacao.residuos import calcular, normalidade, resumo


class TestCalculo:
    def test_residuo_e_diferenca(self):
        assert list(calcular(np.array([10.0, 20.0]), np.array([9.0, 21.0]))) == [1.0, -1.0]

    def test_tamanhos_diferentes(self):
        with pytest.raises(ValueError, match="mesmo tamanho"):
            calcular(np.array([1.0]), np.array([1.0, 2.0]))


class TestResumo:
    def test_estatisticas_basicas(self):
        valores = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        resultado = resumo(valores)

        assert resultado["n"] == 5
        assert resultado["media"] == pytest.approx(0.0)
        assert resultado["minimo"] == -2.0
        assert resultado["maximo"] == 2.0
        assert resultado["assimetria"] == pytest.approx(0.0, abs=1e-12)

    def test_residuos_vazios(self):
        with pytest.raises(ValueError):
            resumo(np.array([]))


class TestNormalidade:
    def test_residuos_zero_nao_sao_testaveis(self):
        resultado = normalidade(np.zeros(50))

        assert resultado.aplicavel is False
        assert "numericamente zero" in resultado.motivo
        assert resultado.normal_5 is None
        assert resultado.shapiro_p is None

    def test_ruido_normal_passa(self):
        gerador = np.random.default_rng(42)
        residuos = gerador.normal(0, 1, 300)

        resultado = normalidade(residuos)

        assert resultado.aplicavel is True
        assert resultado.shapiro_p is not None
        assert resultado.normal_5 is True

    def test_distribuicao_assimetrica_e_detectada(self):
        residuos = np.concatenate([np.zeros(100), np.ones(50) * 50])

        resultado = normalidade(residuos)

        assert resultado.aplicavel is True
        assert resultado.normal_5 is False

    def test_poucos_residuos(self):
        with pytest.raises(ValueError, match="pelo menos 3"):
            normalidade(np.array([1.0, 2.0]))

    def test_conclusao_em_texto(self):
        gerador = np.random.default_rng(1)
        resultado = normalidade(gerador.normal(0, 1, 200))

        assert "não se rejeita" in resultado.conclusao
