import numpy as np
import pytest

from irrigacao.modelo import (
    Resultado,
    avaliar,
    dividir,
    prever,
    treinar,
    treinar_e_avaliar,
)


class TestDivisao:
    def test_tamanhos(self, base):
        treino, teste = dividir(base, fracao_teste=0.2)

        assert len(treino) + len(teste) == len(base)
        assert len(teste) == 60

    def test_fracao_invalida(self, base):
        with pytest.raises(ValueError):
            dividir(base, fracao_teste=1.5)

    def test_reprodutivel(self, base):
        a, _ = dividir(base, semente=7)
        b, _ = dividir(base, semente=7)

        assert a.index.tolist() == b.index.tolist()


class TestTreino:
    def test_coeficiente_reproduz_a_razao(self, base):
        treino, _ = dividir(base)
        modelo = treinar(treino)

        assert modelo.coef_[0] == pytest.approx(200 / 3, rel=1e-9)
        assert abs(modelo.intercept_) < 1e-9

    def test_previsao_de_15_horas(self, base):
        treino, _ = dividir(base)
        modelo = treinar(treino)

        assert float(prever(modelo, 15)[0]) == pytest.approx(1000.0, rel=1e-9)

    def test_previsao_em_lote(self, base):
        treino, _ = dividir(base)
        modelo = treinar(treino)

        valores = prever(modelo, [1, 2, 3])
        assert len(valores) == 3
        assert valores[0] == pytest.approx(200 / 3, rel=1e-9)


class TestAvaliacao:
    def test_metricas_quase_zero(self, base):
        treino, teste = dividir(base)
        modelo = treinar(treino)
        metricas = avaliar(modelo, teste)

        assert metricas["mse"] < 1e-12
        assert metricas["mae"] < 1e-6
        assert metricas["r2"] == pytest.approx(1.0, abs=1e-12)

    def test_resultado_completo(self, base):
        _, resultado = treinar_e_avaliar(base)

        assert isinstance(resultado, Resultado)
        assert resultado.n_treino + resultado.n_teste == len(base)
        assert resultado.coeficiente == pytest.approx(200 / 3, rel=1e-9)

    def test_equacao_formatada(self):
        resultado = Resultado(
            coeficiente=66.6667,
            intercepto=0.0,
            mse=0.0,
            mae=0.0,
            rmse=0.0,
            r2=1.0,
            n_treino=239,
            n_teste=60,
        )

        assert resultado.equacao.startswith("y = 66.6667x + 0.0000")

    def test_equacao_com_intercepto_negativo(self):
        resultado = Resultado(
            coeficiente=10.0,
            intercepto=-2.5,
            mse=0.0,
            mae=0.0,
            rmse=0.0,
            r2=1.0,
            n_treino=1,
            n_teste=1,
        )

        assert "y = 10.0000x - 2.5000" in resultado.equacao


def test_prever_aceita_lista_vazia(base):
    treino, _ = dividir(base)
    modelo = treinar(treino)

    assert prever(modelo, np.array([], dtype=float)).size == 0
