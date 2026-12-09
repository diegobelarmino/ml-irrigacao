import pytest

from irrigacao.perfil import (
    correlacao_principal,
    correlacoes,
    descritivas,
    outliers_iqr,
    proporcionalidade,
)


class TestDescritivas:
    def test_colunas(self, base):
        tabela = descritivas(base)

        assert list(tabela.columns) == [
            "n",
            "média",
            "desvio",
            "mínimo",
            "q1",
            "mediana",
            "q3",
            "máximo",
            "amplitude",
        ]
        assert list(tabela.index) == ["horas", "area", "area_angulo"]

    def test_valores_conhecidos(self, base):
        tabela = descritivas(base)

        assert tabela.loc["horas", "média"] == pytest.approx(150.0)
        assert tabela.loc["horas", "mediana"] == pytest.approx(150.0)
        assert tabela.loc["horas", "mínimo"] == 1
        assert tabela.loc["horas", "máximo"] == 299


class TestCorrelacao:
    def test_correlacao_perfeita(self, base):
        assert correlacao_principal(base) == pytest.approx(1.0, abs=1e-12)

    def test_pearson_e_spearman(self, base):
        matrizes = correlacoes(base)

        assert set(matrizes) == {"pearson", "spearman"}
        assert matrizes["pearson"].shape == (3, 3)

    def test_metodo_invalido(self, base):
        with pytest.raises(ValueError):
            base.corr(method="inventado")


class TestProporcionalidade:
    def test_razao_constante(self, base):
        resumo = proporcionalidade(base)

        assert resumo["std"] < 1e-9
        assert resumo["mean"] == pytest.approx(200 / 3, rel=1e-12)


class TestOutliers:
    def test_base_deterministica_nao_tem_outlier(self, base):
        info = outliers_iqr(base)

        assert set(info) == {"horas", "area", "area_angulo"}
        assert all(dados["n_outliers"] == 0 for dados in info.values())

    def test_limites_coerentes(self, base):
        info = outliers_iqr(base)["horas"]

        assert info["limite_inferior"] < info["q1"] < info["q3"] < info["limite_superior"]

    def test_outlier_artificial_e_detectado(self, base):
        com_outlier = base.copy()
        com_outlier.loc[0, "area_angulo"] = 1_000_000

        info = outliers_iqr(com_outlier)["area_angulo"]

        assert info["n_outliers"] == 1
