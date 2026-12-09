import pandas as pd
import pytest

from irrigacao.dados import (
    ErroDeDados,
    carregar,
    com_ruido,
    eh_deterministica,
    razao_media,
)


class TestCarregar:
    def test_le_e_renomeia_colunas(self, base):
        assert list(base.columns) == ["horas", "area", "area_angulo"]
        assert len(base) == 299
        assert base["horas"].min() == 1
        assert base["horas"].max() == 299

    def test_sem_nulos(self, base):
        assert not base.isna().any().any()

    def test_arquivo_inexistente(self, tmp_path):
        with pytest.raises(ErroDeDados, match="não encontrado"):
            carregar(tmp_path / "nada.csv")

    def test_coluna_ausente(self, tmp_path):
        caminho = tmp_path / "sem_coluna.csv"
        pd.DataFrame({"Horas de Irrigação": [1, 2], "Área Irrigada": [100, 200]}).to_csv(
            caminho, index=False
        )

        with pytest.raises(ErroDeDados, match="Colunas ausentes"):
            carregar(caminho)

    def test_valor_nao_numerico(self, tmp_path):
        caminho = tmp_path / "texto.csv"
        pd.DataFrame(
            {
                "Horas de Irrigação": ["um", 2, 3],
                "Área Irrigada": [100, 200, 300],
                "Área Irrigada por Ângulo": [66.6, 133.3, 200.0],
            }
        ).to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="nulos ou não numéricos"):
            carregar(caminho)

    def test_valor_nao_positivo(self, tmp_path):
        caminho = tmp_path / "zero.csv"
        pd.DataFrame(
            {
                "Horas de Irrigação": [0, 2, 3],
                "Área Irrigada": [100, 200, 300],
                "Área Irrigada por Ângulo": [66.6, 133.3, 200.0],
            }
        ).to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="positivas"):
            carregar(caminho)

    def test_base_pequena(self, csv_pequeno, tmp_path):
        caminho = tmp_path / "curta.csv"
        pd.read_csv(csv_pequeno).head(10).to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="pequena demais"):
            carregar(caminho)


class TestDeterminismo:
    def test_csv_do_desafio_e_deterministico(self, base):
        assert eh_deterministica(base) is True

    def test_razao_e_200_por_3(self, base):
        assert razao_media(base) == pytest.approx(200 / 3, rel=1e-12)

    def test_base_com_ruido_nao_e_deterministica(self, base):
        assert eh_deterministica(com_ruido(base)) is False


class TestRuido:
    def test_reprodutivel(self, base):
        a = com_ruido(base, semente=7)
        b = com_ruido(base, semente=7)

        pd.testing.assert_frame_equal(a, b)

    def test_nao_altera_a_base_original(self, base):
        antes = base.copy()
        com_ruido(base)

        pd.testing.assert_frame_equal(base, antes)

    def test_preserva_a_escala(self, base):
        ruidosa = com_ruido(base, ruido_relativo=0.05)

        assert ruidosa["area_angulo"].mean() == pytest.approx(base["area_angulo"].mean(), rel=0.05)

    def test_ruido_invalido(self, base):
        with pytest.raises(ValueError):
            com_ruido(base, ruido_relativo=0)
