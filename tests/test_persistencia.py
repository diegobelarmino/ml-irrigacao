import pytest

from irrigacao.modelo import dividir, treinar
from irrigacao.persistencia import carregar_modelo, salvar_modelo


def test_salvar_e_carregar(base, tmp_path):
    treino, _ = dividir(base)
    modelo = treinar(treino)
    caminho = salvar_modelo(modelo, tmp_path / "modelo.joblib")
    recarregado = carregar_modelo(caminho)

    assert recarregado.coef_[0] == pytest.approx(modelo.coef_[0])
    assert recarregado.intercept_ == pytest.approx(modelo.intercept_)


def test_cria_diretorio(base, tmp_path):
    treino, _ = dividir(base)
    modelo = treinar(treino)

    caminho = salvar_modelo(modelo, tmp_path / "sub" / "dir" / "modelo.joblib")
    assert caminho.exists()


def test_arquivo_inexistente(tmp_path):
    with pytest.raises(FileNotFoundError):
        carregar_modelo(tmp_path / "nada.joblib")


def test_arquivo_com_tipo_errado(tmp_path):
    import joblib

    caminho = tmp_path / "objeto.joblib"
    joblib.dump({"nao": "e um modelo"}, caminho)

    with pytest.raises(TypeError, match="LinearRegression"):
        carregar_modelo(caminho)
