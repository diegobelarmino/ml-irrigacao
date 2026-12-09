from irrigacao.cli import main


def test_cli_prever(capsys):
    codigo = main(["prever", "--horas", "15"])
    saida = capsys.readouterr().out

    assert codigo == 0
    assert "previsão:           1000.0000" in saida
    assert "IC 95% da média" in saida
    assert "intervalo de previsão" in saida


def test_cli_treinar_salva_modelo(tmp_path, capsys):
    destino = tmp_path / "modelo.joblib"
    codigo = main(["treinar", "--saida", str(destino)])

    assert codigo == 0
    assert destino.exists()
    assert "modelo salvo em" in capsys.readouterr().out


def test_cli_prever_com_nivel_customizado(capsys):
    codigo = main(["prever", "--horas", "100", "--nivel", "0.8"])

    assert codigo == 0
    assert "IC 80% da média" in capsys.readouterr().out


def test_cli_arquivo_inexistente(tmp_path, capsys):
    codigo = main(["resumo", "--dados", str(tmp_path / "nada.csv")])

    assert codigo == 2
    assert "erro:" in capsys.readouterr().err
