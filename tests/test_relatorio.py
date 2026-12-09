from irrigacao.cli import main
from irrigacao.relatorio import gerar_relatorio


def test_relatorio_tem_as_secoes(tmp_path):
    texto = gerar_relatorio(tmp_path / "relatorio.md").read_text(encoding="utf-8")

    for secao in (
        "Resumo",
        "1. Dados",
        "Correlação",
        "2. Modelo",
        "3. Inferência estatística",
        "4. Resíduos e normalidade",
        "O mesmo pipeline com erro de medição",
        "5. Predição de 15 horas",
        "6. Comparação com a resolução oficial",
        "7. Limitações",
    ):
        assert secao.lower() in texto.lower()


def test_relatorio_explica_o_determinismo(tmp_path):
    texto = gerar_relatorio(tmp_path / "relatorio.md").read_text(encoding="utf-8")

    assert "determinístico" in texto
    assert "não são mérito do modelo" in texto


def test_relatorio_mostra_equacao_e_predicao(tmp_path):
    texto = gerar_relatorio(tmp_path / "relatorio.md").read_text(encoding="utf-8")

    assert "y = 66,6667x" in texto or "y = 66.6667x" in texto
    assert "Predição de 15 horas" in texto


def test_relatorio_gera_dez_figuras(tmp_path):
    gerar_relatorio(tmp_path / "relatorio.md", tmp_path / "figuras")

    pngs = sorted(p.name for p in (tmp_path / "figuras").glob("*.png"))
    assert pngs == [
        "boxplots.png",
        "dispersao.png",
        "dispersao_com_ruido.png",
        "heatmap_correlacao.png",
        "histograma_residuos.png",
        "qq_residuos.png",
        "qq_residuos_com_ruido.png",
        "real_previsto.png",
        "real_previsto_indice.png",
        "residuos.png",
    ]


def test_sem_figuras_nao_cria_pasta(tmp_path):
    gerar_relatorio(tmp_path / "relatorio.md")

    assert not (tmp_path / "figuras").exists()


def test_cli_resumo(capsys):
    codigo = main(["resumo"])
    saida = capsys.readouterr().out

    assert codigo == 0
    assert "registros:       299" in saida
    assert "determinístico:  sim" in saida
    assert "15 horas:" in saida
