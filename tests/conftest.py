from pathlib import Path

import pandas as pd
import pytest

from irrigacao.dados import carregar

RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "data" / "raw" / "dados_de_irrigacao.csv"


@pytest.fixture(scope="session")
def base() -> pd.DataFrame:
    return carregar(CSV)


@pytest.fixture
def csv_pequeno(tmp_path) -> Path:
    destino = tmp_path / "irrigacao.csv"
    pd.DataFrame(
        {
            "Horas de Irrigação": range(1, 41),
            "Área Irrigada": [h * 100 for h in range(1, 41)],
            "Área Irrigada por Ângulo": [h * 200 / 3 for h in range(1, 41)],
        }
    ).to_csv(destino, index=False)
    return destino
