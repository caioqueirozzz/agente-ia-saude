"""Dados sintéticos no formato bruto do CGMacros, para os testes rodarem sem os CSVs oficiais."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cgm.atributos import montar_tabela  # noqa: E402
from cgm.dados import preparar_serie, numerar_dias  # noqa: E402
from cgm.modelos import ModeloLinearSinais, anexar_contexto_treino, casos_completos  # noqa: E402

REFEICOES = [("breakfast", 8 * 60), ("lunch", 12 * 60 + 30), ("snack", 16 * 60), ("dinner", 19 * 60)]


def gerar_serie(n_dias=9, semente=0, escala_carb=1.0, inicio="2024-01-01", fibra_ausente_dias=()):
    """Série minuto a minuto com cabeçalhos originais do CGMacros."""
    rng = np.random.default_rng(semente)
    t = pd.date_range(inicio, periods=n_dias * 1440, freq="min")
    nivel = rng.uniform(95, 150)
    glic = nivel + 8 * np.sin(np.arange(len(t)) / 300) + rng.normal(0, 4, len(t))
    df = pd.DataFrame({"Timestamp": t, "Libre GL": glic, "Dexcom GL": glic + 3,
                       "HR": 70.0, "Calories (Activity)": rng.uniform(1.0, 2.0, len(t)),
                       "METs": 10, "Meal Type": pd.NA, "Calories": np.nan, "Carbs": np.nan,
                       "Protein": np.nan, "Fat": np.nan, "Fiber": np.nan,
                       "Amount Consumed ": np.nan, "Image path": pd.NA})
    df["Meal Type"] = df["Meal Type"].astype("object")
    df["Image path"] = df["Image path"].astype("object")
    for d in range(n_dias):
        for tipo, minuto in REFEICOES:
            i = d * 1440 + minuto + int(rng.integers(-20, 20))
            carb = escala_carb * rng.uniform(30, 80)
            df.loc[i, ["Carbs", "Protein", "Fat"]] = [carb, rng.uniform(10, 35), rng.uniform(5, 25)]
            df.loc[i, "Fiber"] = np.nan if d in fibra_ausente_dias else rng.uniform(2, 8)
            df.loc[i, "Meal Type"] = tipo.capitalize()
            df.loc[i, "Image path"] = f"fotos/{d}_{tipo}.jpg"
            pico = slice(i, min(i + 120, len(df)))
            df.loc[pico, "Libre GL"] += 0.4 * carb
    df["Libre GL"] = df["Libre GL"].clip(45, 390)
    return df


@pytest.fixture(scope="session")
def modelo_sintetico():
    series = []
    for k in range(30):
        s = preparar_serie(gerar_serie(semente=100 + k), f"S{k:02d}")
        series.append(s)
    series = pd.concat(series, ignore_index=True)
    inicios = series.groupby("subject")["data"].min()
    tabela, _ = montar_tabela(numerar_dias(series, inicios, 9))
    completos = casos_completos(tabela)
    assert len(completos) == 30
    modelo = ModeloLinearSinais(n_bootstrap=5).fit(completos)
    return anexar_contexto_treino(modelo, completos, residuos_loo=np.random.default_rng(0).normal(0, 8, 30))
