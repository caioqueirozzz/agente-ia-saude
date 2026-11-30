"""Treina o modelo de produção com todos os casos completos e salva em models/.

A avaliação LOO roda antes, só para registrar o erro e montar a faixa de incerteza (resíduos fora
da dobra). O modelo salvo é ajustado com todos os casos; isso é separado da avaliação.

Uso: python -m cgm.treinar_producao
"""
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn

from . import config as C
from .coorte import preparar_coorte
from .modelos import (ModeloLinearSinais, anexar_contexto_treino, avaliar_loo, casos_completos,
                      metricas, salvar_modelo)


def main():
    coorte = preparar_coorte()
    tabela = coorte.tabela
    completos = casos_completos(tabela)
    print(f"{len(coorte.janelas)} participantes; {int(coorte.janelas.elegivel_treino.sum())} elegíveis ao treino; "
          f"{int(coorte.janelas.elegivel_inferencia.sum())} à inferência; {len(completos)} casos completos.")

    def fabrica():
        return ModeloLinearSinais(n_bootstrap=0)

    previsto = avaliar_loo(fabrica, completos)
    obs = completos[C.ALVO]
    m_modelo = metricas(obs, previsto)
    m_pers = metricas(obs, completos[C.BASE])
    print(f"LOO linear com sinais: MAE {m_modelo['MAE']:.2f}, RMSE {m_modelo['RMSE']:.2f} mg/dL")
    print(f"LOO persistência:      MAE {m_pers['MAE']:.2f}, RMSE {m_pers['RMSE']:.2f} mg/dL")

    modelo = ModeloLinearSinais().fit(completos)
    anexar_contexto_treino(modelo, completos, residuos_loo=obs - previsto)
    caminho = C.PASTA_MODELOS / "modelo_producao.joblib"
    salvar_modelo(modelo, caminho, {
        "modelo": modelo.nome, "n_treino": len(completos), "semente": C.SEMENTE,
        "loo": m_modelo, "loo_persistencia": m_pers,
        "versoes": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                    "scikit-learn": sklearn.__version__},
    })
    C.PASTA_PROCESSADOS.mkdir(parents=True, exist_ok=True)
    tabela.to_parquet(C.PASTA_PROCESSADOS / "tabela_treino.parquet")
    print(f"Modelo salvo em {caminho.relative_to(C.RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
