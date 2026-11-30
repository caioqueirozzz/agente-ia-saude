"""Treina os modelos de produção com todos os casos completos e salva em models/.

- modelo_producao.joblib: o modelo do AG da Fase 3. Segue a regra gravada em
  resultados/selecao_linear_execucao.json: se a seleção por AG venceu (MAE externo < 10,05),
  é o linear com sinais só com os grupos escolhidos; senão, o linear com sinais com os 15 genes.
- modelo_alternativo.joblib: ensemble de MLPs com a arquitetura da neuroevolução final
  (resultados/neuroevolucao_execucao.json). Aparece no app como alternativa, com MAE pior.

A faixa de incerteza usa os resíduos das dobras EXTERNAS do LOO aninhado (resultados/*_dobras.csv),
não um LOO refeito depois da seleção, que seria otimista.

Uso: python -m cgm.treinar_producao   (depois de rodar os scripts das Fases 2 e de seleção)
"""
import json
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn

from . import config as C
from . import neuro
from .coorte import preparar_coorte
from .modelos import (ModeloLinearSinais, anexar_contexto_treino, avaliar_loo, casos_completos,
                      metricas, salvar_modelo)

RES = C.RAIZ / "resultados"
VERSOES = {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
           "scikit-learn": sklearn.__version__}


def modelo_linear_decidido(tabela):
    """Devolve (modelo não ajustado, previsões das dobras externas, descrição da decisão)."""
    arq = RES / "selecao_linear_execucao.json"
    if arq.is_file():
        dec = json.loads(arq.read_text())
        if dec["substitui"]:
            grupos = dec["selecao_final_39"]
            genes = [i for i, g in enumerate(C.GENES) if any(g.endswith(m) for m in grupos)]
            hist = C.HISTORICO_BASICO + (C.HISTORICO_GLICEMICO if "hist_glicemico" in grupos else [])
            nomes = ", ".join(C.ROTULOS[m].split(" (")[0].lower() for m in grupos if m in C.ROTULOS)
            modelo = ModeloLinearSinais(historico=hist, genes=genes,
                                        nome=f"Linear com sinais, seleção por AG ({nomes})")
            dobras = pd.read_csv(RES / "selecao_linear_dobras.csv", index_col=0)
            return modelo, dobras["previsto"].reindex(tabela.index), dec["decisao"]
    modelo = ModeloLinearSinais()
    previsto = avaliar_loo(lambda: ModeloLinearSinais(n_bootstrap=0), tabela)
    return modelo, previsto, "sem seleção registrada: linear com sinais com os 15 genes"


def main():
    coorte = preparar_coorte()
    tabela = casos_completos(coorte.tabela)
    obs = tabela[C.ALVO]
    print(f"{len(coorte.janelas)} participantes; {int(coorte.janelas.elegivel_treino.sum())} elegíveis ao treino; "
          f"{int(coorte.janelas.elegivel_inferencia.sum())} à inferência; {len(tabela)} casos completos.")
    m_pers = metricas(obs, tabela[C.BASE])
    print(f"LOO persistência: MAE {m_pers['MAE']:.2f} mg/dL")

    modelo, previsto, decisao = modelo_linear_decidido(tabela)
    m = metricas(obs, previsto)
    modelo.fit(tabela)
    anexar_contexto_treino(modelo, tabela, residuos_loo=obs - previsto)
    salvar_modelo(modelo, C.PASTA_MODELOS / "modelo_producao.joblib", {
        "modelo": modelo.nome, "decisao": decisao, "n_treino": len(tabela), "semente": C.SEMENTE,
        "historico": modelo.historico, "genes": [C.GENES[i] for i in modelo.indices_genes],
        "loo_externo": m, "loo_persistencia": m_pers, "versoes": VERSOES})
    print(f"Produção: {modelo.nome} — MAE externo {m['MAE']:.2f} ({decisao})")

    arq = RES / "neuroevolucao_execucao.json"
    if arq.is_file():
        p = json.loads(arq.read_text())["producao"]
        arquitetura = neuro.Arquitetura(tuple(p["grupos"]), p["neuronios"], p["camadas"],
                                        p["log_alpha"], p["ativacao"])
        alt = neuro.EnsembleMLP(arquitetura).fit(tabela)
        dobras = pd.read_csv(RES / "neuroevolucao_dobras.csv", index_col=0)
        prev_alt = dobras["prev_ensemble"].reindex(tabela.index)
        m_alt = metricas(obs, prev_alt)
        anexar_contexto_treino(alt, tabela, residuos_loo=obs - prev_alt)
        salvar_modelo(alt, C.PASTA_MODELOS / "modelo_alternativo.joblib", {
            "modelo": alt.nome, "arquitetura": arquitetura.descricao(), "grupos": arquitetura.grupos,
            "n_treino": len(tabela), "loo_externo": m_alt, "versoes": VERSOES})
        print(f"Alternativo: {alt.nome} ({arquitetura.descricao()}) — MAE externo {m_alt['MAE']:.2f}")

    C.PASTA_PROCESSADOS.mkdir(parents=True, exist_ok=True)
    coorte.tabela.to_parquet(C.PASTA_PROCESSADOS / "tabela_treino.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
