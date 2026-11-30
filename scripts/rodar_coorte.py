"""Roda o recomendador nos 44 participantes elegíveis à inferência, nos dois modos, com o modelo de produção.

Saída: resultados/coorte_recomendacoes.csv (uma linha por pessoa × modo × plano) e
resultados/coorte_execucao.json (contagens, medianas e tempo).
Os participantes de treino estão dentro do ajuste do modelo: isto descreve o comportamento do agente
(status, reduções previstas, largura das faixas, tempo), não a qualidade da previsão.

Uso: python scripts/rodar_coorte.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cgm import config as C  # noqa: E402
from cgm.coorte import preparar_coorte, serie_d1_d6  # noqa: E402
from cgm.modelos import carregar_modelo  # noqa: E402
from cgm.recomendador import recomendar  # noqa: E402

RES = C.RAIZ / "resultados"


def main():
    t0 = time.perf_counter()
    coorte = preparar_coorte()
    modelo = carregar_modelo()
    janelas = coorte.janelas.set_index("subject")
    ids = janelas.index[janelas.elegivel_inferencia].tolist()
    linhas = []
    for s in ids:
        serie = serie_d1_d6(coorte, s)
        for modo in ("quantidades", "cardapio"):
            t = time.perf_counter()
            rec = recomendar(serie, modelo=modelo, modo=modo)
            tempo = time.perf_counter() - t
            base = {"subject": s, "modo": modo, "status": rec.status, "motivo": rec.motivo, "tempo_s": tempo,
                    "em_treino": bool(janelas.loc[s, "elegivel_treino"]),
                    "glicose_manter": (rec.previsoes.loc["Manter hábito", "glicose_d9_prevista"]
                                       if rec.previsoes is not None else np.nan)}
            if rec.status != "plano":
                linhas.append(base)
                continue
            for plano, r in rec.reducoes.iterrows():
                p = rec.previsoes.loc[plano]
                linhas.append({**base, "plano": plano, "reducao": r.reducao_prevista,
                               "faixa_inf_80": r.faixa_inf_80, "faixa_sup_80": r.faixa_sup_80,
                               "largura_pareada": r.faixa_sup_80 - r.faixa_inf_80,
                               "largura_marginal": p.faixa_sup_80 - p.faixa_inf_80,
                               "esforco": r.esforco,
                               "trocas": (int((~rec.cardapios[plano]["refeicao"].isin(["demais", "atividade"])).sum())
                                          if plano in rec.cardapios else np.nan)})
    d = pd.DataFrame(linhas)
    d.to_csv(RES / "coorte_recomendacoes.csv", index=False, float_format="%.4f")
    resumo = {}
    for modo, g in d.groupby("modo"):
        st = g.drop_duplicates("subject")["status"].value_counts().to_dict()
        pl = g.dropna(subset=["plano"])
        resumo[modo] = {
            "status": {k: int(v) for k, v in st.items()},
            "reducao_mediana": pl.groupby("plano")["reducao"].median().round(3).to_dict(),
            "esforco_mediano": pl.groupby("plano")["esforco"].median().round(4).to_dict(),
            "largura_pareada_mediana": float(pl["largura_pareada"].median()),
            "largura_marginal_mediana": float(pl["largura_marginal"].median()),
            "tempo_mediano_s": float(g["tempo_s"].median()), "tempo_max_s": float(g["tempo_s"].max())}
        if modo == "cardapio":
            resumo[modo]["trocas_medianas"] = pl.groupby("plano")["trocas"].median().to_dict()
    saida = {"pessoas": len(ids), "resumo": resumo, "tempo_total_s": round(time.perf_counter() - t0, 1)}
    (RES / "coorte_execucao.json").write_text(json.dumps(saida, indent=2, ensure_ascii=False))
    print(json.dumps(saida, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
