"""Roda o recomendador nos 44 participantes elegíveis à inferência, nos dois modos, com o modelo de produção.

Saída: resultados/coorte_recomendacoes.csv (uma linha por pessoa × modo × plano) e
resultados/coorte_execucao.json (contagens, medianas e tempo).
Situação de cada pessoa em relação ao treino:
- "no treino": um dos 39 casos completos (casos_completos), os únicos que entraram no ajuste;
- "elegível, mas sem atributos completos: o modelo não viu": tem D1–D9, mas falta algum gene ou o alvo;
- "fora do treino": não tem 9 dias seguidos (CGMacros-018).
Quem está no treino está dentro do ajuste do modelo: isto descreve o comportamento do agente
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
from cgm.modelos import carregar_modelo, casos_completos  # noqa: E402
from cgm.recomendador import recomendar  # noqa: E402

RES = C.RAIZ / "resultados"
SITUACOES = ["no treino", "elegível, mas sem atributos completos: o modelo não viu", "fora do treino"]


def main():
    t0 = time.perf_counter()
    coorte = preparar_coorte()
    modelo = carregar_modelo()
    janelas = coorte.janelas.set_index("subject")
    ids = janelas.index[janelas.elegivel_inferencia].tolist()
    no_treino = set(casos_completos(coorte.tabela).index)

    def situacao(s):
        if s in no_treino:
            return SITUACOES[0]
        return SITUACOES[1] if janelas.loc[s, "elegivel_treino"] else SITUACOES[2]
    linhas, tipicos, manter_q = [], [], {}
    for s in ids:
        serie = serie_d1_d6(coorte, s)
        for modo in ("quantidades", "cardapio"):
            t = time.perf_counter()
            rec = recomendar(serie, modelo=modelo, modo=modo)
            tempo = time.perf_counter() - t
            base = {"subject": s, "modo": modo, "status": rec.status, "motivo": rec.motivo, "tempo_s": tempo,
                    "situacao_treino": situacao(s),
                    "glicose_manter": (rec.previsoes.loc["Manter hábito", "glicose_d9_prevista"]
                                       if rec.previsoes is not None else np.nan)}
            if modo == "cardapio" and rec.diferenca_tipico:
                dt = rec.diferenca_tipico
                tipicos.append({"subject": s, **{f"dif_{k}": dt[k] for k in ("energia", *C.MACROS)},
                                "combinacoes": dt["combinacoes"], "vagas_por_dia": dt["vagas"],
                                "refeicoes_dia_mediana": dt["refeicoes_dia"], "refeicoes_extras": dt["refeicoes_extras"],
                                "glicose_manter_cardapio": base["glicose_manter"],
                                "glicose_manter_quantidades": manter_q.get(s, np.nan)})
            if modo == "quantidades":
                manter_q[s] = base["glicose_manter"]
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
    t = pd.DataFrame(tipicos)
    t["dif_glicose_manter"] = t["glicose_manter_cardapio"] - t["glicose_manter_quantidades"]
    t.to_csv(RES / "cardapio_tipico_vs_dia_medio.csv", index=False, float_format="%.4f")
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
    tipico = {"energia_mediana": float(t["dif_energia"].median()),
              "energia_absoluta_mediana": float(t["dif_energia"].abs().median()),
              "carboidratos_mediana": float(t["dif_carboidratos_g"].median()),
              "pessoas_com_energia_fora_de_10pct": int((t["dif_energia"].abs() > C.DESVIO_ENERGIA).sum()),
              "pessoas_com_refeicoes_extras": int(t["refeicoes_extras"].sum()),
              "glicose_manter_cardapio_menos_quantidades_mediana": float(t["dif_glicose_manter"].median()),
              "glicose_manter_diferenca_absoluta_mediana": float(t["dif_glicose_manter"].abs().median()),
              "combinacoes_medianas": float(t["combinacoes"].median()),
              "combinacoes_max": int(t["combinacoes"].max())}
    sit = d.drop_duplicates("subject").set_index("subject")["situacao_treino"]
    saida = {"pessoas": len(ids), "situacao_treino": {k: sorted(sit.index[sit.eq(k)]) if k != SITUACOES[0]
                                                      else int(sit.eq(k).sum()) for k in SITUACOES},
             "resumo": resumo, "cardapio_tipico_vs_dia_medio": tipico, "tempo_total_s": round(time.perf_counter() - t0, 1)}
    (RES / "coorte_execucao.json").write_text(json.dumps(saida, indent=2, ensure_ascii=False))
    print(json.dumps(saida, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
