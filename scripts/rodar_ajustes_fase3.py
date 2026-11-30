"""Ajustes da Fase 3 pedidos na revisão.

1. Correlação entre incerteza e esforço nos pontos da frente (NSGA-II com 3 objetivos), nos 44
   participantes elegíveis à inferência, nos dois modos (no cardápio, com o esforço por vagas trocadas
   em relação ao cardápio típico). Decisão da revisão: o NSGA-II usa 2 objetivos (glicose prevista ×
   esforço) nos dois modos; a correlação é registrada para justificar, e a incerteza fica na saída
   como faixa de 80% de cada plano. Também registramos quanto o cardápio típico se afasta do padrão.
   Comparação: 2 × 3 objetivos com 5 sementes (hipervolume 2D redução × esforço e redução do Intenso).
2. Ablação da restrição de Mahalanobis.
   - Cardápio: NSGA-II com e sem a restrição. Quantos cardápios ela barra (na população final sem a
     restrição e em sorteios aleatórios que já cumprem energia, repetição e limite por gene) e quanto
     muda a redução prevista de cada plano.
   - Quantidades e cardápio: conta, em todas as avaliações do NSGA-II, quantos indivíduos violam a
     restrição. Diferenças de redução entre "com" e "sem" vêm de trajetórias de busca diferentes
     a partir da primeira avaliação barrada.
Os dois blocos usam o modelo de produção e as preferências padrão (limite de ±30% por gene também no
cardápio).

Uso: python scripts/rodar_ajustes_fase3.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from cgm import config as C  # noqa: E402
from cgm import nsga2  # noqa: E402
from cgm.cardapio import montar_cardapio  # noqa: E402
from cgm.coorte import preparar_coorte, serie_d1_d6  # noqa: E402
from cgm.modelos import carregar_modelo  # noqa: E402
from cgm.recomendador import (Recomendacao, avaliador_cardapio, contexto_cardapio, escolher_planos, nsga_cardapio,  # noqa: E402
                              nsga_quantidades, preparar_contexto, recomendar)

RES = C.RAIZ / "resultados"
LIMIAR_CORRELACAO = 0.9
REF_ESFORCO = {"quantidades": 0.35, "cardapio": 1.05}   # ponto de referência do hipervolume (esforço)
MIN_PONTOS = 5


def correlacoes(subject, serie, modelo):
    linhas = []
    for modo in ("quantidades", "cardapio"):
        rec = recomendar(serie, modelo=modelo, modo=modo, n_objetivos=3)
        fr = rec.fronteira
        n = 0 if fr is None else len(fr)
        r = np.nan
        if n >= MIN_PONTOS and fr["esforco"].std() > 0 and fr["incerteza"].std() > 0:
            r = float(np.corrcoef(fr["esforco"], fr["incerteza"])[0, 1])
        ctx = rec.contexto
        x0 = (np.zeros((3, 5)) if ctx is None or ctx.x_manter is None else ctx.x_manter.reshape(3, 5))
        linhas.append({"subject": subject, "modo": modo, "status": rec.status, "pontos_frente": n,
                       "correlacao_esforco_incerteza": r,
                       "glicose_manter": np.nan if ctx is None else ctx.glicose_manter,
                       "manter_desvio_carboidratos": x0[0, 0], "manter_desvio_energia":
                           np.nan if ctx is None else float(x0[0, :3] @ (C.PESOS_ENERGIA[:3] * ctx.padrao.to_numpy()[:3])
                                                            / (C.PESOS_ENERGIA[:3] @ ctx.padrao.to_numpy()[:3]))})
    return linhas


def comparar_objetivos(subject, serie, modelo, sementes=5):
    linhas = []
    for modo in ("quantidades", "cardapio"):
        for k in (2, 3):
            for s in range(sementes):
                rec = recomendar(serie, modelo=modelo, modo=modo, n_objetivos=k, semente=s)
                if rec.status != "plano":
                    continue
                fr = rec.fronteira
                F2 = np.column_stack([-fr["reducao_prevista"], fr["esforco"]])
                linhas.append({"subject": subject, "modo": modo, "n_objetivos": k, "semente": s,
                               "intenso": float(rec.reducoes["reducao_prevista"].max()),
                               "hipervolume": nsga2.hipervolume_2d(F2, np.array([1.0, REF_ESFORCO[modo]]))})
    return linhas


class ContaPlaus:
    """Embrulha a Plausibilidade e conta quantas avaliações violam a restrição."""

    def __init__(self, plaus):
        self.p, self.n, self.violam, self.razao_max = plaus, 0, 0, 0.0

    def violacao(self, x, limite):
        v = self.p.violacao(x, limite)
        self.n += len(v)
        self.violam += int((v > 0).sum())
        self.razao_max = max(self.razao_max, float(self.p.distancia(x).max() / limite))
        return v

    def __getattr__(self, nome):
        return getattr(self.p, nome)


def _planos(ctx, X, res):
    frente = res.frente()
    if not len(frente):
        return {}, frente
    _, _, glic = ctx.avaliar(X[frente])
    F = res.F[frente]                         # coluna 1 = esforço do cardápio (vagas trocadas)
    return {k: frente[i] for k, i in escolher_planos(F, glic, ctx.glicose_manter).items()}, frente


def ablacao(subject, serie, modelo, n_objetivos):
    prep = preparar_contexto(serie, modelo=modelo, modo="cardapio", n_objetivos=n_objetivos)
    if isinstance(prep, Recomendacao):
        return [], []
    ctx, serie6, _ = prep
    ctx.n_objetivos = n_objetivos
    linhas_q, linhas_c = [], []

    # Quantidades: quantas avaliações a restrição barra
    if ctx.dominio is not None and ctx.glicose_manter > C.PISO_GLICOSE:
        conta = ContaPlaus(ctx.plaus)
        ctx.plaus = conta
        nsga_quantidades(ctx, C.SEMENTE, C.POPULACAO_NSGA, C.GERACOES_NSGA)
        ctx.plaus = conta.p
        linhas_q.append({"subject": subject, "avaliacoes": conta.n, "violam_mahalanobis": conta.violam,
                         "maior_distancia_sobre_limite": conta.razao_max})

    card = montar_cardapio(serie6, ctx.padrao, ctx.confiavel)
    if card is None:
        return linhas_q, linhas_c
    ctx = contexto_cardapio(ctx, card)
    if ctx.glicose_manter <= C.PISO_GLICOSE:
        return linhas_q, linhas_c
    plaus, limite = ctx.plaus, ctx.limite_plaus
    resultados = {}
    conta = ContaPlaus(plaus)
    for rotulo, usar in (("com", True), ("sem", False)):
        ctx.plaus = conta if usar else None
        res, X = nsga_cardapio(ctx, card, {}, C.SEMENTE, C.POPULACAO_NSGA, C.GERACOES_NSGA)
        ctx.plaus = plaus
        resultados[rotulo] = (res, X, *_planos(ctx, X, res))
    res_sem, X_sem, planos_sem, frente_sem = resultados["sem"]
    viol_final = plaus.violacao(X_sem, limite) > 0
    # sorteios aleatórios: entre os que cumprem energia/repetição/limite por gene, quantos a restrição barra
    ctx.plaus = None
    avaliar_sem = avaliador_cardapio(ctx, card, {})
    ctx.plaus = plaus
    rng = np.random.default_rng(C.SEMENTE)
    pop = card.sortear(C.POPULACAO_NSGA * (C.GERACOES_NSGA + 1), rng)
    _, v_outros = avaliar_sem(pop)
    cumpre = v_outros <= 0
    barra = plaus.violacao(card.desvios(pop[cumpre], ctx.confiavel.to_numpy()), limite) > 0
    base = {"subject": subject,
            "frac_pop_final_sem_restricao_que_violaria": float(viol_final[res_sem.violacao <= 0].mean())
            if (res_sem.violacao <= 0).any() else np.nan,
            "avaliacoes_com_restricao": conta.n, "avaliacoes_que_violam": conta.violam,
            "sorteios_que_cumprem_outras": int(cumpre.sum()),
            "sorteios_barrados_por_mahalanobis": int(barra.sum())}
    for plano in ("Conservador", "Equilibrado", "Intenso"):
        linha = dict(base, plano=plano)
        for rotulo in ("com", "sem"):
            res, X, planos, _ = resultados[rotulo]
            if plano in planos:
                i = planos[plano]
                _, _, g = ctx.avaliar(X[i][None])
                linha[f"reducao_{rotulo}"] = float(ctx.glicose_manter - g[0])
                linha[f"esforco_{rotulo}"] = float(res.F[i, 1])
                if rotulo == "sem":
                    linha["plano_sem_violaria"] = bool(plaus.violacao(X[i][None], limite)[0] > 0)
        linhas_c.append(linha)
    return linhas_q, linhas_c


def main():
    t0 = time.perf_counter()
    coorte = preparar_coorte()
    modelo = carregar_modelo()
    ids = coorte.janelas.loc[coorte.janelas.elegivel_inferencia, "subject"].tolist()
    series = {s: serie_d1_d6(coorte, s) for s in ids}
    par = Parallel(n_jobs=-1)

    cor = pd.DataFrame(sum(par(delayed(correlacoes)(s, series[s], modelo) for s in ids), []))
    cor.to_csv(RES / "fase3_correlacao_incerteza.csv", index=False, float_format="%.4f")
    resumo_cor = {}
    for modo, g in cor.groupby("modo"):
        r = g["correlacao_esforco_incerteza"].dropna()
        resumo_cor[modo] = {"pessoas_com_frente": int(len(r)), "mediana": float(r.median()),
                            "p25": float(r.quantile(0.25)), "minimo": float(r.min()),
                            "pessoas_acima_de_0_9": int((r > LIMIAR_CORRELACAO).sum())}
    acima = {modo: r["mediana"] > LIMIAR_CORRELACAO for modo, r in resumo_cor.items()}
    n_obj = {"quantidades": 2, "cardapio": 2}
    manter = cor.pivot_table(index="subject", columns="modo", values="glicose_manter")
    dc = cor.loc[cor["modo"].eq("cardapio")]
    resumo_tipico = {"pessoas": int(dc["glicose_manter"].notna().sum()),
                     "glicose_manter_quantidades_mediana": float(manter["quantidades"].median()),
                     "glicose_manter_cardapio_mediana": float(manter["cardapio"].median()),
                     "diferenca_mediana_cardapio_menos_quantidades": float((manter["cardapio"] - manter["quantidades"]).median()),
                     "desvio_carboidratos_d7_mediano": float(dc["manter_desvio_carboidratos"].median()),
                     "desvio_energia_mediano": float(dc["manter_desvio_energia"].median()),
                     "pessoas_manter_cardapio_abaixo_do_piso": int((manter["cardapio"] <= C.PISO_GLICOSE).sum()),
                     "pessoas_manter_quantidades_abaixo_do_piso": int((manter["quantidades"] <= C.PISO_GLICOSE).sum())}
    print(json.dumps({"correlacao": resumo_cor, "cardapio_tipico": resumo_tipico}, indent=2, ensure_ascii=False))

    obj = pd.DataFrame(sum(par(delayed(comparar_objetivos)(s, series[s], modelo) for s in ids), []))
    obj.to_csv(RES / "fase3_objetivos_2x3.csv", index=False, float_format="%.4f")
    p = obj.groupby(["modo", "subject", "n_objetivos"])[["intenso", "hipervolume"]].median().unstack("n_objetivos")
    resumo_obj = {}
    for modo in ("quantidades", "cardapio"):
        q = p.loc[modo].dropna()
        resumo_obj[modo] = {"pessoas": int(len(q)),
                            "intenso_mediano_2": float(q["intenso"][2].median()),
                            "intenso_mediano_3": float(q["intenso"][3].median()),
                            "hipervolume_mediano_2": float(q["hipervolume"][2].median()),
                            "hipervolume_mediano_3": float(q["hipervolume"][3].median()),
                            "pessoas_hv_2_maior": int((q["hipervolume"][2] > q["hipervolume"][3]).sum())}
    print(json.dumps(resumo_obj, indent=2, ensure_ascii=False))

    ab = par(delayed(ablacao)(s, series[s], modelo, n_obj["cardapio"]) for s in ids)
    q = pd.DataFrame(sum([a for a, _ in ab], []))
    c = pd.DataFrame(sum([b for _, b in ab], []))
    q.to_csv(RES / "fase3_mahalanobis_quantidades.csv", index=False, float_format="%.4f")
    c.to_csv(RES / "fase3_mahalanobis_cardapio.csv", index=False, float_format="%.4f")
    por_pessoa = c.drop_duplicates("subject")
    c["diferenca_reducao"] = c["reducao_sem"] - c["reducao_com"]
    resumo_ab = {
        "quantidades": {"pessoas": int(len(q)), "avaliacoes": int(q["avaliacoes"].sum()),
                        "avaliacoes_que_violam": int(q["violam_mahalanobis"].sum()),
                        "maior_distancia_sobre_limite": float(q["maior_distancia_sobre_limite"].max())},
        "cardapio": {
            "pessoas": int(len(por_pessoa)),
            "avaliacoes_nsga": int(por_pessoa["avaliacoes_com_restricao"].sum()),
            "avaliacoes_nsga_que_violam": int(por_pessoa["avaliacoes_que_violam"].sum()),
            "pessoas_com_alguma_violacao": int((por_pessoa["avaliacoes_que_violam"] > 0).sum()),
            "sorteios_que_cumprem_outras_restricoes": int(por_pessoa["sorteios_que_cumprem_outras"].sum()),
            "desses_barrados_por_mahalanobis": int(por_pessoa["sorteios_barrados_por_mahalanobis"].sum()),
            "frac_pop_final_sem_restricao_que_violaria_mediana":
                float(por_pessoa["frac_pop_final_sem_restricao_que_violaria"].median()),
            "planos_sem_restricao_que_violariam": int(c["plano_sem_violaria"].fillna(False).sum()),
            "planos_comparados": int(c["plano_sem_violaria"].notna().sum()),
            "diferenca_reducao_mediana_por_plano": c.groupby("plano")["diferenca_reducao"].median().round(3).to_dict(),
            "maior_diferenca_absoluta_de_reducao": float(c["diferenca_reducao"].abs().max()),
            "pessoas_com_diferenca_maior_que_0_5": int(c.loc[c["diferenca_reducao"].abs() > 0.5, "subject"].nunique()),
        }}
    saida = {"regra": (f"2 objetivos nos dois modos se a correlação mediana > {LIMIAR_CORRELACAO} em ambos; "
                       "se não, 2 objetivos assim mesmo (decisão da revisão: fronteira 2D mais clara)"),
             "correlacao": resumo_cor, "correlacao_acima_do_limiar": acima, "n_objetivos_por_modo": n_obj,
             "cardapio_tipico_versus_padrao": resumo_tipico, "verificacao_2x3_objetivos": resumo_obj,
             "mahalanobis": resumo_ab,
             "tempo_s": round(time.perf_counter() - t0, 1), "nucleos": os.cpu_count()}
    (RES / "fase3_ajustes_execucao.json").write_text(json.dumps(saida, indent=2, ensure_ascii=False))
    print(json.dumps(saida, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
