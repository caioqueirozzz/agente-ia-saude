"""Fase 3C: rigor do AG de recomendação.

1. 20 sementes por participante: AG × busca aleatória com o MESMO número de avaliações
   (objetivo único: glicose prevista + 10 × esforço), nos 44 participantes elegíveis à inferência.
2. Gap até o ótimo exato (scipy.optimize.linprog) no caso linear, com o modelo linear antigo (15 genes)
   e com o modelo de produção (só carboidratos).
3. Diversidade genética por geração junto com a curva de fitness.
4. Varredura de hiperparâmetros (população × taxa de mutação × torneio) com orçamento igual.
5. Sensibilidade à mudança máxima (10%, 20%, 30%) com o NSGA-II.
6. Estratégias simples: manter, cortar 10% dos carboidratos, busca aleatória, AG.
7. Cruzamento por blocos diários × aritmético (NSGA-II, quantidades) e 1 ponto × 2 pontos × por dia
   (cardápio), medidos por hipervolume 2D (glicose prevista × esforço).

Os 39 casos completos (o treino) estão dentro do ajuste do modelo de produção: aqui medimos a qualidade da
OTIMIZAÇÃO sobre um modelo fixo, não a qualidade da previsão.

Uso: python scripts/rodar_rigor_ag.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.optimize import linprog  # noqa: E402

from cgm import ag, nsga2  # noqa: E402
from cgm import explicar as E  # noqa: E402
from cgm import config as C  # noqa: E402
from cgm.cardapio import montar_cardapio, mudanca_relativa  # noqa: E402
from cgm.coorte import preparar_coorte, serie_d1_d6  # noqa: E402
from cgm.modelos import ModeloLinearSinais, anexar_contexto_treino, carregar_modelo, casos_completos  # noqa: E402
from cgm.recomendador import (Recomendacao, avaliador_cardapio, contexto_cardapio, nsga_cardapio, nsga_quantidades, otimizar_quantidades,  # noqa: E402
                              preparar_contexto, recomendar)

RES, FIG = C.RAIZ / "resultados", C.RAIZ / "figuras"
N_SEMENTES = 20
SEMENTES_CRUZAMENTO = 10
EXEMPLO = "CGMacros-018"
ORCAMENTO_VARREDURA = 2000
VARREDURA = {"populacao": [16, 32, 64], "taxa_mutacao": [0.05, 0.2, 0.5], "torneio": [2, 3, 5]}
N_PESSOAS_VARREDURA, N_SEMENTES_VARREDURA = 10, 5
AZUL, LARANJA, CINZA, TEXTO = "#257de0", "#f47230", "#9c9c9c", "#191919"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": CINZA,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 11})


# ------------------------------------------------------------------ utilidades

def custo_escalar(ctx):
    def avaliar(pop):
        delta, _ = ctx.modelo.prever_delta(ctx.h, pop)
        return ctx.base + delta + C.PENALIDADE_DESVIO * np.abs(pop).mean(axis=1)
    return avaliar


def otimo_lp(ctx):
    """Mínimo exato de glicose prevista + 10 × média |x| sob limites e energia (problema linear)."""
    d = ctx.dominio
    n = len(C.GENES)
    c = ctx.modelo.efeito_genes()
    obj = np.r_[c, np.full(n, C.PENALIDADE_DESVIO / n)]
    I = np.eye(n)
    A = [np.hstack([I, -I]), np.hstack([-I, -I])]
    b = [np.zeros(n), np.zeros(n)]
    for dia in range(len(C.FUTURO)):
        linha = np.zeros(2 * n)
        linha[dia * 5:(dia + 1) * 5] = d["pesos"]
        A += [linha[None], -linha[None]]
        b += [[d["e_hi"]], [-d["e_lo"]]]
    res = linprog(obj, A_ub=np.vstack(A), b_ub=np.concatenate(b),
                  bounds=[(lo, hi) for lo, hi in zip(d["lo"], d["hi"])] + [(0, None)] * n, method="highs")
    assert res.status == 0, res.message
    x = res.x[:n]
    return float(custo_escalar(ctx)(x[None])[0]), x


def sorteador(d):
    reparo = (d["lo"], d["hi"], d["pesos"], d["e_lo"], d["e_hi"])
    return lambda k, rng: ag.reparar(rng.uniform(d["lo"], d["hi"], size=(k, len(d["lo"]))), *reparo)


def pct_otimo(manter, custo, lp):
    """% do ótimo = 100 × (custo_manter − custo_AG) / (custo_manter − custo_LP): a fração da melhora possível
    no custo escalar (glicose prevista + 10 × esforço) que o método alcança."""
    return 100.0 if manter - lp < 1e-9 else 100 * (manter - custo) / (manter - lp)


# ------------------------------------------------------------------ por participante

def sementes_e_lp(subject, serie, modelos):
    linhas, gaps = [], []
    for nome_modelo, modelo in modelos.items():
        prep = preparar_contexto(serie, modelo=modelo)
        if isinstance(prep, Recomendacao):
            continue
        ctx = prep[0]
        avaliar = custo_escalar(ctx)
        manter = float(avaliar(np.zeros((1, 15)))[0])
        lp, _ = otimo_lp(ctx)
        sortear = sorteador(ctx.dominio)
        for s in range(N_SEMENTES):
            t0 = time.perf_counter()
            res = otimizar_quantidades(avaliar, ctx.dominio, semente=s)
            t_ag = time.perf_counter() - t0
            t0 = time.perf_counter()
            rng = np.random.default_rng(10_000 + s)
            ale = ag.busca_aleatoria(avaliar, sortear(C.POPULACAO, rng), sortear, res.avaliacoes,
                                     C.POPULACAO - C.ELITES, rng)
            t_ale = time.perf_counter() - t0
            for metodo, r, t in (("AG", res, t_ag), ("Busca aleatória", ale, t_ale)):
                linhas.append({"subject": subject, "modelo": nome_modelo, "metodo": metodo, "semente": s,
                               "custo": r.melhor_custo, "custo_manter": manter, "custo_lp": lp,
                               "pct_do_otimo": pct_otimo(manter, r.melhor_custo, lp),
                               "avaliacoes": r.avaliacoes, "geracoes": r.geracoes, "tempo_s": t,
                               "plausivel": bool(ctx.plaus.violacao(r.melhor[None], ctx.limite_plaus)[0] <= 0)})
    return linhas


def varredura(subject, serie, modelo):
    prep = preparar_contexto(serie, modelo=modelo)
    if isinstance(prep, Recomendacao):
        return []
    ctx = prep[0]
    avaliar = custo_escalar(ctx)
    manter, (lp, _) = float(avaliar(np.zeros((1, 15)))[0]), otimo_lp(ctx)
    linhas = []
    for pop in VARREDURA["populacao"]:
        geracoes = (ORCAMENTO_VARREDURA - pop) // (pop - C.ELITES)
        for taxa in VARREDURA["taxa_mutacao"]:
            for torneio in VARREDURA["torneio"]:
                for s in range(N_SEMENTES_VARREDURA):
                    r = otimizar_quantidades(avaliar, ctx.dominio, semente=s, geracoes=geracoes, populacao=pop,
                                             paciencia=None, taxa_mutacao=taxa, torneio=torneio)
                    linhas.append({"subject": subject, "populacao": pop, "taxa_mutacao": taxa, "torneio": torneio,
                                   "semente": s, "avaliacoes": r.avaliacoes,
                                   "pct_do_otimo": pct_otimo(manter, r.melhor_custo, lp)})
    return linhas


def hv_frente(F, viol, ref):
    ok = viol <= 0
    return nsga2.hipervolume_2d(F[ok][:, :2], ref) if ok.any() else 0.0


def cruzamentos(subject, serie, modelo):
    linhas = []
    prep = preparar_contexto(serie, modelo=modelo)
    if isinstance(prep, Recomendacao):
        return linhas
    ctx, serie6, _ = prep
    ref = np.array([ctx.glicose_manter + 1.0, 0.35])
    for s in range(SEMENTES_CRUZAMENTO):
        for cz in ("aritmetico", "blocos"):
            res, _ = nsga_quantidades(ctx, s, C.POPULACAO_NSGA, C.GERACOES_NSGA, cruzamento=cz)
            linhas.append({"subject": subject, "modo": "quantidades", "cruzamento": cz, "semente": s,
                           "hipervolume": hv_frente(res.F, res.violacao, ref), "tem_viavel": bool((res.violacao <= 0).any())})
    card = montar_cardapio(serie6, ctx.padrao, ctx.confiavel)
    if card is None:
        return linhas
    ctx = contexto_cardapio(ctx, card)
    ref = np.array([ctx.glicose_manter + 1.0, 1.05])      # esforço do cardápio vai até ~1 (todas as vagas)
    for s in range(SEMENTES_CRUZAMENTO):
        for cz in ("um_ponto", "dois_pontos", "dia"):
            res, _ = nsga_cardapio(ctx, card, {}, s, C.POPULACAO_NSGA, C.GERACOES_NSGA, cruzamento=cz)
            linhas.append({"subject": subject, "modo": "cardapio", "cruzamento": cz, "semente": s,
                           "hipervolume": hv_frente(res.F, res.violacao, ref),
                           "tem_viavel": bool((res.violacao <= 0).any()),
                           "frac_viaveis_final": float((res.violacao <= 0).mean())})
        # busca aleatória no cardápio com o mesmo orçamento
        rng = np.random.default_rng(50_000 + s)
        pop = card.sortear(C.POPULACAO_NSGA * (C.GERACOES_NSGA + 1), rng)
        avaliar = _avaliador_cardapio(ctx, card)
        F, viol = avaliar(pop)
        linhas.append({"subject": subject, "modo": "cardapio", "cruzamento": "busca aleatória", "semente": s,
                       "hipervolume": hv_frente(F, viol, ref), "tem_viavel": bool((viol <= 0).any()),
                       "frac_viaveis_final": float((viol <= 0).mean())})
    return linhas


def _avaliador_cardapio(ctx, card):
    """Mesma avaliação do nsga_cardapio (preferências padrão), para a busca aleatória."""
    return avaliador_cardapio(ctx, card, {})


def sensibilidade_e_estrategias(subject, serie, modelo):
    linhas, estrategias = [], []
    for lim in (0.10, 0.20, 0.30):
        rec = recomendar(serie, modelo=modelo, preferencias={"mudanca_maxima": lim})
        if rec.reducoes is None:
            continue
        for plano, r in rec.reducoes.iterrows():
            linhas.append({"subject": subject, "mudanca_maxima": lim, "plano": plano,
                           "reducao": r.reducao_prevista, "esforco": r.esforco, "incerteza": r.incerteza})
    prep = preparar_contexto(serie, modelo=modelo)
    if isinstance(prep, Recomendacao):
        return linhas, estrategias
    ctx = prep[0]
    avaliar = custo_escalar(ctx)
    d = ctx.dominio
    corte = np.zeros(15)
    corte[0::5] = -0.10
    dentro = bool(ag.dentro_do_dominio(corte[None], d["lo"], d["hi"], d["pesos"], d["e_lo"], d["e_hi"])[0])
    res = otimizar_quantidades(avaliar, d, semente=0)
    rng = np.random.default_rng(10_000)
    sortear = sorteador(d)
    ale = ag.busca_aleatoria(avaliar, sortear(C.POPULACAO, rng), sortear, res.avaliacoes, C.POPULACAO - C.ELITES, rng)
    for nome, x, ok in (("Manter o padrão", np.zeros(15), True), ("Cortar 10% dos carboidratos", corte, dentro),
                        ("Busca aleatória", ale.melhor, True), ("AG (objetivo único)", res.melhor, True)):
        _, _, glic = ctx.avaliar(x[None])
        estrategias.append({"subject": subject, "estrategia": nome, "reducao": ctx.glicose_manter - glic[0],
                            "esforco": float(np.abs(x).mean()), "custo": float(avaliar(x[None])[0]),
                            "dentro_do_dominio": ok,
                            "plausivel": bool(ctx.plaus.violacao(x[None], ctx.limite_plaus)[0] <= 0)})
    return linhas, estrategias


def exemplo_cardapio(serie, modelo):
    """Exemplo legível do 018, com o limite de ±30% por gene (padrão) e, para comparar, sem ele."""
    rec = recomendar(serie, modelo=modelo, modo="cardapio")
    livre = recomendar(serie, modelo=modelo, modo="cardapio", preferencias={"liberar_limite_gene": True})
    quant = recomendar(serie, modelo=modelo, modo="quantidades")
    g_padrao = quant.previsoes.loc["Manter hábito", "glicose_d9_prevista"]
    g_tipico = rec.previsoes.loc["Manter hábito", "glicose_d9_prevista"]
    ref = rec.referencia.iloc[0]
    padrao = rec.padrao["padrao_d1_d6"]
    texto = [f"# Exemplo de cardápio — {EXEMPLO} (modo cardápio, semente {C.SEMENTE})", "",
             "Pessoa que o modelo nunca viu (só tem 8 dias completos seguidos; o treino exige 9).", "",
             f"Faixa de 80% da redução = incerteza do ajuste do modelo (bootstrap pareado). {C.AVISO_FAIXA_REDUCAO}", "",
             "## Cardápio típico (o \"manter\" do modo cardápio)", "",
             f"Combinação de uma refeição registrada por vaga cujos totais ficam mais perto do dia médio de D1–D6 "
             f"(busca exaustiva em {rec.diferenca_tipico['combinacoes']} combinações).", ""]
    texto += [f"- {linha}" for linha in rec.cardapio_tipico]
    texto += ["", E.virgula(
        f"Um dia do cardápio típico tem {ref['carboidratos_g']:.0f} g de carboidrato, contra {padrao['carboidratos_g']:.0f} g "
        f"no dia médio de D1–D6. A glicose de D9 prevista mantendo o cardápio típico é {g_tipico:.1f} mg/dL, "
        f"contra {g_padrao:.1f} mg/dL mantendo o dia médio (modo quantidades)."), "",
        f"Restrições, todas em relação ao cardápio típico: energia a ±{100 * C.DESVIO_ENERGIA:.0f}% por dia, "
        f"±{100 * C.DESVIO_MAXIMO:.0f}% por medida e por dia, e cada refeição trocada aparece no máximo 2 vezes. "
        "Esforço = fração de vagas trocadas + 0,5 × média das mudanças nos totais (desempate).", ""]
    for nome, r in rec.reducoes.iterrows():
        texto += [E.virgula(f"## {nome}: redução prevista pelo modelo {r.reducao_prevista:.1f} mg/dL "
                            f"(faixa de 80% da redução: {r.faixa_inf_80:.1f} a {r.faixa_sup_80:.1f}), "
                            f"esforço {100 * r.esforco:.0f}%"), ""]
        texto += [f"- {linha}" for linha in rec.cardapios[nome]["texto"]] + ["", "Por quê:", ""]
        texto += [f"- {f}" for f in rec.explicacoes[nome]] + [""]
    x = mudanca_relativa(livre.desvios["Intenso"], livre.contexto.x_manter).reshape(len(C.FUTURO), len(C.MEDIDAS))
    r = livre.reducoes.loc["Intenso"]
    texto += ["## Comparação: limite por gene liberado", "",
              E.virgula(f"Sem o limite de ±{100 * C.DESVIO_MAXIMO:.0f}%, o Intenso prevê {r.reducao_prevista:.1f} mg/dL "
              f"(faixa de 80% da redução: {r.faixa_inf_80:.1f} a {r.faixa_sup_80:.1f}) e chega a "
              f"{100 * x[:, 0].min():+.0f}% de carboidratos num dia em relação ao cardápio típico. "
              "Fora de ±30% o modelo extrapola."), ""]
    (RES / "exemplo_cardapio.md").write_text("\n".join(texto))


def resumir_sementes(sem):
    """Mediana entre pessoas das estatísticas por pessoa (20 sementes). % do ótimo: ver pct_otimo."""
    por_pessoa = sem.groupby(["modelo", "metodo", "subject"]).agg(
        melhor=("custo", "min"), mediana=("custo", "median"), dp=("custo", "std"),
        pct_mediano=("pct_do_otimo", "median"), pct_min=("pct_do_otimo", "min"),
        tempo=("tempo_s", "mean"), plausivel=("plausivel", "mean"), avaliacoes=("avaliacoes", "mean"),
        geracoes=("geracoes", "median"))
    resumo = por_pessoa.groupby(["modelo", "metodo"]).median().rename(columns=lambda c: c + " (mediana entre pessoas)")
    resumo["pessoas"] = por_pessoa.groupby(["modelo", "metodo"]).size()
    custos = sem.pivot_table(index=["modelo", "subject", "semente"], columns="metodo", values="custo")
    vence = (custos["AG"] < custos["Busca aleatória"] - 1e-9).groupby("modelo").mean().mul(100)
    resumo["AG_vence_em_%_das_execucoes"] = np.nan
    for modelo, v in vence.items():
        resumo.loc[(modelo, "AG"), "AG_vence_em_%_das_execucoes"] = v
    resumo.to_csv(RES / "rigor_sementes_resumo.csv", float_format="%.4f")
    return resumo


# ------------------------------------------------------------------ figuras

def figuras(serie_exemplo, modelo):
    FIG.mkdir(exist_ok=True)
    # Fronteira de Pareto do exemplo (quantidades e cardápio)
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", sharey=True)
    for ax, modo, titulo in zip(eixos, ("quantidades", "cardapio"), ("Modo quantidades", "Modo cardápio")):
        rec = recomendar(serie_exemplo, modelo=modelo, modo=modo)
        fr = rec.fronteira
        ax.scatter(100 * fr["esforco"], fr["reducao_prevista"], s=22, color=AZUL, alpha=0.75,
                   edgecolor="white", linewidth=0.6, label="Frente de Pareto (NSGA-II)")
        ax.scatter([0], [0], s=60, color=CINZA, marker="s", label="Manter o hábito")
        for nome, r in rec.reducoes.iterrows():
            ax.scatter(100 * r.esforco, r.reducao_prevista, s=80, color=LARANJA, edgecolor="white",
                       linewidth=1.5, zorder=3)
            ax.annotate(nome, (100 * r.esforco, r.reducao_prevista), xytext=(6, -12), textcoords="offset points",
                        color=TEXTO)
        ax.set(xlabel=("Esforço: média das mudanças relativas (%)" if modo == "quantidades" else
                       "Esforço: vagas trocadas em relação ao cardápio típico (%)"), title=titulo)
    eixos[0].set_ylabel("Redução prevista pelo modelo\nna média de D9 (mg/dL)")
    eixos[0].legend(loc="lower right", frameon=False)
    fig.suptitle(f"{EXEMPLO}: compromisso entre redução prevista e esforço")
    fig.savefig(FIG / "ag_pareto_exemplo.png", dpi=150)
    plt.close(fig)

    # Convergência e diversidade (AG de objetivo único, semente 0)
    prep = preparar_contexto(serie_exemplo, modelo=modelo)
    ctx = prep[0]
    res = otimizar_quantidades(custo_escalar(ctx), ctx.dominio, semente=0)
    h = res.historico
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5.2), layout="constrained", sharex=True)
    a1.plot(h["geracao"], h["melhor"], color=AZUL, linewidth=2, label="Melhor")
    a1.plot(h["geracao"], h["medio"], color=LARANJA, linewidth=2, label="Média da população")
    a1.set(ylabel="Custo (mg/dL)\nglicose + 10 × esforço",
           title=f"{EXEMPLO}: convergência do AG ({res.geracoes} gerações, parada por estagnação)")
    a1.legend(frameon=False)
    a2.plot(h["geracao"], h["diversidade"], color=AZUL, linewidth=2)
    a2.set(xlabel="Geração", ylabel="Diversidade\n(distância média)", title="Diversidade genética")
    fig.savefig(FIG / "ag_convergencia_diversidade.png", dpi=150)
    plt.close(fig)


def figura_varredura():
    v = pd.read_csv(RES / "rigor_varredura.csv")
    media = v.groupby(["torneio", "populacao", "taxa_mutacao"])["pct_do_otimo"].mean()
    fig, eixos = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    vmin, vmax = media.min(), media.max()
    for ax, t in zip(eixos, VARREDURA["torneio"]):
        m = media.loc[t].unstack()
        im = ax.imshow(m.to_numpy(), cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                val = m.iloc[i, j]
                ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                        color="white" if val > (vmin + vmax) / 2 else TEXTO)
        ax.set_xticks(range(m.shape[1]), [f"{x:g}" for x in m.columns])
        ax.set_yticks(range(m.shape[0]), m.index)
        ax.set(xlabel="Taxa de mutação", title=f"Torneio de {t}")
        ax.grid(False)
    eixos[0].set_ylabel("População")
    fig.colorbar(im, ax=eixos, shrink=0.85, label="% do ótimo (linprog)")
    fig.suptitle(f"Varredura com orçamento fixo de {ORCAMENTO_VARREDURA} avaliações "
                 f"({N_PESSOAS_VARREDURA} pessoas × {N_SEMENTES_VARREDURA} sementes, modelo linear de 15 genes)")
    fig.savefig(FIG / "ag_varredura_heatmap.png", dpi=150)
    plt.close(fig)


def figura_sensibilidade():
    s = pd.read_csv(RES / "rigor_sensibilidade.csv")
    med = s.groupby(["mudanca_maxima", "plano"])[["reducao", "esforco"]].median()
    limites = sorted(s["mudanca_maxima"].unique())
    planos = [("Conservador", CINZA), ("Equilibrado", AZUL), ("Intenso", LARANJA)]
    fig, eixos = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    x = np.arange(len(limites))
    for k, (plano, cor) in enumerate(planos):
        for ax, col, fator in ((eixos[0], "reducao", 1), (eixos[1], "esforco", 100)):
            v = [fator * med.loc[(l, plano), col] for l in limites]
            ax.bar(x + (k - 1) * 0.26, v, width=0.24, color=cor, label=plano)
            for xi, vi in zip(x + (k - 1) * 0.26, v):
                ax.text(xi, vi, f"{vi:.1f}", ha="center", va="bottom", fontsize=8, color=TEXTO)
    for ax, rot in ((eixos[0], "Redução prevista mediana (mg/dL)"), (eixos[1], "Esforço mediano (%)")):
        ax.set_xticks(x, [f"±{100 * l:.0f}%" for l in limites])
        ax.set(xlabel="Mudança máxima permitida por gene", ylabel=rot)
        ax.grid(axis="x", visible=False)
    eixos[0].legend(frameon=False, loc="upper left")
    fig.suptitle(f"Sensibilidade aos limites ({s['subject'].nunique()} pessoas com previsão acima do piso de "
                 f"{C.PISO_GLICOSE:.0f} mg/dL)")
    fig.savefig(FIG / "ag_sensibilidade_limites.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main

def main():
    t0 = time.perf_counter()
    coorte = preparar_coorte()
    prod = carregar_modelo()
    tabela = casos_completos(coorte.tabela)
    antigo = anexar_contexto_treino(ModeloLinearSinais().fit(tabela), tabela)
    antigo.nome = "Linear com sinais, 15 genes (antigo)"
    modelos = {"Linear 15 genes (antigo)": antigo, "Produção (só carboidratos)": prod}
    ids = coorte.janelas.loc[coorte.janelas.elegivel_inferencia, "subject"].tolist()
    series = {s: serie_d1_d6(coorte, s) for s in ids}
    par = Parallel(n_jobs=-1)
    tempos = {}

    t = time.perf_counter()
    linhas = sum(par(delayed(sementes_e_lp)(s, series[s], modelos) for s in ids), [])
    tempos["sementes_e_lp_s"] = time.perf_counter() - t
    sem = pd.DataFrame(linhas)
    sem.to_csv(RES / "rigor_sementes.csv", index=False, float_format="%.5f")
    resumo = resumir_sementes(sem)
    print(resumo.round(3).T.to_string())

    t = time.perf_counter()
    alvo_varredura = [s for s in ids if s in tabela.index][:N_PESSOAS_VARREDURA]
    v = pd.DataFrame(sum(par(delayed(varredura)(s, series[s], antigo) for s in alvo_varredura), []))
    v.to_csv(RES / "rigor_varredura.csv", index=False, float_format="%.4f")
    tempos["varredura_s"] = time.perf_counter() - t
    tab_v = v.groupby(["populacao", "taxa_mutacao", "torneio"])["pct_do_otimo"].agg(["mean", "min"]).round(2)
    print(tab_v.sort_values("mean").tail(5).to_string())

    t = time.perf_counter()
    se = par(delayed(sensibilidade_e_estrategias)(s, series[s], prod) for s in ids)
    pd.DataFrame(sum([a for a, _ in se], [])).to_csv(RES / "rigor_sensibilidade.csv", index=False, float_format="%.4f")
    est = pd.DataFrame(sum([b for _, b in se], []))
    est.to_csv(RES / "rigor_estrategias.csv", index=False, float_format="%.4f")
    tempos["sensibilidade_estrategias_s"] = time.perf_counter() - t
    print(est.groupby("estrategia")[["reducao", "esforco", "custo"]].median().round(3).to_string())

    t = time.perf_counter()
    cz = pd.DataFrame(sum(par(delayed(cruzamentos)(s, series[s], prod) for s in ids), []))
    cz.to_csv(RES / "rigor_cruzamento.csv", index=False, float_format="%.5f")
    tempos["cruzamentos_s"] = time.perf_counter() - t
    print(cz.groupby(["modo", "cruzamento"])[["hipervolume", "tem_viavel"]].median().round(4).to_string())

    exemplo_cardapio(series[EXEMPLO], prod)

    figuras(series[EXEMPLO], prod)
    figura_varredura()
    figura_sensibilidade()
    tempos = {k: round(v, 1) for k, v in tempos.items()}
    tempos["total_s"] = round(time.perf_counter() - t0, 1)
    (RES / "rigor_execucao.json").write_text(json.dumps({
        "tempos": tempos, "nucleos": os.cpu_count(), "n_participantes": len(ids), "n_sementes": N_SEMENTES,
        "orcamento_varredura": ORCAMENTO_VARREDURA, "exemplo": EXEMPLO,
        "definicao_pct_do_otimo": "100 × (custo_manter − custo_método) / (custo_manter − custo_linprog), "
                                  "custo = glicose prevista + 10 × esforço",
        "ag_padrao": {"populacao": C.POPULACAO, "taxa_mutacao": C.TAXA_MUTACAO, "torneio": C.TORNEIO},
        "nsga_objetivos": C.N_OBJETIVOS_NSGA}, indent=2, ensure_ascii=False))
    print(json.dumps(tempos, indent=2))
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--resumos"]:          # refaz resumo, exemplo e figuras a partir dos CSVs salvos
        coorte = preparar_coorte()
        resumir_sementes(pd.read_csv(RES / "rigor_sementes.csv"))
        exemplo_cardapio(serie_d1_d6(coorte, EXEMPLO), carregar_modelo())
        figuras(serie_d1_d6(coorte, EXEMPLO), carregar_modelo())
        figura_varredura()
        figura_sensibilidade()
        sys.exit(0)
    if sys.argv[1:] == ["--figuras"]:
        coorte = preparar_coorte()
        figuras(serie_d1_d6(coorte, EXEMPLO), carregar_modelo())
        figura_varredura()
        figura_sensibilidade()
        sys.exit(0)
    sys.exit(main())
