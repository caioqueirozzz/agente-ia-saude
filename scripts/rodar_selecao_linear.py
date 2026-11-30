"""AG de seleção de atributos para o modelo linear com sinais, com LOO aninhado.

REGRA FIXADA ANTES DE RODAR (30/11/2026):
  Se o MAE do LOO externo deste modelo (seleção por AG dentro de cada dobra) for MENOR que 10,05 mg/dL
  (o MAE do linear com sinais com todos os genes), ele substitui o linear com sinais no AG da Fase 3.
  Caso contrário, fica o linear com sinais com todos os genes.
  Esclarecimento, também escrito antes de rodar: o modelo que substituiria é o da seleção feita com
  os 39 casos. Se essa seleção final não tiver nenhum grupo de genes comportamentais, o modelo não
  serve para recomendar, e fica o linear com sinais mesmo que o MAE seja menor.

Cromossomo: 6 bits = carboidratos, proteínas, gorduras, fibras, Fitbit (D7–D9 de cada) e atributos
glicêmicos novos. Os 8 atributos históricos antigos ficam sempre ligados.
Mesma lógica da neuroevolução: população 10, até 8 gerações, 2 elites, torneio de 2, cruzamento
uniforme, bit-flip (taxa 1/6), cache por cromossomo, fitness = MAE 5-fold interno + 0,001 × parâmetros.

Uso: python scripts/rodar_selecao_linear.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

from cgm import ag  # noqa: E402
from cgm import config as C  # noqa: E402
from cgm.coorte import preparar_coorte  # noqa: E402
from cgm.modelos import ModeloLinearSinais, casos_completos, metricas, prever_tabela  # noqa: E402

RES, FIG = C.RAIZ / "resultados", C.RAIZ / "figuras"
LIMIAR_MAE = 10.05
GRUPOS = ["carboidratos_g", "proteinas_g", "gorduras_g", "fibras_g", "fitbit_kcal", "hist_glicemico"]
ROTULOS = ["Carboidratos", "Proteínas", "Gorduras", "Fibras", "Fitbit", "Histórico glicêmico novo"]
POPULACAO, GERACOES, ELITES, TORNEIO, K_INTERNO, LAMBDA = 10, 8, 2, 2, 5, 0.001
AZUL, LARANJA, CINZA, TEXTO = "#257de0", "#f47230", "#9c9c9c", "#191919"


def modelo_da_mascara(bits, n_bootstrap=0):
    bits = np.round(bits).astype(bool)
    medidas = [g for g, b in zip(GRUPOS[:5], bits[:5]) if b]
    genes = [i for i, g in enumerate(C.GENES) if any(g.endswith(m) for m in medidas)]
    hist = C.HISTORICO_BASICO + (C.HISTORICO_GLICEMICO if bits[5] else [])
    return ModeloLinearSinais(historico=hist, genes=genes, n_bootstrap=n_bootstrap)


def chave(bits):
    return tuple(np.round(bits).astype(int))


def fitness_interno(bits, tabela):
    erros = np.empty(len(tabela))
    for tr, va in KFold(K_INTERNO, shuffle=True, random_state=C.SEMENTE).split(tabela):
        m = modelo_da_mascara(bits).fit(tabela.iloc[tr])
        erros[va] = np.abs(prever_tabela(m, tabela.iloc[va]) - tabela[C.ALVO].iloc[va].to_numpy())
    m = modelo_da_mascara(bits)
    n_param = len(m.historico) + len(m.indices_genes) + 1
    return erros.mean() + LAMBDA * n_param, erros.mean()


def selecionar(tabela, semente=C.SEMENTE):
    rng = np.random.default_rng(semente)
    cache = {}

    def avaliar(pop):
        out = []
        for b in pop:
            if chave(b) not in cache:
                cache[chave(b)] = fitness_interno(b, tabela)
            out.append(cache[chave(b)][0])
        return np.array(out)

    def gerar(pop, custos, g, rng):
        n = len(pop) - ELITES
        pai = pop[ag.selecao_torneio(custos, n, TORNEIO, rng)]
        mae = pop[ag.selecao_torneio(custos, n, TORNEIO, rng)]
        return ag.mutacao_bitflip(ag.cruzamento_uniforme(pai, mae, rng), 1 / len(GRUPOS), rng)

    inicial = rng.integers(0, 2, size=(POPULACAO, len(GRUPOS))).astype(float)
    res = ag.evoluir(avaliar, inicial, gerar, GERACOES, ELITES, rng)
    return chave(res.melhor), cache, res.historico


def dobra(tabela, i):
    treino = tabela.drop(index=tabela.index[i])
    teste = tabela.iloc[[i]]
    melhor, cache, _ = selecionar(treino)
    m = modelo_da_mascara(np.array(melhor)).fit(treino)
    return {"subject": teste.index[0], "previsto": float(prever_tabela(m, teste)[0]),
            "fitness_interno": cache[melhor][0], "mae_interno": cache[melhor][1],
            "mascara": "".join(map(str, melhor)), "n_avaliadas": len(cache),
            **{f"usa_{g}": bool(b) for g, b in zip(GRUPOS, melhor)}}


def figura_otimismo():
    """Figura do slide de otimismo, lida de resultados/otimismo_selecao.csv."""
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": CINZA,
                         "font.size": 10, "axes.titlesize": 11})
    ot = pd.read_csv(RES / "otimismo_selecao.csv", index_col=0)
    ot.index = ["MLP evoluída\n(neuroevolução)", "Linear com\nseleção por AG"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    y = np.arange(len(ot))
    ax.barh(y + 0.19, ot["mae_interno_media"], height=0.36, color=CINZA, label="Por dentro (5-fold interno)")
    ax.barh(y - 0.19, ot["mae_externo"], height=0.36, color=AZUL, label="Por fora (dobra externa)")
    for yy, (a, b) in enumerate(zip(ot["mae_interno_media"], ot["mae_externo"])):
        ax.text(a + 0.15, yy + 0.19, f"{a:.2f}", va="center", color=TEXTO)
        ax.text(b + 0.15, yy - 0.19, f"{b:.2f}", va="center", color=TEXTO)
    ax.axvline(9.18, color=TEXTO, linestyle=":", linewidth=1)
    ax.text(9.18, -0.62, "persistência 9,18 ", color=TEXTO, ha="right", va="center", fontsize=9)
    ax.set_yticks(y, ot.index)
    ax.set(xlabel="MAE (mg/dL), média nas 39 dobras externas", xlim=(0, 15), ylim=(-0.8, len(ot) - 0.4))
    ax.set_title("Otimismo da seleção: a rede parecia boa por dentro e piorou por fora", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.savefig(FIG / "otimismo_selecao.png", dpi=150)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    tabela = casos_completos(preparar_coorte().tabela)
    dobras = pd.DataFrame(Parallel(n_jobs=-1)(delayed(dobra)(tabela, i) for i in range(len(tabela))))
    dobras = dobras.set_index("subject").loc[tabela.index]
    externo = metricas(tabela[C.ALVO], dobras["previsto"])
    tempo_aninhado = time.perf_counter() - t0
    dobras.to_csv(RES / "selecao_linear_dobras.csv", float_format="%.4f")

    melhor_final, cache_final, hist_final = selecionar(tabela)
    grupos_final = [g for g, b in zip(GRUPOS, melhor_final) if b]
    tem_genes = any(melhor_final[:5])
    substitui = externo["MAE"] < LIMIAR_MAE and tem_genes
    decisao = ("substitui o linear com sinais na Fase 3" if substitui else
               "não substitui: fica o linear com sinais com todos os genes")

    # Otimismo da seleção: MAE interno do escolhido × MAE medido na dobra externa
    neuro = pd.read_csv(RES / "neuroevolucao_dobras.csv", index_col=0).loc[tabela.index]
    obs = tabela[C.ALVO]
    otimismo = pd.DataFrame([
        {"modelo": "MLP evoluída (neuroevolução)",
         "mae_interno_media": neuro["mae_interno"].mean(), "mae_interno_mediana": neuro["mae_interno"].median(),
         "mae_externo": metricas(obs, neuro["prev_mlp_evoluida"])["MAE"]},
        {"modelo": "Linear com seleção por AG",
         "mae_interno_media": dobras["mae_interno"].mean(), "mae_interno_mediana": dobras["mae_interno"].median(),
         "mae_externo": externo["MAE"]},
    ]).set_index("modelo")
    otimismo["otimismo_media"] = otimismo["mae_externo"] - otimismo["mae_interno_media"]
    otimismo.to_csv(RES / "otimismo_selecao.csv", float_format="%.4f")

    # Tabela de modelos unificada
    modelos = pd.read_csv(RES / "neuroevolucao_modelos.csv", index_col=0)
    erro = (dobras["previsto"] - obs).abs()
    por_grupo = erro.groupby(tabela["grupo_hba1c"], observed=True).mean()
    modelos.loc["Linear com seleção por AG"] = pd.Series({
        **externo, **{f"MAE {g}": por_grupo.get(g) for g in C.GRUPOS}, "usa_genes": True,
        "fonte": "recalculado (scripts/rodar_selecao_linear.py)"})
    for nome, linha in otimismo.iterrows():
        alvo = "MLP evoluída" if nome.startswith("MLP") else nome
        modelos.loc[alvo, "mae_interno_selecao"] = linha["mae_interno_media"]
    modelos.to_csv(RES / "modelos_comparacao.csv", float_format="%.4f")

    figura_otimismo()

    freq = dobras[[f"usa_{g}" for g in GRUPOS]].mean().set_axis(ROTULOS)
    execucao = {
        "regra": f"substitui se MAE externo < {LIMIAR_MAE} e a seleção final tiver algum gene",
        "mae_externo": externo, "decisao": decisao, "substitui": bool(substitui),
        "selecao_final_39": grupos_final, "selecao_final_mae_interno": cache_final[melhor_final][1],
        "frequencia_grupos_nas_dobras": freq.round(3).to_dict(),
        "mascaras_mais_comuns": dobras["mascara"].value_counts().head(5).to_dict(),
        "tempo_loo_aninhado_s": round(tempo_aninhado, 1),
        "tempo_total_s": round(time.perf_counter() - t0, 1),
    }
    (RES / "selecao_linear_execucao.json").write_text(json.dumps(execucao, indent=2, ensure_ascii=False))
    print(json.dumps(execucao, indent=2, ensure_ascii=False))
    print(otimismo.round(2).to_string())
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--figuras"]:
        figura_otimismo()
        sys.exit(0)
    sys.exit(main())
