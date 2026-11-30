"""Fase 2: neuroevolução com LOO aninhado, comparação de modelos, ablação e figuras.

Roda uma vez e salva tudo em resultados/neuroevolucao_*.csv|json e figuras/neuro_*.png.
O notebook só lê esses arquivos (RECALCULAR=False).

Uso: python scripts/rodar_neuroevolucao.py            (recalcula tudo, ~3–4 min em 16 núcleos)
     python scripts/rodar_neuroevolucao.py --figuras  (só refaz as figuras a partir dos CSVs)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import LeaveOneOut  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from cgm import config as C  # noqa: E402
from cgm import neuro  # noqa: E402
from cgm.coorte import preparar_coorte  # noqa: E402
from cgm.modelos import (ModeloLinearSinais, avaliar_loo, casos_completos,  # noqa: E402
                         desvios_observados, metricas, salvar_modelo)

RES = C.RAIZ / "resultados"
FIG = C.RAIZ / "figuras"
AZUL, LARANJA, CINZA, TEXTO = "#257de0", "#f47230", "#9c9c9c", "#191919"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": CINZA,
                     "axes.labelcolor": TEXTO, "xtick.color": TEXTO, "ytick.color": TEXTO,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 11})


def loo_simples(tabela, montar_x, fabrica):
    """LOO de um modelo sklearn sobre o delta; devolve previsões de D9 em mg/dL."""
    x, y = montar_x(tabela), (tabela[C.ALVO] - tabela[C.BASE]).to_numpy()
    prev = np.empty(len(y))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for tr, te in LeaveOneOut().split(x):
            prev[te] = fabrica().fit(x[tr], y[tr]).predict(x[te])
    return tabela[C.BASE].to_numpy() + prev


def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


def mlp_fixa():
    """Configuração fixa equivalente à MLP antiga (8 ReLU, L2), mas em sklearn/lbfgs."""
    return neuro.criar_mlp(neuro.Arquitetura(("hist_basico",), 8, 1, np.log10(0.03), "relu"), C.SEMENTE)


def x_hist(t):
    return t[C.HISTORICO_BASICO].to_numpy(dtype=float)


def x_hist_genes_brutos(t):
    return np.column_stack([x_hist(t), t[C.GENES].to_numpy(dtype=float)])


def x_hist_desvios(indices):
    return lambda t: np.column_stack([x_hist(t), desvios_observados(t)[:, indices]])


def tabela_metricas(tabela, previsoes, fontes):
    linhas = []
    for nome, prev in previsoes.items():
        m = metricas(tabela[C.ALVO], prev)
        erro = np.abs(np.asarray(prev) - tabela[C.ALVO].to_numpy())
        por_grupo = pd.Series(erro, index=tabela.index).groupby(tabela["grupo_hba1c"], observed=True).mean()
        linhas.append({"modelo": nome, **m, **{f"MAE {g}": por_grupo.get(g, np.nan) for g in C.GRUPOS},
                       "usa_genes": nome not in {"Persistência", "Ridge: histórico"},
                       "fonte": fontes.get(nome, "recalculado neste script")})
    return pd.DataFrame(linhas).set_index("modelo")


def figuras():
    """Gera as figuras só a partir dos arquivos salvos em resultados/."""
    FIG.mkdir(exist_ok=True)
    h = pd.read_csv(RES / "neuroevolucao_historico.csv")
    dobras = pd.read_csv(RES / "neuroevolucao_dobras.csv")
    modelos = pd.read_csv(RES / "neuroevolucao_modelos.csv", index_col=0)
    n_dobras = len(dobras)

    # 1. Fitness por geração (mediana entre dobras e faixa interquartil)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for col, cor, rot in (("melhor", AZUL, "Melhor indivíduo"), ("medio", LARANJA, "Média da população")):
        q = h.groupby("geracao")[col].quantile([0.25, 0.5, 0.75]).unstack()
        ax.plot(q.index, q[0.5], color=cor, linewidth=2, marker="o", markersize=4)
        ax.fill_between(q.index, q[0.25], q[0.75], color=cor, alpha=0.15, linewidth=0)
        ax.annotate(rot, (q.index[-1], q[0.5].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXTO)
    ax.set_xticks(range(int(h["geracao"].max()) + 1))
    ax.set(xlabel="Geração", ylabel="Fitness (mg/dL)\nMAE interno + penalidade",
           title=f"Neuroevolução: fitness por geração (mediana e P25–P75 em {n_dobras} dobras)")
    ax.set_xlim(-0.2, h["geracao"].max() + 2.6)
    fig.savefig(FIG / "neuro_fitness_geracoes.png", dpi=150)
    plt.close(fig)

    # 2. Frequência dos grupos escolhidos
    grupos = dobras["grupos"].str.split("+")
    freq = pd.Series({neuro.ROTULOS_GRUPOS[g]: grupos.map(lambda l, g=g: g in l).mean() for g in neuro.GRUPOS})
    freq["Carboidratos D7–D9 (sempre)"] = 1.0
    freq = freq.sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    ax.barh(freq.index, 100 * freq, color=[CINZA if "sempre" in i else AZUL for i in freq.index], height=0.6)
    for y, v in enumerate(freq):
        ax.text(100 * v + 1, y, f"{100 * v:.0f}%", va="center", color=TEXTO)
    ax.set(xlabel="Dobras externas em que o grupo foi escolhido (%)", xlim=(0, 110),
           title=f"Atributos escolhidos pela neuroevolução ({n_dobras} dobras)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "neuro_grupos_escolhidos.png", dpi=150)
    plt.close(fig)

    # 3. Arquiteturas escolhidas
    fig, eixos = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    n = dobras["neuronios"].value_counts().reindex(range(2, 17), fill_value=0)
    eixos[0].bar(n.index, n.values, color=AZUL, width=0.7)
    eixos[0].set(xlabel="Neurônios por camada", ylabel="Dobras", title="Largura")
    tipo = (dobras["camadas"].astype(str) + " × " + dobras["ativacao"]).value_counts().sort_index()
    eixos[1].bar(tipo.index, tipo.values, color=AZUL, width=0.6)
    eixos[1].set(xlabel="Camadas ocultas × ativação", title="Profundidade e ativação")
    eixos[2].hist(dobras["log_alpha"], bins=np.arange(-4, 1.01, 0.5), color=AZUL, rwidth=0.85)
    eixos[2].set(xlabel="log10(alpha)", title="Regularização L2")
    fig.suptitle(f"Arquiteturas escolhidas nas {n_dobras} dobras externas")
    fig.savefig(FIG / "neuro_arquiteturas.png", dpi=150)
    plt.close(fig)

    # 4. MAE dos modelos
    m = modelos.loc[modelos["fonte"].eq("recalculado neste script"), "MAE"].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    ax.barh(m.index, m.values, color=[CINZA if i == "Persistência" else AZUL for i in m.index], height=0.6)
    for y, v in enumerate(m):
        ax.text(v + 0.15, y, f"{v:.2f}", va="center", color=TEXTO)
    ax.axvline(m["Persistência"], color=CINZA, linestyle="--", linewidth=1)
    ax.set(xlabel=f"MAE na média Libre de D9 (mg/dL), LOO em {int(modelos['n'].iloc[0])} pessoas",
           xlim=(0, m.max() * 1.15), title="Erro de previsão por modelo (menor é melhor)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "neuro_modelos_mae.png", dpi=150)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    RES.mkdir(exist_ok=True)
    coorte = preparar_coorte()
    tabela = casos_completos(coorte.tabela)
    print(f"{len(tabela)} casos completos; {os.cpu_count()} núcleos.")

    # --- LOO aninhado: neuroevolução dentro de cada dobra externa
    t1 = time.perf_counter()
    dobras = Parallel(n_jobs=-1)(delayed(neuro.dobra_aninhada)(tabela, i) for i in range(len(tabela)))
    tempo_aninhado = time.perf_counter() - t1
    print(f"LOO aninhado: {tempo_aninhado:.0f} s")
    historicos = [d["historico"].assign(subject=d["subject"]) for d in dobras]
    dobras_df = pd.DataFrame([{k: v for k, v in d.items() if k != "historico"} for d in dobras])
    dobras_df = dobras_df.set_index("subject").loc[tabela.index]

    # --- Referências (mesmos 39, LOO)
    previsoes = {
        "Persistência": tabela[C.BASE].to_numpy(),
        "Ridge: histórico": loo_simples(tabela, x_hist, ridge),
        "Ridge: histórico + 15 genes": loo_simples(tabela, x_hist_genes_brutos, ridge),
        "Linear com sinais": avaliar_loo(lambda: ModeloLinearSinais(n_bootstrap=0), tabela).to_numpy(),
        "MLP fixa (8 ReLU, sklearn)": loo_simples(tabela, x_hist_desvios(list(range(15))), mlp_fixa),
        "MLP evoluída": dobras_df["prev_mlp_evoluida"].to_numpy(),
        f"Ensemble de {neuro.N_ENSEMBLE} MLPs evoluídas": dobras_df["prev_ensemble"].to_numpy(),
    }
    modelos = tabela_metricas(tabela, previsoes, {})
    keras = {"MAE": 15.21, "RMSE": 20.19, "n": 39, "usa_genes": True,
             "fonte": "notebook antigo (Keras), não reexecutado"}
    modelos.loc["MLP fixa Keras (notebook antigo)"] = pd.Series(keras)
    modelos.to_csv(RES / "neuroevolucao_modelos.csv", float_format="%.4f")
    print(modelos[["MAE", "RMSE", "erro_mediano", "vies"]].round(2).to_string())

    # --- Ablação: por que os genes pioram?
    d9 = [i for i, g in enumerate(C.GENES) if g.startswith("d9_")]
    carbs = [i for i, g in enumerate(C.GENES) if g.endswith("carboidratos_g")]
    fitbit = [i for i, g in enumerate(C.GENES) if g.endswith("fitbit_kcal")]
    conjuntos = {"Histórico": [], "Histórico + carboidratos D7–D9": carbs,
                 "Histórico + Fitbit D7–D9": fitbit, "Histórico + 5 genes de D9": d9,
                 "Histórico + 15 genes": list(range(15))}
    abl = []
    for nome, idx in conjuntos.items():
        for modelo, fab in (("Ridge", ridge), ("MLP fixa", mlp_fixa)):
            prev = loo_simples(tabela, x_hist_desvios(idx), fab)
            abl.append({"atributos": nome, "modelo": modelo, "n_genes": len(idx),
                        **metricas(tabela[C.ALVO], prev)})
    ablacao = pd.DataFrame(abl)
    ablacao.to_csv(RES / "neuroevolucao_ablacao.csv", index=False, float_format="%.4f")
    print(ablacao.pivot(index="atributos", columns="modelo", values="MAE").round(2).to_string())

    # --- Correlação entre dias e com o alvo
    delta = tabela[C.ALVO] - tabela[C.BASE]
    corr = []
    for m in C.MEDIDAS:
        v = tabela[[f"d{d}_{m}" for d in C.FUTURO]]
        c = v.corr()
        dv = pd.DataFrame(desvios_observados(tabela), columns=C.GENES, index=tabela.index)
        corr.append({"medida": m, "r_D7_D8": c.iloc[0, 1], "r_D8_D9": c.iloc[1, 2], "r_D7_D9": c.iloc[0, 2],
                     **{f"r_desvio_D{d}_com_delta": dv[f"d{d}_{m}"].corr(delta) for d in C.FUTURO}})
    correlacoes = pd.DataFrame(corr)
    correlacoes.to_csv(RES / "neuroevolucao_correlacoes.csv", index=False, float_format="%.4f")
    print(correlacoes.round(2).to_string(index=False))

    # --- Dobras e histórico
    dobras_df["arquitetura_txt"] = dobras_df["arquitetura"].map(lambda a: a.descricao())
    dobras_df["grupos"] = dobras_df["arquitetura"].map(lambda a: "+".join(a.grupos) or "(só carboidratos)")
    for campo in ("neuronios", "camadas", "log_alpha", "ativacao"):
        dobras_df[campo] = dobras_df["arquitetura"].map(lambda a, c=campo: getattr(a, c))
    dobras_df["n_parametros"] = dobras_df["arquitetura"].map(lambda a: a.n_parametros())
    dobras_df.drop(columns="arquitetura").to_csv(RES / "neuroevolucao_dobras.csv", float_format="%.4f")
    pd.concat(historicos).to_csv(RES / "neuroevolucao_historico.csv", index=False, float_format="%.4f")
    figuras()

    # --- Neuroevolução final com os 39 (para produção) — separada da avaliação
    t2 = time.perf_counter()
    melhor, hist_prod, cache = neuro.neuroevoluir(tabela, C.SEMENTE)
    ens = neuro.EnsembleMLP(melhor).fit(tabela)
    salvar_modelo(ens, C.PASTA_MODELOS / "ensemble_mlp.joblib",
                  {"arquitetura": melhor.descricao(), "grupos": melhor.grupos})
    tempo_prod = time.perf_counter() - t2

    tempo_total = time.perf_counter() - t0
    execucao = {
        "tempo_total_s": round(tempo_total, 1), "tempo_loo_aninhado_s": round(tempo_aninhado, 1),
        "tempo_neuroevolucao_producao_s": round(tempo_prod, 1), "nucleos": os.cpu_count(),
        "n_casos": len(tabela), "semente": C.SEMENTE,
        "orcamento": {"populacao": neuro.POPULACAO, "geracoes": neuro.GERACOES, "elites": neuro.ELITES,
                      "torneio": neuro.TORNEIO, "k_interno": neuro.K_INTERNO, "max_iter": neuro.MAX_ITER,
                      "lambda_parametros": neuro.LAMBDA_PARAMETROS, "n_ensemble": neuro.N_ENSEMBLE},
        "arquiteturas_avaliadas_por_dobra_mediana": float(dobras_df["n_avaliadas"].median()),
        "producao": {"grupos": list(melhor.grupos), "neuronios": melhor.neuronios,
                     "camadas": melhor.camadas, "log_alpha": melhor.log_alpha, "ativacao": melhor.ativacao,
                     "descricao": melhor.descricao(), "fitness": cache[melhor.chave]["fitness"],
                     "mae_interno": cache[melhor.chave]["mae_interno"]},
        "versoes": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                    "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
                    "joblib": joblib.__version__},
    }
    (RES / "neuroevolucao_execucao.json").write_text(json.dumps(execucao, indent=2, ensure_ascii=False))
    print(f"Produção: {melhor.grupos} {melhor.descricao()}")
    print(f"Tempo total: {tempo_total:.0f} s")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--figuras"]:
        figuras()
        sys.exit(0)
    sys.exit(main())
