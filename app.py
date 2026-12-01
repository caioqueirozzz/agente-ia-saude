"""Demonstração: agente de planejamento para D7–D9 a partir de seis dias (D1–D6).

Rodar: streamlit run app.py
Precisa de models/modelo_producao.joblib (python -m cgm.treinar_producao) e, para o exemplo,
data/entradas/CGMacros-018_d1_d6.csv (python scripts/exportar_6_dias.py CGMacros-018).
"""
import json
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from cgm import config as C
from cgm import explicar as E
from cgm.atributos import totais_diarios
from cgm.dados import selecionar_entrada
from cgm.modelos import carregar_modelo
from cgm.recomendador import MENSAGEM_PISO, avaliar_cenarios, recomendar

EXEMPLO = "CGMacros-018"
RES, FIG = C.RAIZ / "resultados", C.RAIZ / "figuras"
AZUL, LARANJA, CINZA = "#257de0", "#f47230", "#9c9c9c"
CORES_PLANOS = {"Manter hábito": CINZA, "Conservador": "#7fb2ec", "Equilibrado": AZUL, "Intenso": LARANJA}
NOMES = {m: E.nome_medida(m) for m in C.MEDIDAS}

st.set_page_config(page_title="Agente de planejamento glicêmico", layout="wide")


# ------------------------------------------------------------------ carga (cache)

@st.cache_resource
def modelos():
    saida = {}
    for chave, arq in (("producao", "modelo_producao"), ("alternativo", "modelo_alternativo")):
        caminho = C.PASTA_MODELOS / f"{arq}.joblib"
        if caminho.is_file():
            meta = json.loads(caminho.with_suffix(".json").read_text())
            saida[chave] = (carregar_modelo(caminho), meta)
    return saida


@st.cache_data
def ler_csv(conteudo_ou_caminho):
    return pd.read_csv(conteudo_ou_caminho)


@st.cache_data
def ler_resultado(nome):
    caminho = RES / nome
    if caminho.suffix == ".json":
        return json.loads(caminho.read_text()) if caminho.is_file() else None
    return pd.read_csv(caminho) if caminho.is_file() else None


def pct(v, casas=0):
    return f"{100 * v:+.{casas}f}%"


def num(v, casas=1):
    return f"{v:.{casas}f}".replace(".", ",")


def milhar(n):
    return f"{int(n):,}".replace(",", ".")


# ------------------------------------------------------------------ barra lateral

disponiveis = modelos()
if "producao" not in disponiveis:
    st.error("Modelo de produção não encontrado. Rode `python -m cgm.treinar_producao` antes de abrir o app.")
    st.stop()

with st.sidebar:
    st.header("Entrada")
    fonte = st.radio("Dados de D1–D6", [f"Exemplo: {EXEMPLO}", "Enviar CSV"], key="fonte")
    arquivo = None
    if fonte == "Enviar CSV":
        arquivo = st.file_uploader("CSV no formato do CGMacros (minuto a minuto, 6 dias ou mais)", type="csv")
    st.header("Modelo")
    rotulos = {"producao": f"Produção: {disponiveis['producao'][1]['modelo']}"}
    if "alternativo" in disponiveis:
        rotulos["alternativo"] = f"Alternativo: {disponiveis['alternativo'][1]['modelo']}"
    escolha_modelo = st.radio("Modelo usado pelo NSGA-II", list(rotulos), format_func=rotulos.get, key="modelo")
    modelo, meta = disponiveis[escolha_modelo]
    mae = meta["loo_externo"]["MAE"]
    persist = disponiveis["producao"][1]["loo_persistencia"]["MAE"]
    st.caption(f"MAE no LOO externo: **{num(mae, 2)} mg/dL** (persistência: {num(persist, 2)}). "
               "Erro médio absoluto da glicose média de D9 em pessoas fora do treino.")
    if escolha_modelo == "alternativo":
        st.warning("O modelo alternativo erra mais que o de produção e que a persistência. "
                   "Ele está aqui para comparação.")
    st.divider()
    st.caption("Projeto acadêmico. As reduções são previsões de um modelo treinado com 39 pessoas, "
               "não efeito causal nem orientação médica.")

# Entrada
if fonte == "Enviar CSV":
    if arquivo is None:
        st.info("Envie um CSV na barra lateral ou use o exemplo.")
        st.stop()
    bruto = ler_csv(arquivo)
    nome_pessoa = arquivo.name
else:
    caminho = C.PASTA_ENTRADAS / f"{EXEMPLO}_d1_d6.csv"
    if not caminho.is_file():
        st.error(f"Exemplo não encontrado. Rode `python scripts/exportar_6_dias.py {EXEMPLO}`.")
        st.stop()
    bruto = ler_csv(str(caminho))
    nome_pessoa = EXEMPLO

serie, info = selecionar_entrada(bruto, nome_pessoa)

st.title("Agente de planejamento D7–D9")
st.caption(f"Pessoa: **{nome_pessoa}**" + (" — pessoa que o modelo nunca viu (fora do treino: não tem 9 dias "
                                           "completos seguidos)" if nome_pessoa == EXEMPLO else ""))

abas = st.tabs(["Paciente", "Preferências", "Evolução ao vivo", "Planos", "Por quê?", "Simulador \"e se…\"",
                "Bastidores"])

# ------------------------------------------------------------------ Paciente

with abas[0]:
    cob = info["cobertura"].copy()
    cob["cobertura_libre"] = (100 * cob["cobertura_libre"]).round(0).astype(int).astype(str) + "%"
    if serie is None:
        st.error(f"São necessários {C.DIAS_HISTORICO} dias completos e consecutivos (≥80% de Libre e ≥1 refeição). "
                 f"Recebidos {info['dias_completos']} completos de {info['datas_recebidas']} datas.")
        st.dataframe(cob, hide_index=True)
        st.stop()
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Glicose (Libre) em D1–D6")
        g = serie[["timestamp", "libre_gl", "dia_estudo"]].dropna(subset=["libre_gl"])
        g = g.iloc[::5]
        graf = alt.Chart(g).mark_line(color=AZUL, strokeWidth=1.2).encode(
            x=alt.X("timestamp:T", title=None), y=alt.Y("libre_gl:Q", title="mg/dL", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("timestamp:T", title="hora"), alt.Tooltip("libre_gl:Q", title="mg/dL")])
        st.altair_chart(graf.properties(height=260), use_container_width=True)
        st.caption("Só os seis dias de entrada. O app não desenha curva minuto a minuto do futuro: "
                   "o modelo prevê só a média de D9.")
    with c2:
        st.subheader("Cobertura por dia")
        st.dataframe(cob.rename(columns={"data": "data", "cobertura_libre": "Libre", "refeicoes": "refeições",
                                         "completo": "completo"}), hide_index=True)
    diario = totais_diarios(serie)
    tab = diario.pivot_table(index="dia_estudo", values=C.MEDIDAS).reindex(columns=C.MEDIDAS)
    tab.index = [f"D{d}" for d in tab.index]
    st.subheader("Totais diários registrados")
    st.dataframe(tab.rename(columns=C.ROTULOS).round(0), use_container_width=True)

# ------------------------------------------------------------------ Preferências

with abas[1]:
    st.subheader("Como o plano pode mudar")
    c1, c2 = st.columns(2)
    with c1:
        modo = st.radio("Modo", ["quantidades", "cardapio"], key="modo", format_func={
            "quantidades": "Quantidades: totais diários de cada medida",
            "cardapio": "Cardápio: repetir refeições que a pessoa já comeu em D1–D6"}.get)
        travar = st.multiselect("Não mexer em", C.MEDIDAS, format_func=NOMES.get, key="travar")
    with c2:
        mudanca = st.slider("Mudança máxima por medida e por dia (%)", 5, 30, 30, 5, key="mudanca") / 100
        energia = st.slider("Energia diária: variação máxima em relação ao padrão (%)", 5, 20, 10, 5,
                            key="energia") / 100
        liberar = False
        if modo == "cardapio":
            liberar = st.checkbox("Liberar limite por gene", key="liberar")
            if liberar:
                st.warning("Sem o limite por gene, o cardápio pode cortar uma medida em mais de 30%. "
                           "O modelo foi validado com mudanças nessa faixa; fora dela ele extrapola.")
    semente = st.number_input("Semente", 0, 10_000, C.SEMENTE, key="semente")
    preferencias = {"travar": travar, "mudanca_maxima": mudanca, "desvio_energia": energia,
                    "liberar_limite_gene": liberar}
    st.caption("Medidas com menos de 3 dias válidos em D1–D6 ficam fixas no padrão. "
               f"Planos com glicose de D9 prevista abaixo de {C.PISO_GLICOSE:.0f} mg/dL são excluídos.")

chave_entrada = (nome_pessoa, escolha_modelo, modo, tuple(travar), mudanca, energia, liberar, int(semente))

# ------------------------------------------------------------------ Evolução ao vivo

with abas[2]:
    st.subheader("NSGA-II rodando agora")
    objetivos = ("glicose média de D9 prevista e esforço (média das mudanças relativas)" if modo == "quantidades"
                 else "glicose média de D9 prevista e esforço (fração de refeições trocadas em relação ao "
                      "cardápio típico)")
    st.caption(f"População {C.POPULACAO_NSGA}, {C.GERACOES_NSGA} gerações. Objetivos: {objetivos}. "
               "Restrições: energia, limites por gene, plausibilidade" + (", repetição de refeição." if modo == "cardapio"
                                                                          else "."))
    otimizar = st.button("Otimizar", type="primary", key="otimizar")
    area_linha, area_nuvem, area_status = st.empty(), st.empty(), st.empty()
    if otimizar:
        linhas = []
        ultimo = [0.0]

        def ao_gerar(info_g, pop, F, viol, rank):
            linhas.append(info_g)
            agora = time.perf_counter()
            if info_g["geracao"] % 10 and agora - ultimo[0] < 0.25:
                return
            ultimo[0] = agora
            h = pd.DataFrame(linhas)
            d = h.melt("geracao", ["melhor_f1", "medio_f1"], "curva", "glicose").replace(
                {"melhor_f1": "melhor plano viável", "medio_f1": "média da população viável"})
            area_linha.altair_chart(alt.Chart(d).mark_line(strokeWidth=2).encode(
                x=alt.X("geracao:Q", title="Geração", scale=alt.Scale(domain=[0, C.GERACOES_NSGA])),
                y=alt.Y("glicose:Q", title="Glicose de D9 prevista (mg/dL)", scale=alt.Scale(zero=False)),
                color=alt.Color("curva:N", scale=alt.Scale(range=[AZUL, LARANJA]), title=None,
                                legend=alt.Legend(orient="top"))).properties(height=220),
                use_container_width=True)
            nuvem = pd.DataFrame({"esforco": 100 * F[:, 1], "glicose": F[:, 0],
                                  "situação": np.where(viol > 0, "inviável",
                                                       np.where(rank == 0, "frente atual", "dominado"))})
            area_nuvem.altair_chart(alt.Chart(nuvem).mark_circle(size=40, opacity=0.8).encode(
                x=alt.X("esforco:Q", title="Esforço (%)"),  # quantidades: mudanças; cardápio: vagas trocadas
                y=alt.Y("glicose:Q", title="Glicose de D9 prevista (mg/dL)", scale=alt.Scale(zero=False)),
                color=alt.Color("situação:N", scale=alt.Scale(domain=["frente atual", "dominado", "inviável"],
                                                              range=[AZUL, CINZA, LARANJA]),
                                legend=alt.Legend(orient="top", title=None))).properties(height=260),
                use_container_width=True)
            area_status.caption(f"Geração {info_g['geracao']} · {info_g['avaliacoes']} avaliações · "
                                f"{info_g['n_frente']} pontos na frente · {100 * info_g['taxa_viaveis']:.0f}% viáveis")

        t0 = time.perf_counter()
        rec = recomendar(bruto, modelo=modelo, preferencias=preferencias, modo=modo, semente=int(semente),
                         ao_gerar=ao_gerar)
        st.session_state["rec"], st.session_state["chave"] = rec, chave_entrada
        st.session_state["tempo"] = time.perf_counter() - t0
    rec = st.session_state.get("rec") if st.session_state.get("chave") == chave_entrada else None
    if rec is not None:
        txt = {"plano": "três planos prontos: veja a aba Planos.", "manter": MENSAGEM_PISO if rec.motivo == MENSAGEM_PISO
               else rec.motivo, "abstencao": f"abstenção: {rec.motivo}"}[rec.status]
        st.success(f"Concluído em {num(st.session_state['tempo'], 1)} s — {txt}")
    elif st.session_state.get("rec") is not None:
        st.info("As preferências mudaram desde a última otimização. Clique em Otimizar de novo.")

# ------------------------------------------------------------------ Planos

with abas[3]:
    if rec is None:
        st.info("Clique em **Otimizar** na aba Evolução ao vivo.")
    elif rec.status == "manter":
        st.info(rec.motivo[0].upper() + rec.motivo[1:] + ".")
        if rec.previsoes is not None:
            p = rec.previsoes.loc["Manter hábito"]
            st.metric("Glicose média de D9 prevista pelo modelo, mantendo o hábito",
                      f"{num(p.glicose_d9_prevista)} mg/dL")
            st.caption(f"Intervalo de previsão de 80%: {num(p.faixa_inf_80)} a {num(p.faixa_sup_80)} mg/dL.")
    elif rec.status == "abstencao":
        st.warning(f"Sem recomendação: {rec.motivo}")
    else:
        manter = rec.previsoes.loc["Manter hábito"]
        st.caption(f"Mantendo {'o hábito' if rec.modo == 'quantidades' else 'o cardápio típico'}, glicose média de D9 "
                   f"prevista pelo modelo: **{num(manter.glicose_d9_prevista)} "
                   f"mg/dL** (intervalo de previsão de 80%: {num(manter.faixa_inf_80)} a {num(manter.faixa_sup_80)}).")
        colunas = st.columns(3)
        for col, (nome, r) in zip(colunas, rec.reducoes.iterrows()):
            with col:
                st.markdown(f"#### {nome}")
                st.metric("Redução prevista pelo modelo", f"{num(r.reducao_prevista)} mg/dL")
                st.caption(f"Faixa de 80% da redução: {num(r.faixa_inf_80)} a {num(r.faixa_sup_80)} mg/dL · "
                           f"esforço {num(100 * r.esforco, 0)}%")
                plano = rec.planos[nome]
                with np.errstate(divide="ignore", invalid="ignore"):
                    rel = plano / rec.referencia.to_numpy() - 1
                mudancas = [f"{NOMES[m]} em {d}: {plano.loc[d, m]:.0f} ({pct(rel.loc[d, m])})"
                            for m in C.MEDIDAS for d in plano.index
                            if np.isfinite(rel.loc[d, m]) and abs(rel.loc[d, m]) >= E.MUDANCA_MINIMA]
                st.markdown("\n".join(f"- {t}" for t in mudancas) if mudancas else "- Nenhuma mudança de 5% ou mais.")
                if nome in rec.cardapios:
                    st.markdown("**Cardápio**")
                    for linha in rec.cardapios[nome]["texto"]:
                        st.markdown(f"- {linha}")
        dif = rec.diferenca_tipico.get("energia") if rec.diferenca_tipico else None
        if dif is not None and abs(dif) > C.DESVIO_ENERGIA:
            st.warning(f"Seu cardápio típico difere {pct(dif)} do seu dia médio em energia. As reduções são "
                       "medidas a partir do cardápio típico.")
        if rec.diferenca_tipico.get("refeicoes_extras"):
            st.info("O cardápio típico não inclui as refeições extras que você costuma fazer.")
        ref_nome = "padrão D1–D6" if rec.modo == "quantidades" else "cardápio típico"
        st.caption(f"Mudanças em relação ao {ref_nome}; variações menores que 5% ficam só na tabela abaixo.")
        if rec.cardapio_tipico:
            with st.expander("Cardápio típico (o \"manter\" deste modo: a combinação de refeições suas que mais "
                             "se aproxima do seu dia médio)"):
                for linha in rec.cardapio_tipico:
                    st.markdown(f"- {linha}")
        with st.expander("Totais diários de cada plano (g; Fitbit em kcal)"):
            padrao = rec.padrao["padrao_d1_d6"]
            tabela = pd.DataFrame({"Padrão D1–D6": padrao.to_numpy()}, index=[NOMES[m] for m in C.MEDIDAS])
            if rec.modo == "cardapio":
                tabela["Cardápio típico (por dia)"] = rec.referencia.iloc[0].to_numpy()
            for nome, plano in rec.planos.items():
                for d in plano.index:
                    tabela[f"{nome} {d}"] = plano.loc[d].to_numpy()
            st.dataframe(tabela.round(0), use_container_width=True)
        st.subheader("Frente de Pareto")
        fr = rec.fronteira.copy()
        fr["esforco_pct"] = 100 * fr["esforco"]
        pontos = alt.Chart(fr).mark_circle(size=45, color=AZUL, opacity=0.6).encode(
            x=alt.X("esforco_pct:Q", title=("Esforço: média das mudanças relativas (%)" if rec.modo == "quantidades"
                                            else "Esforço: vagas trocadas em relação ao cardápio típico (%)")),
            y=alt.Y("reducao_prevista:Q", title="Redução prevista pelo modelo (mg/dL)"),
            tooltip=[alt.Tooltip("reducao_prevista:Q", format=".1f", title="redução (mg/dL)"),
                     alt.Tooltip("esforco_pct:Q", format=".1f", title="esforço (%)")])
        planos_df = pd.DataFrame({"plano": ["Manter hábito"] + list(rec.reducoes.index),
                                  "esforco_pct": [0.0] + list(100 * rec.reducoes["esforco"]),
                                  "reducao_prevista": [0.0] + list(rec.reducoes["reducao_prevista"])})
        destaque = alt.Chart(planos_df).mark_point(size=160, filled=True, stroke="white", strokeWidth=1.5).encode(
            x="esforco_pct:Q", y="reducao_prevista:Q",
            color=alt.Color("plano:N", scale=alt.Scale(domain=list(CORES_PLANOS), range=list(CORES_PLANOS.values())),
                            legend=alt.Legend(orient="right", title=None)),
            tooltip=["plano:N"])
        rotulos = destaque.mark_text(align="left", dx=9, dy=-9, color="#333").encode(text="plano:N")
        st.altair_chart((pontos + destaque + rotulos).properties(height=320), use_container_width=True)
        st.caption(f"{rec.parada['n_frente']} pontos viáveis na frente, {rec.parada['avaliacoes']} avaliações. "
                   f"{C.NOME_FAIXA_REDUCAO[0].upper() + C.NOME_FAIXA_REDUCAO[1:]}: as previsões de manter e do "
                   f"plano vêm do mesmo membro do bootstrap. {C.AVISO_FAIXA_REDUCAO}")
        if rec.avisos:
            with st.expander("Avisos"):
                for a in rec.avisos:
                    st.markdown(f"- {a}")

# ------------------------------------------------------------------ Por quê?

with abas[4]:
    if rec is None or rec.status != "plano":
        st.info("Disponível depois de uma otimização com planos.")
    else:
        nome = st.radio("Plano", list(rec.planos), index=1, horizontal=True, key="plano_porque")
        c1, c2 = st.columns(2)
        for col, chave, titulo in ((c1, "medida", "Contribuição por medida"), (c2, "dia", "Contribuição por dia")):
            s = rec.shapley[nome][chave]
            d = pd.DataFrame({"grupo": [NOMES.get(k, k) for k in s.index], "mg/dL": s.to_numpy()})
            with col:
                st.markdown(f"**{titulo}**")
                st.altair_chart(alt.Chart(d).mark_bar(cornerRadiusEnd=3, height=18).encode(
                    x=alt.X("mg/dL:Q", title="mg/dL na glicose de D9 prevista (negativo = reduz)"),
                    y=alt.Y("grupo:N", sort=None, title=None),
                    color=alt.condition("datum['mg/dL'] < 0", alt.value(AZUL), alt.value(LARANJA)),
                    tooltip=["grupo", alt.Tooltip("mg/dL:Q", format=".2f")]).properties(height=40 * len(d) + 20),
                    use_container_width=True)
        st.markdown("**Explicação**")
        for f in rec.explicacoes[nome]:
            st.markdown(f"- {f}")
        st.markdown("**Restrições ativas**")
        r = rec.restricoes[nome]
        if len(r):
            st.dataframe(r[["texto"]].rename(columns={"texto": "restrição"}), hide_index=True,
                         use_container_width=True)
        else:
            st.caption("Nenhuma restrição está no limite: o plano parou porque o esforço extra não compensava.")
        st.caption("Contribuições por Shapley exato entre grupos (32 combinações por medida, 8 por dia). "
                   "A soma das contribuições é a diferença na glicose de D9 prevista: plano − manter. "
                   "A redução exibida usa o sinal oposto: manter − plano. "
                   "No modelo linear, mudar uma medida por vez dá a mesma contribuição; "
                   "no ensemble de MLPs, o Shapley reparte a interação entre medidas.")

# ------------------------------------------------------------------ Simulador

with abas[5]:
    ctx = rec.contexto if rec is not None else None
    if ctx is None:
        st.info("Disponível depois de uma otimização.")
    else:
        opcoes = ["Manter hábito"] + list(rec.desvios)
        base_sim = st.radio("Começar de", opcoes, horizontal=True, key="sim_base")
        x0 = ctx.x_manter if base_sim == "Manter hábito" else rec.desvios[base_sim]
        efeito = np.abs(ctx.modelo.efeito_genes(ctx.h, x0[None])).reshape(len(C.FUTURO), len(C.MEDIDAS))
        x = np.zeros((len(C.FUTURO), len(C.MEDIDAS)))
        colunas = st.columns(len(C.FUTURO))
        for d, (col, dia) in enumerate(zip(colunas, C.FUTURO)):
            with col:
                st.markdown(f"**D{dia}**")
                for j, m in enumerate(C.MEDIDAS):
                    if not ctx.confiavel[m]:
                        st.caption(f"{NOMES[m]}: fixa (poucos dias válidos)")
                        continue
                    sem_efeito = efeito[d, j] < C.EFEITO_NULO
                    x[d, j] = st.slider(f"{NOMES[m]} (%)" + (" — sem efeito no modelo" if sem_efeito else ""),
                                        -50, 50, int(round(100 * x0.reshape(3, 5)[d, j])), 1,
                                        key=f"sim_{base_sim}_{d}_{j}") / 100
        xv = x.reshape(-1)
        prev, red = avaliar_cenarios(ctx, {"Seu cenário": xv})
        p, r = prev.loc["Seu cenário"], red.loc["Seu cenário"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Glicose média de D9 prevista", f"{num(p.glicose_d9_prevista)} mg/dL",
                  f"{num(-r.reducao_prevista)} mg/dL vs. manter", delta_color="inverse")
        c1.caption(f"Intervalo de previsão de 80%: {num(p.faixa_inf_80)} a {num(p.faixa_sup_80)} mg/dL")
        c2.metric("Redução prevista pelo modelo", f"{num(r.reducao_prevista)} mg/dL")
        c2.caption(f"Faixa de 80% da redução (incerteza do ajuste, bootstrap pareado): "
                   f"{num(r.faixa_inf_80)} a {num(r.faixa_sup_80)}. {C.AVISO_FAIXA_REDUCAO}")
        pesos = C.PESOS_ENERGIA * np.nan_to_num(ctx.padrao.to_numpy(dtype=float))
        energia_dia = x @ pesos / pesos.sum()
        c3.metric("Esforço", f"{num(100 * np.abs(xv).mean(), 1)}%")
        c3.caption("Energia: " + ", ".join(f"D{d} {pct(e)}" for d, e in zip(C.FUTURO, energia_dia)))
        alertas = []
        if np.abs(x).max() > C.DESVIO_MAXIMO + 1e-9:
            alertas.append(f"Há mudanças além de ±{100 * C.DESVIO_MAXIMO:.0f}%: o modelo está extrapolando.")
        if np.abs(energia_dia).max() > C.DESVIO_ENERGIA + 1e-9:
            alertas.append(f"A energia de algum dia sai de ±{100 * C.DESVIO_ENERGIA:.0f}% do padrão.")
        if ctx.plaus is not None:
            dist = ctx.plaus.distancia(xv[None])[0]
            if (dist > ctx.limite_plaus).any():
                alertas.append("Combinação de mudanças pouco plausível (Mahalanobis acima do limite) em "
                               + ", ".join(f"D{d}" for d, v in zip(C.FUTURO, dist) if v > ctx.limite_plaus) + ".")
        if ctx.glicose_manter - r.reducao_prevista < C.PISO_GLICOSE:
            alertas.append(f"Previsão abaixo do piso de {C.PISO_GLICOSE:.0f} mg/dL: esse cenário não seria recomendado.")
        for a in alertas:
            st.warning(a)
        if not alertas:
            st.caption("Cenário dentro dos limites usados pelo otimizador.")
        st.caption("Os controles são mudanças em relação ao padrão D1–D6 (também no modo cardápio) e andam "
                   "de 1 em 1 ponto percentual; por isso o número pode diferir um pouco "
                   "do plano de partida.")
        s = E.shapley_grupos(ctx.modelo, ctx.h, xv, E.grupos_por_medida())
        st.caption("Contribuição por medida (mg/dL): " + ", ".join(f"{NOMES[m]} {v:+.1f}" for m, v in s.items()))

# ------------------------------------------------------------------ Bastidores

with abas[6]:
    st.subheader("Modelos (LOO externo, 39 pessoas)")
    comp = ler_resultado("modelos_comparacao.csv")
    if comp is not None:
        mostra = comp[["modelo", "MAE", "RMSE", "usa_genes", "mae_interno_selecao", "fonte"]].copy()
        mostra = mostra.rename(columns={"usa_genes": "usa genes D7–D9",
                                        "mae_interno_selecao": "MAE interno da seleção"})
        mostra["MAE interno da seleção"] = mostra["MAE interno da seleção"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
        st.dataframe(mostra.round(2), hide_index=True, use_container_width=True)
        st.caption("A persistência (D9 = média de D1–D6) é o melhor preditor. O modelo de produção é o melhor "
                   "entre os que usam comportamento de D7–D9, o que o AG precisa para recomendar.")
    c1, c2 = st.columns(2)
    for col, arq, leg in ((c1, "otimismo_selecao.png", "Otimismo da seleção: erro interno × externo"),
                          (c2, "neuro_modelos_mae.png", "MAE por modelo")):
        if (FIG / arq).is_file():
            col.image(str(FIG / arq), caption=leg)
    st.subheader("Otimizador")
    resumo = ler_resultado("rigor_sementes_resumo.csv")
    if resumo is not None:
        tab = pd.DataFrame({"modelo": resumo["modelo"], "método": resumo["metodo"],
                            "% do ótimo": resumo["pct_mediano (mediana entre pessoas)"].round(1),
                            "desvio-padrão entre sementes (mg/dL)": resumo["dp (mediana entre pessoas)"].round(3),
                            "avaliações": resumo["avaliacoes (mediana entre pessoas)"].round(0),
                            "AG vence (% das execuções)": resumo["AG_vence_em_%_das_execucoes"].map(
                                lambda v: "" if pd.isna(v) else f"{v:.0f}")})
        st.dataframe(tab, hide_index=True, use_container_width=True)
        st.caption("% do ótimo = (custo de manter − custo do método) / (custo de manter − custo do linprog), "
                   "com custo = glicose prevista + 10 × esforço: a fração da melhora possível que o método alcança. "
                   "20 sementes × 44 pessoas, mesmo número de avaliações para AG e busca aleatória.")
    ajustes = ler_resultado("fase3_ajustes_execucao.json")
    if ajustes is not None:
        cq, cc = ajustes["correlacao"]["quantidades"], ajustes["correlacao"]["cardapio"]
        mq, mc = ajustes["mahalanobis"]["quantidades"], ajustes["mahalanobis"]["cardapio"]
        st.markdown(
            f"- **2 objetivos nos dois modos:** incerteza e esforço têm correlação mediana de {num(cq['mediana'], 2)} "
            f"nos pontos da frente no modo quantidades e de {num(cc['mediana'], 2)} no cardápio. A incerteza saiu dos "
            "objetivos para a fronteira ficar em 2D e continua em cada plano como faixa de 80% da redução.\n"
            f"- **Mahalanobis, quantidades:** {mq['avaliacoes_que_violam']} de {milhar(mq['avaliacoes'])} avaliações violaram "
            "a restrição: os limites de ±30% seguram antes.\n"
            f"- **Mahalanobis, cardápio:** {milhar(mc['avaliacoes_nsga_que_violam'])} de {milhar(mc['avaliacoes_nsga'])} avaliações "
            f"barradas durante a busca; {mc['planos_sem_restricao_que_violariam']} de {mc['planos_comparados']} planos "
            "finais violariam a restrição se ela fosse retirada.")
    c1, c2 = st.columns(2)
    for col, arq, leg in ((c1, "ag_convergencia_diversidade.png", "Convergência e diversidade (AG de objetivo único)"),
                          (c2, "ag_varredura_heatmap.png", "Varredura de hiperparâmetros (orçamento fixo)")):
        if (FIG / arq).is_file():
            col.image(str(FIG / arq), caption=leg)
    if rec is not None and rec.historico is not None:
        st.subheader("Esta execução")
        st.caption(f"{rec.parada.get('geracoes', 0)} gerações, {rec.parada.get('avaliacoes', 0)} avaliações, "
                   f"{num(st.session_state.get('tempo', 0), 2)} s. Modelo: {meta['modelo']}.")
        st.dataframe(rec.historico.round(3), hide_index=True, use_container_width=True, height=220)
