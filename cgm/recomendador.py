"""Recomendador: recebe D1–D6 de uma pessoa, roda o AG na hora e devolve planos para D7–D9.

Nada aqui lê D7–D9 ou o D9 observado: a entrada é recortada para seis dias antes de qualquer cálculo.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import ag
from . import config as C
from .atributos import atributos_historicos, padrao_pessoal, totais_diarios
from .dados import selecionar_entrada
from .modelos import carregar_modelo, faixa_incerteza

N_DIAS, N_MED = len(C.FUTURO), len(C.MEDIDAS)


@dataclass
class Recomendacao:
    status: str                       # "plano", "manter" ou "abstencao"
    motivo: str = ""
    padrao: pd.DataFrame | None = None
    planos: dict = field(default_factory=dict)          # nome → DataFrame D7–D9 × medidas
    previsoes: pd.DataFrame | None = None               # cenário → glicose prevista e faixa
    explicacao: list = field(default_factory=list)
    avisos: list = field(default_factory=list)
    atributos: pd.Series | None = None
    cobertura: pd.DataFrame | None = None
    historico_ag: pd.DataFrame | None = None

    @property
    def abstencao(self):
        return self.status == "abstencao"

    def resumo(self):
        linhas = [f"Status: {self.status}" + (f" — {self.motivo}" if self.motivo else "")]
        if self.padrao is not None:
            linhas += ["", "Padrão habitual (média D1–D6):", self.padrao.round(1).to_string()]
        for nome, plano in self.planos.items():
            linhas += ["", f"Plano {nome}:", plano.round(1).to_string()]
        if self.previsoes is not None:
            linhas += ["", "Glicose média de D9 prevista pelo modelo (mg/dL):",
                       self.previsoes.round(1).to_string()]
        if self.explicacao:
            linhas += [""] + self.explicacao
        if self.avisos:
            linhas += ["", "Avisos:"] + [f"- {a}" for a in self.avisos]
        return "\n".join(linhas)


def _abster(motivo, **kw):
    return Recomendacao(status="abstencao", motivo=motivo, **kw)


def montar_dominio(padrao, confiavel, limites_treino, preferencias):
    """Limites por medida em desvio relativo ao padrão. Devolve dict ou None se não houver domínio viável.

    Gene livre: [max(P5/padrão − 1, −m), min(P95/padrão − 1, +m)], com m = mudança máxima.
    Gene travado (preferência) ou pouco confiável: fixo em 0 (= padrão).
    Energia de cada dia (4·carb + 4·prot + 9·gord) fica em ±desvio_energia do padrão.
    """
    travar = set(preferencias.get("travar", []))
    mudanca = preferencias.get("mudanca_maxima", C.DESVIO_MAXIMO)
    mudanca = {m: mudanca.get(m, C.DESVIO_MAXIMO) if isinstance(mudanca, dict) else mudanca
               for m in C.MEDIDAS}
    desvio_energia = preferencias.get("desvio_energia", C.DESVIO_ENERGIA)

    p = padrao.to_numpy(dtype=float)
    livre = confiavel.to_numpy() & ~np.isin(C.MEDIDAS, list(travar))
    p05, p95 = limites_treino
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = np.where(livre, np.maximum(p05 / p - 1, [-mudanca[m] for m in C.MEDIDAS]), 0.0)
        hi = np.where(livre, np.minimum(p95 / p - 1, [mudanca[m] for m in C.MEDIDAS]), 0.0)
    pesos = C.PESOS_ENERGIA * np.nan_to_num(p)
    e_max = desvio_energia * pesos.sum()
    viavel = (lo <= hi).all() and lo @ pesos <= e_max and hi @ pesos >= -e_max
    if not viavel:
        sem_faixa = [C.ROTULOS[m] for m, a, b in zip(C.MEDIDAS, lo, hi) if a > b]
        return None, sem_faixa
    return {"lo": np.tile(lo, N_DIAS), "hi": np.tile(hi, N_DIAS), "pesos": pesos,
            "e_lo": -e_max, "e_hi": e_max, "livre": livre}, []


def otimizar_quantidades(avaliar, dominio, semente, geracoes=C.GERACOES, populacao=C.POPULACAO,
                         ao_gerar=None):
    """AG de objetivo único (custo = glicose prevista + penalidade de esforço)."""
    lo, hi = dominio["lo"], dominio["hi"]
    reparo = (lo, hi, dominio["pesos"], dominio["e_lo"], dominio["e_hi"])
    rng = np.random.default_rng(semente)
    escala = C.ESCALA_MUTACAO * (hi - lo)

    def gerar(pop, custos, geracao, rng):
        n = len(pop) - C.ELITES
        pai = pop[ag.selecao_torneio(custos, n, C.TORNEIO, rng)]
        mae = pop[ag.selecao_torneio(custos, n, C.TORNEIO, rng)]
        filhos = ag.cruzamento_aritmetico(pai, mae, rng)
        filhos = ag.mutacao_gaussiana(filhos, C.TAXA_MUTACAO, escala, rng)
        return ag.reparar(filhos, *reparo)

    inicial = ag.reparar(rng.uniform(lo, hi, size=(populacao, len(lo))), *reparo)
    return ag.evoluir(avaliar, inicial, gerar, geracoes, C.ELITES, rng, ao_gerar=ao_gerar)


def _tabela_plano(padrao, x):
    abs_ = padrao.to_numpy(dtype=float) * (1 + x.reshape(N_DIAS, N_MED))
    return pd.DataFrame(abs_, index=[f"D{d}" for d in C.FUTURO], columns=C.MEDIDAS)


def _explicar(padrao, x, contribuicoes, livre, travar, reducao):
    """Frases curtas, por regra. Fase 1: contribuição um-de-cada-vez por medida."""
    frases = [f"Redução prevista pelo modelo na média de D9: {reducao:.1f} mg/dL em relação a manter o hábito."]
    if contribuicoes:
        medida, valor = min(contribuicoes.items(), key=lambda kv: kv[1])
        if valor < -0.05:
            frases.append(f"A maior parte vem de mudar {C.ROTULOS[medida].split(' (')[0].lower()} "
                          f"({valor:+.1f} mg/dL, mudando só essa medida).")
    mud = x.reshape(N_DIAS, N_MED)
    for j, m in enumerate(C.MEDIDAS):
        if m in travar:
            frases.append(f"{C.ROTULOS[m].split(' (')[0]} ficou travada por sua preferência.")
        elif not livre[j]:
            frases.append(f"{C.ROTULOS[m].split(' (')[0]} ficou no padrão: poucos dias válidos em D1–D6.")
        elif np.abs(mud[:, j]).max() >= 0.01:
            dias = ", ".join(f"D{d} {100 * v:+.0f}%" for d, v in zip(C.FUTURO, mud[:, j]))
            frases.append(f"{C.ROTULOS[m].split(' (')[0]}: {dias}.")
    return frases


def recomendar(serie_6_dias: pd.DataFrame, bio: dict | None = None, preferencias: dict | None = None,
               modelo=None, semente: int = C.SEMENTE, geracoes: int = C.GERACOES,
               ao_gerar=None) -> Recomendacao:
    preferencias = preferencias or {}
    avisos = []
    if modelo is None:
        modelo = carregar_modelo()

    serie, info = selecionar_entrada(serie_6_dias)
    if serie is None:
        return _abster(f"são necessários {C.DIAS_HISTORICO} dias completos e consecutivos "
                       f"(≥{C.COBERTURA_MINIMA:.0%} de Libre e ≥1 refeição); "
                       f"recebidos {info['dias_completos']} completos de {info['datas_recebidas']} datas.",
                       cobertura=info["cobertura"])
    if info["datas_recebidas"] > C.DIAS_HISTORICO:
        avisos.append(f"Recebidas {info['datas_recebidas']} datas; usados os 6 dias completos mais recentes.")

    diario = totais_diarios(serie)
    att = atributos_historicos(serie, diario).iloc[0]
    padrao, dias, confiavel = (t.iloc[0] for t in padrao_pessoal(diario))
    tab_padrao = pd.DataFrame({"padrao_d1_d6": padrao, "dias_validos": dias, "confiavel": confiavel})
    for m in C.MEDIDAS:
        if not confiavel[m]:
            avisos.append(f"{C.ROTULOS[m]}: {int(dias[m])} dia(s) válido(s) em D1–D6; fica fixo no padrão.")
    h = att.reindex(modelo.historico).to_numpy(dtype=float)
    for nome in np.array(modelo.historico)[np.isnan(h)]:
        avisos.append(f"Atributo {nome} ausente; usada a mediana do treino.")
    if bio:
        avisos.append("Dados de bio.csv recebidos, mas o modelo atual não os usa.")
    comum = dict(padrao=tab_padrao, atributos=att, cobertura=info["cobertura"], avisos=avisos)

    dominio, sem_faixa = montar_dominio(padrao, confiavel, modelo.limites_treino_, preferencias)
    if dominio is None:
        motivo = ("sem domínio viável: " + (", ".join(sem_faixa) + " fora das faixas do treino"
                  if sem_faixa else "energia diária não cabe nos limites"))
        return _abster(motivo, **comum)
    if not dominio["livre"].any():
        return _abster("nenhum gene livre para otimizar (todos travados ou pouco confiáveis).", **comum)

    base = att[C.BASE]

    def prever(pop):
        delta, dp = modelo.prever_delta(h, pop)
        return base + delta, dp

    def avaliar(pop):
        glicose, _ = prever(pop)
        return glicose + C.PENALIDADE_DESVIO * np.abs(pop).mean(axis=1)

    manter = np.zeros((1, len(C.GENES)))
    custo_manter = avaliar(manter)[0]
    res = otimizar_quantidades(avaliar, dominio, semente, geracoes=geracoes, ao_gerar=ao_gerar)

    cenarios = {"Manter hábito": manter[0]}
    planos = {}
    if res.melhor_custo < custo_manter - 1e-8:
        status, motivo = "plano", ""
        cenarios["AG"] = res.melhor
        planos["AG"] = _tabela_plano(padrao, res.melhor)
    else:
        status, motivo = "manter", "nenhum plano superou manter o hábito no custo."

    xs = np.stack(list(cenarios.values()))
    glicose, dp = prever(xs)
    lo, hi = faixa_incerteza(modelo, glicose, dp)
    previsoes = pd.DataFrame({"glicose_d9_prevista": glicose, "faixa_inf_80": lo,
                              "faixa_sup_80": hi, "dp_entre_modelos": dp}, index=list(cenarios))

    explicacao = []
    if status == "plano":
        x = res.melhor
        contrib = {}
        for j, m in enumerate(C.MEDIDAS):
            so_m = np.zeros_like(x).reshape(N_DIAS, N_MED)
            so_m[:, j] = x.reshape(N_DIAS, N_MED)[:, j]
            contrib[m] = prever(so_m.reshape(1, -1))[0][0] - glicose[0]
        explicacao = _explicar(padrao, x, contrib, dominio["livre"], set(preferencias.get("travar", [])),
                               glicose[0] - glicose[1])
    return Recomendacao(status=status, motivo=motivo, planos=planos, previsoes=previsoes,
                        explicacao=explicacao, historico_ag=res.historico, **comum)
