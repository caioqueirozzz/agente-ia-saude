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


def _nome(m):
    return C.ROTULOS[m].split(" (")[0]


@dataclass
class Recomendacao:
    status: str                       # "plano", "manter" ou "abstencao"
    motivo: str = ""
    padrao: pd.DataFrame | None = None
    planos: dict = field(default_factory=dict)          # nome → DataFrame D7–D9 × medidas
    previsoes: pd.DataFrame | None = None               # cenário → glicose prevista e faixa marginal
    reducoes: pd.DataFrame | None = None                # plano → redução prevista e faixa pareada
    explicacao: list = field(default_factory=list)
    avisos: list = field(default_factory=list)
    atributos: pd.Series | None = None
    cobertura: pd.DataFrame | None = None
    historico_ag: pd.DataFrame | None = None
    parada: dict = field(default_factory=dict)          # gerações rodadas e motivo

    @property
    def abstencao(self):
        return self.status == "abstencao"

    def resumo(self):
        linhas = [f"Status: {self.status}" + (f" — {self.motivo}" if self.motivo else "")]
        if self.reducoes is not None:
            for nome, r in self.reducoes.iterrows():
                linhas.append(f"Plano {nome}: redução prevista pelo modelo {r.reducao_prevista:.1f} mg/dL "
                              f"(faixa de 80%: {r.faixa_inf_80:.1f} a {r.faixa_sup_80:.1f})")
        if self.parada:
            linhas.append(f"AG: {self.parada['geracoes']} gerações, {self.parada['avaliacoes']} avaliações "
                          f"({self.parada['motivo']}).")
        if self.padrao is not None:
            linhas += ["", "Padrão habitual (média D1–D6):", self.padrao.round(1).to_string()]
        for nome, plano in self.planos.items():
            linhas += ["", f"Plano {nome}:", plano.round(1).to_string()]
        if self.previsoes is not None:
            linhas += ["", "Glicose média de D9 prevista pelo modelo (mg/dL), faixas marginais:",
                       self.previsoes.round(1).to_string()]
        if self.explicacao:
            linhas += [""] + self.explicacao
        if self.avisos:
            linhas += ["", "Avisos:"] + [f"- {a}" for a in self.avisos]
        return "\n".join(linhas)


def _abster(motivo, **kw):
    return Recomendacao(status="abstencao", motivo=motivo, **kw)


def montar_dominio(padrao, confiavel, limites_treino, preferencias):
    """Limites por medida em desvio relativo ao padrão. Devolve (dict, []) ou (None, medidas sem faixa).

    Gene livre: [max(P5/padrão − 1, −m), min(P95/padrão − 1, +m)], com m = mudança máxima.
    Gene travado (preferência) ou pouco confiável: fixo em 0 (= padrão).
    Energia de cada dia (4·carb + 4·prot + 9·gord) fica em ±desvio_energia do padrão.
    """
    travar = set(preferencias.get("travar", []))
    mudanca = preferencias.get("mudanca_maxima", C.DESVIO_MAXIMO)
    mudanca = np.array([mudanca.get(m, C.DESVIO_MAXIMO) if isinstance(mudanca, dict) else mudanca
                        for m in C.MEDIDAS])
    desvio_energia = preferencias.get("desvio_energia", C.DESVIO_ENERGIA)

    p = padrao.to_numpy(dtype=float)
    livre = confiavel.to_numpy() & ~np.isin(C.MEDIDAS, list(travar))
    p05, p95 = limites_treino
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = np.where(livre, np.maximum(p05 / p - 1, -mudanca), 0.0)
        hi = np.where(livre, np.minimum(p95 / p - 1, mudanca), 0.0)
    pesos = C.PESOS_ENERGIA * np.nan_to_num(p)
    e_max = desvio_energia * pesos.sum()
    viavel = (lo <= hi).all() and lo @ pesos <= e_max and hi @ pesos >= -e_max
    if not viavel:
        return None, [C.ROTULOS[m] for m, a, b in zip(C.MEDIDAS, lo, hi) if a > b]
    return {"lo": np.tile(lo, N_DIAS), "hi": np.tile(hi, N_DIAS), "pesos": pesos,
            "e_lo": -e_max, "e_hi": e_max, "livre": livre}, []


def otimizar_quantidades(avaliar, dominio, semente, geracoes=C.GERACOES, populacao=C.POPULACAO,
                         paciencia=C.PACIENCIA_AG, ao_gerar=None):
    """AG de objetivo único (custo = glicose prevista + penalidade de esforço) com parada por estagnação."""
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
    return ag.evoluir(avaliar, inicial, gerar, geracoes, C.ELITES, rng, ao_gerar=ao_gerar,
                      paciencia=paciencia, tolerancia=C.TOLERANCIA_AG)


def polir(x, efeito, dominio):
    """Limpa mudanças que o modelo não premia.

    1. Genes sem energia (fibra, Fitbit) voltam ao padrão se não têm efeito ou se a mudança
       aumenta a glicose prevista (ex.: Fitbit caindo com coeficiente ≤ 0).
    2. Genes com energia que não têm efeito (|efeito| < EFEITO_NULO) ou que se moveram contra o
       próprio efeito (ex.: gordura subindo com coeficiente > 0) voltam ao padrão. Se a energia do
       dia sair da faixa, só os genes sem efeito se movem, o mínimo necessário, começando pelo que
       mais rende kcal.
       Se nem assim couber, o dia fica como o AG deixou.
    Devolve o plano polido e uma máscara (3, 5) dos genes que ficaram mexidos só para compensar energia.
    """
    pesos, e_lo, e_hi = dominio["pesos"], dominio["e_lo"], dominio["e_hi"]
    lo, hi = dominio["lo"].reshape(N_DIAS, N_MED), dominio["hi"].reshape(N_DIAS, N_MED)
    x = x.reshape(N_DIAS, N_MED).copy()
    ef = efeito.reshape(N_DIAS, N_MED)
    nulo = np.abs(ef) < C.EFEITO_NULO
    sem_energia = pesos == 0
    x[(sem_energia & (x * ef >= 0)) | (sem_energia & nulo)] = 0.0
    compensa = np.zeros_like(x, dtype=bool)
    for d in range(N_DIAS):
        alvo = nulo[d] & ~sem_energia
        contra = ~nulo[d] & ~sem_energia & (x[d] * ef[d] > 0)
        xd = x[d].copy()
        xd[alvo | contra] = 0.0
        energia = xd @ pesos
        if e_lo - 1e-9 <= energia <= e_hi + 1e-9:
            x[d] = xd
            continue
        falta = (e_lo if energia < e_lo else e_hi) - energia
        limite = hi[d] if falta > 0 else lo[d]
        for j in sorted(np.flatnonzero(alvo), key=lambda j: -pesos[j]):
            if abs(falta) < 1e-9:
                break
            passo = np.clip(falta / pesos[j], min(0, limite[j] - xd[j]), max(0, limite[j] - xd[j]))
            xd[j] += passo
            falta -= passo * pesos[j]
            compensa[d, j] = abs(passo) > 0
        if abs(falta) < 1e-6:
            x[d] = xd
        else:
            compensa[d] = False
    return x.reshape(-1), compensa


def _tabela_plano(padrao, x):
    abs_ = padrao.to_numpy(dtype=float) * (1 + x.reshape(N_DIAS, N_MED))
    return pd.DataFrame(abs_, index=[f"D{d}" for d in C.FUTURO], columns=C.MEDIDAS)


def _explicar(x, contribuicoes, livre, travar, compensa, efeito):
    """Frases curtas, por regra. Contribuição um-de-cada-vez por medida."""
    frases = []
    if contribuicoes:
        medida, valor = min(contribuicoes.items(), key=lambda kv: kv[1])
        if valor < -0.05:
            frases.append(f"A maior parte da redução prevista vem de mudar {_nome(medida).lower()} "
                          f"({valor:+.1f} mg/dL, mudando só essa medida).")
    mud = x.reshape(N_DIAS, N_MED)
    ef = efeito.reshape(N_DIAS, N_MED)
    for j, m in enumerate(C.MEDIDAS):
        if m in travar:
            frases.append(f"{_nome(m)} ficou travada por sua preferência.")
        elif not livre[j]:
            frases.append(f"{_nome(m)} ficou no padrão: poucos dias válidos em D1–D6.")
        else:
            for d in np.flatnonzero(compensa[:, j]):
                causa = max((k for k in range(N_MED) if C.PESOS_ENERGIA[k] > 0 and not compensa[d, k]),
                            key=lambda k: abs(mud[d, k] * C.PESOS_ENERGIA[k]))
                verbo = "do corte de" if mud[d, causa] < 0 else "do aumento de"
                frases.append(f"{_nome(m)} {100 * mud[d, j]:+.0f}% em D{C.FUTURO[d]} para compensar a energia "
                              f"{verbo} {_nome(C.MEDIDAS[causa]).lower()}.")
            outros = [(d, v) for i, (d, v) in enumerate(zip(C.FUTURO, mud[:, j]))
                      if abs(v) >= 0.01 and not compensa[i, j]]
            if outros:
                frases.append(f"{_nome(m)}: " + ", ".join(f"D{d} {100 * v:+.0f}%" for d, v in outros) + ".")
            elif not compensa[:, j].any() and (np.abs(ef[:, j]) < C.EFEITO_NULO).all():
                frases.append(f"{_nome(m)} ficou no padrão: sem efeito no modelo.")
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

    def avaliar(pop):
        delta, _ = modelo.prever_delta(h, pop)
        return base + delta + C.PENALIDADE_DESVIO * np.abs(pop).mean(axis=1)

    manter = np.zeros(len(C.GENES))
    custo_manter = avaliar(manter[None])[0]
    res = otimizar_quantidades(avaliar, dominio, semente, geracoes=geracoes, ao_gerar=ao_gerar)
    parada = {"geracoes": res.geracoes, "avaliacoes": res.avaliacoes, "motivo": res.motivo_parada}

    efeito = modelo.efeito_genes(h, res.melhor[None])
    x, compensa = polir(res.melhor, efeito, dominio)
    reparo = (dominio["lo"], dominio["hi"], dominio["pesos"], dominio["e_lo"], dominio["e_hi"])
    if not ag.dentro_do_dominio(x[None], *reparo)[0] or avaliar(x[None])[0] > res.melhor_custo + 1e-9:
        x, compensa = res.melhor, np.zeros((N_DIAS, N_MED), dtype=bool)
        avisos.append("O polimento não foi aplicado (piorava o custo ou saía do domínio).")

    cenarios = {"Manter hábito": manter}
    planos = {}
    if avaliar(x[None])[0] < custo_manter - 1e-8:
        status, motivo = "plano", ""
        cenarios["AG"] = x
        planos["AG"] = _tabela_plano(padrao, x)
    else:
        status, motivo = "manter", "nenhum plano superou manter o hábito no custo."

    xs = np.stack(list(cenarios.values()))
    principal, membros = modelo.prever_membros(h, xs)
    glicose = base + principal
    dp = membros.std(axis=0)
    lo, hi = faixa_incerteza(modelo, glicose, dp)
    previsoes = pd.DataFrame({"glicose_d9_prevista": glicose, "faixa_inf_80": lo,
                              "faixa_sup_80": hi, "dp_entre_modelos": dp}, index=list(cenarios))
    # Faixa da diferença: cada membro bootstrap prevê os dois cenários; o resíduo comum se cancela.
    reducoes = pd.DataFrame(
        [{"reducao_prevista": principal[0] - principal[k],
          "faixa_inf_80": np.quantile(membros[:, 0] - membros[:, k], 0.10),
          "faixa_sup_80": np.quantile(membros[:, 0] - membros[:, k], 0.90)}
         for k in range(1, len(cenarios))],
        index=list(cenarios)[1:]) if len(cenarios) > 1 else None

    explicacao = []
    if status == "plano":
        contrib = {}
        for j, m in enumerate(C.MEDIDAS):
            so_m = np.zeros((N_DIAS, N_MED))
            so_m[:, j] = x.reshape(N_DIAS, N_MED)[:, j]
            contrib[m] = modelo.prever_delta(h, so_m.reshape(1, -1))[0][0] - principal[0]
        explicacao = _explicar(x, contrib, dominio["livre"], set(preferencias.get("travar", [])),
                               compensa, efeito)
    return Recomendacao(status=status, motivo=motivo, planos=planos, previsoes=previsoes,
                        reducoes=reducoes, explicacao=explicacao, historico_ag=res.historico,
                        parada=parada, **comum)
