"""Recomendador: recebe D1–D6 de uma pessoa, roda o NSGA-II na hora e devolve 3 planos para D7–D9.

Dois modos:
- "quantidades": 15 genes contínuos (5 totais diários × D7–D9) em desvio relativo ao padrão;
- "cardapio": genes inteiros que escolhem refeições reais da própria pessoa em D1–D6.
Objetivos (minimizar): glicose média de D9 prevista (saturada em PISO_GLICOSE), esforço de mudança
(média dos desvios relativos absolutos) e incerteza da redução (desvio-padrão, entre os membros do
bootstrap, da diferença manter − plano). Plausibilidade (Mahalanobis) entra como restrição.

Nada aqui lê D7–D9 ou o D9 observado: a entrada é recortada para seis dias antes de qualquer cálculo.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import ag
from . import config as C
from . import nsga2
from .atributos import atributos_historicos, padrao_pessoal, totais_diarios
from .cardapio import NOMES_TIPO, gerador_filhos, montar_cardapio
from .dados import selecionar_entrada
from .modelos import carregar_modelo, faixa_incerteza

N_DIAS, N_MED = len(C.FUTURO), len(C.MEDIDAS)
NOMES_PLANOS = ["Conservador", "Equilibrado", "Intenso"]


def _nome(m):
    return C.ROTULOS[m].split(" (")[0]


@dataclass
class Recomendacao:
    status: str                       # "plano", "manter" ou "abstencao"
    motivo: str = ""
    modo: str = "quantidades"
    padrao: pd.DataFrame | None = None
    planos: dict = field(default_factory=dict)          # nome → DataFrame D7–D9 × medidas (totais)
    cardapios: dict = field(default_factory=dict)       # nome → DataFrame legível (modo cardápio)
    previsoes: pd.DataFrame | None = None               # cenário → glicose prevista e faixa marginal
    reducoes: pd.DataFrame | None = None                # plano → redução prevista e faixa pareada
    explicacoes: dict = field(default_factory=dict)     # nome → lista de frases
    fronteira: pd.DataFrame | None = None               # pontos da 1ª frente viável
    avisos: list = field(default_factory=list)
    atributos: pd.Series | None = None
    cobertura: pd.DataFrame | None = None
    historico: pd.DataFrame | None = None               # por geração
    parada: dict = field(default_factory=dict)
    desvios: dict = field(default_factory=dict)         # nome → vetor (15,) de desvios do plano

    @property
    def abstencao(self):
        return self.status == "abstencao"

    @property
    def explicacao(self):
        return self.explicacoes.get("Equilibrado", next(iter(self.explicacoes.values()), []))

    def resumo(self):
        linhas = [f"Status: {self.status} (modo {self.modo})" + (f" — {self.motivo}" if self.motivo else "")]
        if self.reducoes is not None:
            for nome, r in self.reducoes.iterrows():
                linhas.append(f"Plano {nome}: redução prevista pelo modelo {r.reducao_prevista:.1f} mg/dL "
                              f"(faixa de 80%: {r.faixa_inf_80:.1f} a {r.faixa_sup_80:.1f}); "
                              f"esforço {100 * r.esforco:.0f}%")
        if self.parada:
            linhas.append(f"NSGA-II: {self.parada['geracoes']} gerações, {self.parada['avaliacoes']} avaliações, "
                          f"{self.parada['n_frente']} pontos na frente viável.")
        if self.padrao is not None:
            linhas += ["", "Padrão habitual (média D1–D6):", self.padrao.round(1).to_string()]
        for nome, plano in self.planos.items():
            linhas += ["", f"Plano {nome}:", plano.round(1).to_string()]
            if nome in self.cardapios:
                linhas += list(self.cardapios[nome]["texto"])
            linhas += [f"  · {f}" for f in self.explicacoes.get(nome, [])]
        if self.previsoes is not None:
            linhas += ["", "Glicose média de D9 prevista pelo modelo (mg/dL), faixas marginais:",
                       self.previsoes.round(1).to_string()]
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
                         paciencia=C.PACIENCIA_AG, ao_gerar=None, taxa_mutacao=C.TAXA_MUTACAO,
                         torneio=C.TORNEIO):
    """AG de objetivo único (custo = glicose prevista + penalidade de esforço) com parada por estagnação."""
    lo, hi = dominio["lo"], dominio["hi"]
    reparo = (lo, hi, dominio["pesos"], dominio["e_lo"], dominio["e_hi"])
    rng = np.random.default_rng(semente)
    escala = C.ESCALA_MUTACAO * (hi - lo)

    def gerar(pop, custos, geracao, rng):
        n = len(pop) - C.ELITES
        pai = pop[ag.selecao_torneio(custos, n, torneio, rng)]
        mae = pop[ag.selecao_torneio(custos, n, torneio, rng)]
        filhos = ag.cruzamento_aritmetico(pai, mae, rng)
        filhos = ag.mutacao_gaussiana(filhos, taxa_mutacao, escala, rng)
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


@dataclass
class Contexto:
    """Tudo que a avaliação de um plano precisa, já calculado a partir de D1–D6."""
    modelo: object
    h: np.ndarray
    base: float
    padrao: pd.Series
    confiavel: pd.Series
    dominio: dict | None
    plaus: object | None
    limite_plaus: float
    membros_manter: np.ndarray
    glicose_manter: float

    def avaliar(self, x):
        """x: (n, 15) desvios. Devolve F (n, 3), violação (n,), glicose prevista (n,)."""
        principal, membros = self.modelo.prever_membros(self.h, x)
        glicose = self.base + principal
        F = np.column_stack([np.maximum(glicose, C.PISO_GLICOSE), np.abs(x).mean(axis=1),
                             (self.membros_manter[:, None] - membros).std(axis=0)])
        viol = self.plaus.violacao(x, self.limite_plaus) if self.plaus is not None else np.zeros(len(x))
        return F, viol, glicose


def nsga_quantidades(ctx, semente, populacao, geracoes, cruzamento=C.CRUZAMENTO_QUANTIDADES, ao_gerar=None):
    d = ctx.dominio
    reparo = (d["lo"], d["hi"], d["pesos"], d["e_lo"], d["e_hi"])
    escala = C.ESCALA_MUTACAO * (d["hi"] - d["lo"])
    rng = np.random.default_rng(semente)

    def gerar(pop, rank, crowd, g, rng):
        n = len(pop)
        pai = pop[nsga2.torneio_rank(rank, crowd, n, rng)]
        mae = pop[nsga2.torneio_rank(rank, crowd, n, rng)]
        if cruzamento == "blocos":
            filhos = ag.cruzamento_blocos(pai, mae, rng, N_MED)
        else:
            filhos = ag.cruzamento_aritmetico(pai, mae, rng)
        return ag.reparar(ag.mutacao_gaussiana(filhos, C.TAXA_MUTACAO_NSGA, escala, rng), *reparo)

    inicial = ag.reparar(rng.uniform(d["lo"], d["hi"], size=(populacao, len(d["lo"]))), *reparo)
    inicial[0] = 0.0                       # o hábito entra na população inicial
    res = nsga2.evoluir(lambda p: ctx.avaliar(p)[:2], inicial, gerar, geracoes, rng, ao_gerar=ao_gerar)
    return res, res.populacao


def nsga_cardapio(ctx, card, preferencias, semente, populacao, geracoes, cruzamento="dia", ao_gerar=None):
    livres = ctx.confiavel.to_numpy()
    e0 = np.nan_to_num(ctx.padrao.to_numpy()) @ C.PESOS_ENERGIA
    de = preferencias.get("desvio_energia", C.DESVIO_ENERGIA)
    limites = {}
    for m in preferencias.get("travar", []):
        limites[m] = 0.10                    # "travar" no cardápio = ficar a até 10% do padrão
    mud = preferencias.get("mudanca_maxima")
    if mud is not None:
        for m in C.MEDIDAS:
            limites.setdefault(m, mud.get(m, np.inf) if isinstance(mud, dict) else mud)
    idx_lim = [(C.MEDIDAS.index(m), v) for m, v in limites.items()]

    def avaliar(pop):
        x = card.desvios(pop, livres)
        F, viol, _ = ctx.avaliar(x)
        energia = card.totais(pop) @ C.PESOS_ENERGIA
        viol = viol + np.clip(np.abs(energia / e0 - 1) - de, 0, None).sum(axis=1)
        viol = viol + card.repeticoes(pop)
        x3 = x.reshape(len(x), N_DIAS, N_MED)
        for j, v in idx_lim:
            viol = viol + np.clip(np.abs(x3[:, :, j]) - v, 0, None).sum(axis=1)
        return F, viol

    rng = np.random.default_rng(semente)
    gerar = gerador_filhos(card, cruzamento=cruzamento)
    res = nsga2.evoluir(avaliar, card.sortear(populacao, rng), gerar, geracoes, rng, ao_gerar=ao_gerar)
    return res, card.desvios(res.populacao, livres)


def escolher_planos(F, glicose, glicose_manter):
    """Índices (na frente) dos planos Conservador, Equilibrado e Intenso, ou {} se não há redução.

    A escolha usa só o compromisso redução × esforço: primeiro filtramos os pontos não dominados
    nesses dois eixos (a frente 3D tem pontos que só estão nela por terem incerteza menor).
    - Intenso: maior redução prevista (empate: menor esforço);
    - Conservador: menor esforço entre os que alcançam ≥ FRACAO_CONSERVADOR da maior redução;
    - Equilibrado: joelho da curva redução × esforço, no trecho entre o conservador e o intenso.
    """
    reducao = glicose_manter - glicose
    com_reducao = np.flatnonzero(reducao > C.REDUCAO_MINIMA)
    if not len(com_reducao):
        return {}
    F2 = np.column_stack([-reducao[com_reducao], F[com_reducao, 1]])
    rank2, _ = nsga2.ordenar_nao_dominados(F2, np.zeros(len(F2)))
    cand = com_reducao[rank2 == 0]
    r, e = reducao[cand], F[cand, 1]
    intenso = cand[np.lexsort((e, -r))[0]]
    ok = r >= C.FRACAO_CONSERVADOR * r.max()
    conservador = cand[ok][np.lexsort((-r[ok], e[ok]))[0]]
    trecho = r >= reducao[conservador]          # joelho entre o conservador e o intenso
    equilibrado = cand[trecho][nsga2.joelho(np.column_stack([-r[trecho], e[trecho]]))]
    return {"Conservador": conservador, "Equilibrado": equilibrado, "Intenso": intenso}


def preparar_contexto(serie_6_dias, bio=None, preferencias=None, modelo=None, modo="quantidades"):
    """Valida a entrada e calcula atributos, padrão, domínio e referência de "manter o hábito".

    Devolve (Contexto, serie D1–D6, campos comuns) ou uma Recomendacao de abstenção.
    """
    preferencias = preferencias or {}
    modelo = modelo if modelo is not None else carregar_modelo()
    avisos = []
    serie, info = selecionar_entrada(serie_6_dias)
    if serie is None:
        return _abster(f"são necessários {C.DIAS_HISTORICO} dias completos e consecutivos "
                       f"(≥{C.COBERTURA_MINIMA:.0%} de Libre e ≥1 refeição); "
                       f"recebidos {info['dias_completos']} completos de {info['datas_recebidas']} datas.",
                       modo=modo, cobertura=info["cobertura"])
    if info["datas_recebidas"] > C.DIAS_HISTORICO:
        avisos.append(f"Recebidas {info['datas_recebidas']} datas; usados os 6 dias completos mais recentes.")

    diario = totais_diarios(serie)
    att = atributos_historicos(serie, diario).iloc[0].copy()
    for chave in ("hba1c", "bmi", "age"):
        if bio and bio.get(chave) is not None:
            att[chave] = float(bio[chave])
    padrao, dias, confiavel = (t.iloc[0] for t in padrao_pessoal(diario))
    tab_padrao = pd.DataFrame({"padrao_d1_d6": padrao, "dias_validos": dias, "confiavel": confiavel})
    for m in C.MEDIDAS:
        if not confiavel[m]:
            avisos.append(f"{C.ROTULOS[m]}: {int(dias[m])} dia(s) válido(s) em D1–D6; fica fixo no padrão.")
    h = att.reindex(modelo.historico).to_numpy(dtype=float)
    for nome in np.array(modelo.historico)[np.isnan(h)]:
        avisos.append(f"Atributo {nome} ausente; usada a mediana do treino.")
    comum = dict(modo=modo, padrao=tab_padrao, atributos=att, cobertura=info["cobertura"], avisos=avisos)

    dominio, sem_faixa = montar_dominio(padrao, confiavel, modelo.limites_treino_, preferencias)
    if modo == "quantidades":
        if dominio is None:
            motivo = ("sem domínio viável: " + (", ".join(sem_faixa) + " fora das faixas do treino"
                      if sem_faixa else "energia diária não cabe nos limites"))
            return _abster(motivo, **comum)
        if not dominio["livre"].any():
            return _abster("nenhum gene livre para otimizar (todos travados ou pouco confiáveis).", **comum)

    base = att[C.BASE]
    principal0, membros0 = modelo.prever_membros(h, np.zeros((1, len(C.GENES))))
    plaus = getattr(modelo, "plausibilidade_", None)
    ctx = Contexto(modelo, h, base, padrao, confiavel, dominio, plaus,
                   plaus.limite_pessoal() if plaus is not None else np.inf,
                   membros0[:, 0], base + principal0[0])
    return ctx, serie, comum


def recomendar(serie_6_dias: pd.DataFrame, bio: dict | None = None, preferencias: dict | None = None,
               modelo=None, semente: int = C.SEMENTE, modo: str = "quantidades",
               geracoes: int | None = None, populacao: int | None = None, cruzamento: str | None = None,
               ao_gerar=None) -> Recomendacao:
    preferencias = preferencias or {}
    geracoes = geracoes or C.GERACOES_NSGA
    populacao = populacao or C.POPULACAO_NSGA
    if modo not in {"quantidades", "cardapio"}:
        raise ValueError("modo deve ser 'quantidades' ou 'cardapio'")
    if modelo is None:
        modelo = carregar_modelo()

    prep = preparar_contexto(serie_6_dias, bio, preferencias, modelo, modo)
    if isinstance(prep, Recomendacao):
        return prep
    ctx, serie, comum = prep
    h, padrao, confiavel, dominio, avisos = ctx.h, ctx.padrao, ctx.confiavel, ctx.dominio, comum["avisos"]
    base = ctx.base
    zero = np.zeros((1, len(C.GENES)))
    principal0 = np.array([ctx.glicose_manter - base])

    if ctx.glicose_manter <= C.PISO_GLICOSE:
        return Recomendacao(
            status="manter", motivo=(f"a glicose média de D9 prevista mantendo o hábito ({ctx.glicose_manter:.1f} mg/dL) "
                                     f"já está abaixo do piso de {C.PISO_GLICOSE:.0f} mg/dL; não buscamos reduzir mais."),
            **comum)

    card = None
    if modo == "quantidades":
        res, X = nsga_quantidades(ctx, semente, populacao, geracoes,
                                  cruzamento or C.CRUZAMENTO_QUANTIDADES, ao_gerar)
    else:
        card = montar_cardapio(serie, padrao, confiavel)
        if card is None:
            return _abster("sem refeições completas em D1–D6 para montar um cardápio.", **comum)
        res, X = nsga_cardapio(ctx, card, preferencias, semente, populacao, geracoes,
                               cruzamento or "dia", ao_gerar)

    frente = res.frente()
    compensacoes = {}
    if modo == "quantidades" and len(frente):
        # Polimento de toda a frente antes de escolher: genes sem efeito voltam ao padrão.
        X = X.copy()
        reparo = (dominio["lo"], dominio["hi"], dominio["pesos"], dominio["e_lo"], dominio["e_hi"])
        for i in frente:
            xp, cp = polir(X[i], modelo.efeito_genes(h, X[i][None]), dominio)
            F0, v0, g0 = ctx.avaliar(X[i][None])
            F1, v1, g1 = ctx.avaliar(xp[None])
            if (ag.dentro_do_dominio(xp[None], *reparo)[0] and v1[0] <= v0[0] + 1e-9
                    and g1[0] <= g0[0] + 1e-9 and F1[0, 1] <= F0[0, 1] + 1e-9):
                X[i], compensacoes[i] = xp, cp
        Fp, vp, _ = ctx.avaliar(X[frente])
        rank_p, _ = nsga2.ordenar_nao_dominados(Fp, vp)
        frente = frente[rank_p == 0]
        _, unicos = np.unique(np.round(ctx.avaliar(X[frente])[0], 6), axis=0, return_index=True)
        frente = frente[np.sort(unicos)]
    _, _, glic_frente = ctx.avaliar(X[frente]) if len(frente) else (None, None, np.array([]))
    parada = {"geracoes": int(res.historico["geracao"].iloc[-1]), "avaliacoes": res.avaliacoes,
              "n_frente": len(frente)}
    if not len(frente):
        return _abster("nenhum plano viável (restrições de energia, repetição ou plausibilidade).",
                       historico=res.historico, parada=parada, **comum)
    F_frente = ctx.avaliar(X[frente])[0]          # objetivos já com o polimento aplicado
    fronteira = pd.DataFrame({"glicose_d9_prevista": glic_frente, "reducao_prevista": ctx.glicose_manter - glic_frente,
                              "esforco": F_frente[:, 1], "incerteza": F_frente[:, 2], "plano": ""})
    escolhidos = escolher_planos(F_frente, glic_frente, ctx.glicose_manter)
    if not escolhidos:
        return Recomendacao(status="manter", motivo="nenhum plano da frente reduz a glicose prevista.",
                            fronteira=fronteira, historico=res.historico, parada=parada, **comum)

    cenarios, planos, cardapios, explicacoes, desvios = {"Manter hábito": zero[0]}, {}, {}, {}, {}
    for nome, i in escolhidos.items():
        fronteira.loc[i, "plano"] = (fronteira.loc[i, "plano"] + " " + nome).strip()
        x = X[frente[i]]
        compensa = compensacoes.get(frente[i], np.zeros((N_DIAS, N_MED), dtype=bool))
        if modo == "quantidades":
            planos[nome] = _tabela_plano(padrao, x)
        else:
            planos[nome] = pd.DataFrame(card.totais(res.populacao[frente[i]][None])[0],
                                        index=[f"D{d}" for d in C.FUTURO], columns=C.MEDIDAS)
            cardapios[nome] = card.descrever(res.populacao[frente[i]])
        cenarios[nome] = x
        desvios[nome] = x
        contrib = {}
        for j, m in enumerate(C.MEDIDAS):
            so_m = np.zeros((N_DIAS, N_MED))
            so_m[:, j] = x.reshape(N_DIAS, N_MED)[:, j]
            contrib[m] = modelo.prever_delta(h, so_m.reshape(1, -1))[0][0] - principal0[0]
        livre = dominio["livre"] if dominio else confiavel.to_numpy()
        explicacoes[nome] = _explicar(x, contrib, livre, set(preferencias.get("travar", [])),
                                      compensa, modelo.efeito_genes(h, x[None]))

    xs = np.stack(list(cenarios.values()))
    principal, membros = modelo.prever_membros(h, xs)
    glicose = base + principal
    dp = membros.std(axis=0)
    lo, hi = faixa_incerteza(modelo, glicose, dp)
    previsoes = pd.DataFrame({"glicose_d9_prevista": glicose, "faixa_inf_80": lo,
                              "faixa_sup_80": hi, "dp_entre_modelos": dp}, index=list(cenarios))
    dif = membros[:, [0]] - membros[:, 1:]
    reducoes = pd.DataFrame({
        "reducao_prevista": principal[0] - principal[1:],
        "faixa_inf_80": np.quantile(dif, 0.10, axis=0), "faixa_sup_80": np.quantile(dif, 0.90, axis=0),
        "esforco": np.abs(xs[1:]).mean(axis=1), "incerteza": dif.std(axis=0),
    }, index=list(cenarios)[1:])
    if card is not None:
        avisos.append(f"Cardápio com {len(card.opcoes)} refeições registradas em D1–D6 e "
                      f"{len(card.vagas)} vagas por dia ({', '.join(NOMES_TIPO.get(v, v) for v in card.vagas)}).")
    return Recomendacao(status="plano", planos=planos, cardapios=cardapios, previsoes=previsoes,
                        reducoes=reducoes, explicacoes=explicacoes, fronteira=fronteira,
                        historico=res.historico, parada=parada, desvios=desvios, **comum)
