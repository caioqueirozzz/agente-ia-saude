"""Recomendador: recebe D1–D6 de uma pessoa, roda o NSGA-II na hora e devolve 3 planos para D7–D9.

Dois modos:
- "quantidades": 15 genes contínuos (5 totais diários × D7–D9) em desvio relativo ao padrão;
- "cardapio": genes inteiros que escolhem refeições reais da própria pessoa em D1–D6.
Objetivos (minimizar): glicose média de D9 prevista (saturada em PISO_GLICOSE) e esforço de mudança
(no cardápio: fração de vagas trocadas em relação ao cardápio típico). Com n_objetivos=3 entra também
a incerteza da redução (desvio-padrão, entre os membros do bootstrap, da diferença manter − plano);
o padrão é 2 (ver C.N_OBJETIVOS_NSGA). A incerteza sempre aparece na saída como faixa de 80% da redução. Plausibilidade (Mahalanobis) entra como restrição.

Nada aqui lê D7–D9 ou o D9 observado: a entrada é recortada para seis dias antes de qualquer cálculo.
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from . import ag
from . import config as C
from . import explicar as E
from . import nsga2
from .atributos import atributos_historicos, padrao_pessoal, totais_diarios
from .cardapio import NOMES_TIPO, gerador_filhos, montar_cardapio, mudanca_relativa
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
    previsoes: pd.DataFrame | None = None               # cenário → glicose prevista e intervalo de previsão de 80%
    reducoes: pd.DataFrame | None = None                # plano → redução prevista e faixa de 80% da redução
    explicacoes: dict = field(default_factory=dict)     # nome → lista de frases
    fronteira: pd.DataFrame | None = None               # pontos da 1ª frente viável
    avisos: list = field(default_factory=list)
    atributos: pd.Series | None = None
    cobertura: pd.DataFrame | None = None
    historico: pd.DataFrame | None = None               # por geração
    parada: dict = field(default_factory=dict)
    desvios: dict = field(default_factory=dict)         # nome → vetor (15,) de desvios do plano
    shapley: dict = field(default_factory=dict)         # nome → {"medida": Series, "dia": Series}
    restricoes: dict = field(default_factory=dict)      # nome → DataFrame de restrições ativas
    contexto: object = None                             # Contexto usado (para o simulador do app)
    referencia: pd.DataFrame | None = None              # totais de "manter" (padrão ou cardápio típico)
    cardapio_tipico: list = field(default_factory=list) # frases: qual refeição ocupa cada vaga no típico
    diferenca_tipico: dict = field(default_factory=dict)# cardápio típico × dia médio (fração) e extras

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
                              f"({C.NOME_FAIXA_REDUCAO}: {r.faixa_inf_80:.1f} a {r.faixa_sup_80:.1f}); "
                              f"esforço {100 * r.esforco:.0f}%")
        if self.reducoes is not None:
            linhas.append(C.AVISO_FAIXA_REDUCAO)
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
            linhas += ["", f"Glicose média de D9 prevista pelo modelo (mg/dL), com {C.NOME_INTERVALO}:",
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
        t_lo, t_hi = p05 / p - 1, p95 / p - 1
        lo = np.where(livre, np.maximum(t_lo, -mudanca), 0.0)
        hi = np.where(livre, np.minimum(t_hi, mudanca), 0.0)
    origem_lo = np.where(~livre, "fixo", np.where(t_lo > -mudanca, "treino", "mudanca"))
    origem_hi = np.where(~livre, "fixo", np.where(t_hi < mudanca, "treino", "mudanca"))
    pesos = C.PESOS_ENERGIA * np.nan_to_num(p)
    e_max = desvio_energia * pesos.sum()
    viavel = (lo <= hi).all() and lo @ pesos <= e_max and hi @ pesos >= -e_max
    if not viavel:
        return None, [C.ROTULOS[m] for m, a, b in zip(C.MEDIDAS, lo, hi) if a > b]
    return {"lo": np.tile(lo, N_DIAS), "hi": np.tile(hi, N_DIAS), "pesos": pesos,
            "e_lo": -e_max, "e_hi": e_max, "livre": livre,
            "origem_lo": np.tile(origem_lo, N_DIAS), "origem_hi": np.tile(origem_hi, N_DIAS)}, []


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
    n_objetivos: int = 2
    x_manter: np.ndarray | None = None   # desvios de "manter" (zeros; no cardápio, o cardápio típico)

    def avaliar(self, x):
        """x: (n, 15) desvios. Devolve F (n, 3) = [glicose saturada, esforço, incerteza], violação (n,)
        e glicose prevista (n,). O NSGA-II usa as n_objetivos primeiras colunas de F."""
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
    def avaliar(p):
        F, viol, _ = ctx.avaliar(p)
        return F[:, :ctx.n_objetivos], viol

    res = nsga2.evoluir(avaliar, inicial, gerar, geracoes, rng, ao_gerar=ao_gerar)
    return res, res.populacao


def limites_cardapio(preferencias):
    """Limite de |desvio| por medida no cardápio. Padrão: ±DESVIO_MAXIMO, como no modo quantidades.
    "travar" = ficar a até 10% do padrão (refeições reais quase nunca repetem o padrão exato).
    Com preferencias["liberar_limite_gene"] o limite por gene sai (o modelo pode extrapolar)."""
    mud = preferencias.get("mudanca_maxima", C.DESVIO_MAXIMO)
    limites = {}
    for m in C.MEDIDAS:
        if m in preferencias.get("travar", []):
            limites[m] = 0.10
        elif not preferencias.get("liberar_limite_gene", False):
            limites[m] = mud.get(m, C.DESVIO_MAXIMO) if isinstance(mud, dict) else mud
    return limites


def contexto_cardapio(ctx, card):
    """Contexto do modo cardápio: "manter" passa a ser o cardápio típico (não o padrão médio).
    A glicose de referência, os membros do bootstrap de referência e o limite de plausibilidade
    são recalculados para esse cardápio, que sempre é aceito."""
    x0 = card.desvios(card.tipica[None], ctx.confiavel.to_numpy())
    principal, membros = ctx.modelo.prever_membros(ctx.h, x0)
    limite = ctx.limite_plaus
    if ctx.plaus is not None:
        limite = max(limite, float(ctx.plaus.distancia(x0).max()) + 1e-9)
    return replace(ctx, x_manter=x0[0], glicose_manter=float(ctx.base + principal[0]),
                   membros_manter=membros[:, 0], limite_plaus=limite)


def energia_tipica(card):
    """Energia (kcal de macros) de um dia do cardápio típico."""
    return float(card.totais(card.tipica[None])[0, 0] @ C.PESOS_ENERGIA)


def avaliador_cardapio(ctx, card, preferencias):
    """Avaliação de cardápios (ctx vindo de contexto_cardapio). Objetivos: glicose prevista, esforço
    do cardápio (vagas trocadas) e incerteza. Restrições, todas em relação ao cardápio típico:
    energia diária, repetição das refeições trocadas, limite por gene e plausibilidade."""
    livres = ctx.confiavel.to_numpy()
    x0 = ctx.x_manter.reshape(N_DIAS, N_MED)
    e0 = energia_tipica(card)
    de = preferencias.get("desvio_energia", C.DESVIO_ENERGIA)
    idx_lim = [(C.MEDIDAS.index(m), v) for m, v in limites_cardapio(preferencias).items()]

    def avaliar(pop):
        x = card.desvios(pop, livres)
        F, viol, _ = ctx.avaliar(x)
        F[:, 1] = card.esforco(pop, livres)
        energia = card.totais(pop) @ C.PESOS_ENERGIA
        viol = viol + np.clip(np.abs(energia / e0 - 1) - de, 0, None).sum(axis=1)
        viol = viol + card.repeticoes(pop)
        x3 = mudanca_relativa(x.reshape(len(x), N_DIAS, N_MED), x0)
        for j, v in idx_lim:
            viol = viol + np.clip(np.abs(x3[:, :, j]) - v, 0, None).sum(axis=1)
        return F[:, :ctx.n_objetivos], viol
    return avaliar


def nsga_cardapio(ctx, card, preferencias, semente, populacao, geracoes, cruzamento="dia", ao_gerar=None):
    avaliar = avaliador_cardapio(ctx, card, preferencias)
    rng = np.random.default_rng(semente)
    gerar = gerador_filhos(card, cruzamento=cruzamento)
    inicial = card.sortear(populacao, rng)
    inicial[0] = card.tipica                  # o cardápio típico entra na população inicial
    res = nsga2.evoluir(avaliar, inicial, gerar, geracoes, rng, ao_gerar=ao_gerar)
    return res, card.desvios(res.populacao, ctx.confiavel.to_numpy())


def reducao_saturada(glicose, glicose_manter):
    return glicose_manter - np.maximum(np.asarray(glicose, dtype=float), C.PISO_GLICOSE)


def escolher_planos(F, glicose, glicose_manter):
    """Índices (na frente) dos planos Conservador, Equilibrado e Intenso, ou {} se não há redução.

    A escolha usa só o compromisso redução × esforço: primeiro filtramos os pontos não dominados
    nesses dois eixos (com 3 objetivos a frente tem pontos que só estão nela por terem incerteza menor).
    A redução é saturada no piso, como no objetivo do NSGA-II: glicose_manter − max(glicose, PISO).
    Abaixo do piso não há ganho; entre pontos empatados pela saturação, fica o de menor esforço.
    - Intenso: maior redução prevista (empate: menor esforço);
    - Conservador: menor esforço entre os que alcançam ≥ FRACAO_CONSERVADOR da maior redução;
    - Equilibrado: joelho da curva redução × esforço, no trecho entre o conservador e o intenso.
    """
    reducao = reducao_saturada(glicose, glicose_manter)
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


def preparar_contexto(serie_6_dias, bio=None, preferencias=None, modelo=None, modo="quantidades",
                      usar_plausibilidade=True, n_objetivos=None):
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
    plaus = getattr(modelo, "plausibilidade_", None) if usar_plausibilidade else None
    ctx = Contexto(modelo, h, base, padrao, confiavel, dominio, plaus,
                   plaus.limite_pessoal() if plaus is not None else np.inf,
                   membros0[:, 0], base + principal0[0], n_objetivos or C.N_OBJETIVOS_NSGA,
                   np.zeros(len(C.GENES)))
    return ctx, serie, comum


def recomendar(serie_6_dias: pd.DataFrame, bio: dict | None = None, preferencias: dict | None = None,
               modelo=None, semente: int = C.SEMENTE, modo: str = "quantidades",
               geracoes: int | None = None, populacao: int | None = None, cruzamento: str | None = None,
               ao_gerar=None, usar_plausibilidade: bool = True, n_objetivos: int | None = None) -> Recomendacao:
    preferencias = preferencias or {}
    geracoes = geracoes or C.GERACOES_NSGA
    populacao = populacao or C.POPULACAO_NSGA
    if modo not in {"quantidades", "cardapio"}:
        raise ValueError("modo deve ser 'quantidades' ou 'cardapio'")
    if modelo is None:
        modelo = carregar_modelo()

    prep = preparar_contexto(serie_6_dias, bio, preferencias, modelo, modo, usar_plausibilidade, n_objetivos)
    if isinstance(prep, Recomendacao):
        return prep
    ctx, serie, comum = prep
    h, padrao, confiavel, dominio, avisos = ctx.h, ctx.padrao, ctx.confiavel, ctx.dominio, comum["avisos"]
    card = None
    if modo == "cardapio":
        card = montar_cardapio(serie, padrao, confiavel)
        if card is None:
            return _abster("sem refeições completas em D1–D6 para montar um cardápio.", **comum)
        ctx = contexto_cardapio(ctx, card)
        comum["cardapio_tipico"] = card.descrever_tipico()
        comum["diferenca_tipico"] = dict(card.info_tipico)
        if abs(card.info_tipico["energia"]) > C.DESVIO_ENERGIA:
            avisos.append(f"Seu cardápio típico difere {100 * card.info_tipico['energia']:+.0f}% do seu dia médio "
                          "em energia.")
        if card.info_tipico["refeicoes_extras"]:
            avisos.append(f"O cardápio típico tem {len(card.vagas)} vagas por dia e não inclui as refeições extras "
                          f"(mediana de {card.info_tipico['refeicoes_dia']:.0f} refeições por dia em D1–D6).")
    comum["referencia"] = (_tabela_plano(padrao, ctx.x_manter) if card is None else
                           pd.DataFrame(card.totais(card.tipica[None])[0], index=[f"D{d}" for d in C.FUTURO],
                                        columns=C.MEDIDAS))

    if ctx.glicose_manter <= C.PISO_GLICOSE:
        return Recomendacao(status="manter", motivo=MENSAGEM_PISO, previsoes=avaliar_cenarios(ctx, {})[0],
                            contexto=ctx, **comum)

    if modo == "quantidades":
        res, X = nsga_quantidades(ctx, semente, populacao, geracoes,
                                  cruzamento or C.CRUZAMENTO_QUANTIDADES, ao_gerar)
    else:
        res, X = nsga_cardapio(ctx, card, preferencias, semente, populacao, geracoes,
                               cruzamento or "dia", ao_gerar)
        if preferencias.get("liberar_limite_gene"):
            avisos.append("Limite por gene liberado: o cardápio pode mudar uma medida mais que "
                          f"±{100 * C.DESVIO_MAXIMO:.0f}% e o modelo passa a extrapolar além do que foi validado.")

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
        rank_p, _ = nsga2.ordenar_nao_dominados(Fp[:, :ctx.n_objetivos], vp)
        frente = frente[rank_p == 0]
        _, unicos = np.unique(np.round(ctx.avaliar(X[frente])[0][:, :ctx.n_objetivos], 6), axis=0,
                              return_index=True)
        frente = frente[np.sort(unicos)]
    _, _, glic_frente = ctx.avaliar(X[frente]) if len(frente) else (None, None, np.array([]))
    parada = {"geracoes": int(res.historico["geracao"].iloc[-1]), "avaliacoes": res.avaliacoes,
              "n_frente": len(frente)}
    if not len(frente):
        return _abster("nenhum plano viável (restrições de energia, repetição, limite por gene ou plausibilidade).",
                       historico=res.historico, parada=parada, contexto=ctx, **comum)
    F_frente = ctx.avaliar(X[frente])[0]          # objetivos já com o polimento aplicado
    if card is not None:
        F_frente[:, 1] = card.esforco(res.populacao[frente], confiavel.to_numpy())
    fronteira = pd.DataFrame({"glicose_d9_prevista": glic_frente,
                              "reducao_prevista": reducao_saturada(glic_frente, ctx.glicose_manter),
                              "esforco": F_frente[:, 1], "incerteza": F_frente[:, 2], "plano": ""})
    escolhidos = escolher_planos(F_frente, glic_frente, ctx.glicose_manter)
    if not escolhidos:
        return Recomendacao(status="manter", motivo="nenhum plano da frente reduz a glicose prevista.",
                            fronteira=fronteira, historico=res.historico, parada=parada, contexto=ctx, **comum)

    cenarios, planos, cardapios, explicacoes, shapley, restricoes, esforcos = {}, {}, {}, {}, {}, {}, {}
    livre = dominio["livre"] if dominio else confiavel.to_numpy()
    travar = set(preferencias.get("travar", []))
    for nome, i in escolhidos.items():
        fronteira.loc[i, "plano"] = (fronteira.loc[i, "plano"] + " " + nome).strip()
        x = X[frente[i]]
        compensa = compensacoes.get(frente[i], np.zeros((N_DIAS, N_MED), dtype=bool))
        if modo == "quantidades":
            planos[nome] = _tabela_plano(padrao, x)
            restricoes[nome] = E.restricoes_quantidades(x, dominio, ctx.plaus, ctx.limite_plaus, travar, confiavel)
        else:
            crom = res.populacao[frente[i]]
            planos[nome] = pd.DataFrame(card.totais(crom[None])[0], index=[f"D{d}" for d in C.FUTURO],
                                        columns=C.MEDIDAS)
            cardapios[nome] = card.descrever(crom)
            restricoes[nome] = E.restricoes_cardapio(x, card, crom, preferencias.get("desvio_energia", C.DESVIO_ENERGIA),
                                                     limites_cardapio(preferencias), ctx.plaus, ctx.limite_plaus,
                                                     ctx.x_manter, energia_tipica(card))
        cenarios[nome] = x
        esforcos[nome] = float(F_frente[i, 1])
        shapley[nome] = {"medida": E.shapley_grupos(modelo, h, x, E.grupos_por_medida(), ctx.x_manter),
                         "dia": E.shapley_grupos(modelo, h, x, E.grupos_por_dia(), ctx.x_manter)}
        rel = mudanca_relativa(x, ctx.x_manter)                  # mudança relativa a "manter"
        explicacoes[nome] = E.frases(rel, shapley[nome]["medida"], shapley[nome]["dia"],
                                     restricoes[nome], compensa, livre,
                                     referencia="cardápio típico" if card is not None else "padrão")

    previsoes, reducoes = avaliar_cenarios(ctx, cenarios, esforcos)
    if card is not None:
        avisos.append(f"Cardápio com {len(card.opcoes)} refeições registradas em D1–D6 e "
                      f"{len(card.vagas)} vagas por dia ({', '.join(NOMES_TIPO.get(v, v) for v in card.vagas)}).")
    return Recomendacao(status="plano", planos=planos, cardapios=cardapios, previsoes=previsoes,
                        reducoes=reducoes, explicacoes=explicacoes, fronteira=fronteira,
                        historico=res.historico, parada=parada, desvios=cenarios, shapley=shapley,
                        restricoes=restricoes, contexto=ctx, **comum)


MENSAGEM_PISO = (f"glicose prevista já abaixo do piso de {C.PISO_GLICOSE:.0f} mg/dL: nenhuma mudança sugerida")


def avaliar_cenarios(ctx, cenarios, esforcos=None):
    """Glicose de D9 prevista (intervalo de previsão de 80%: resíduos do LOO externo + dispersão entre membros)
    para "Manter hábito" + cenários, e a redução de cada cenário com a faixa de 80% da redução: quantis
    10–90% da diferença manter − cenário entre os membros do bootstrap (incerteza do ajuste, pareada).
    esforcos: esforço já calculado por cenário (cardápio); senão, média dos |desvios| em relação a manter."""
    nomes = ["Manter hábito"] + list(cenarios)
    x0 = np.zeros(len(C.GENES)) if ctx.x_manter is None else ctx.x_manter
    xs = np.vstack([x0[None]] + [np.asarray(v, dtype=float).reshape(1, -1) for v in cenarios.values()])
    principal, membros = ctx.modelo.prever_membros(ctx.h, xs)
    glicose = ctx.base + principal
    dp = membros.std(axis=0)
    lo, hi = faixa_incerteza(ctx.modelo, glicose, dp)
    previsoes = pd.DataFrame({"glicose_d9_prevista": glicose, "faixa_inf_80": lo,
                              "faixa_sup_80": hi, "dp_entre_modelos": dp}, index=nomes)
    dif = membros[:, [0]] - membros[:, 1:]
    reducoes = pd.DataFrame({
        "reducao_prevista": principal[0] - principal[1:],
        "faixa_inf_80": np.quantile(dif, 0.10, axis=0), "faixa_sup_80": np.quantile(dif, 0.90, axis=0),
        "esforco": [esforcos[n] for n in nomes[1:]] if esforcos else np.abs(xs[1:] - x0).mean(axis=1),
        "incerteza": dif.std(axis=0),
    }, index=nomes[1:])
    return previsoes, reducoes
