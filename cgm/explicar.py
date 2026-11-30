"""Fase 4: por que este plano?

Três peças, todas calculadas a partir do modelo e do plano, sem olhar D7–D9 observados:

1. Contribuição de cada grupo de genes por Shapley exato. Os jogadores são grupos (as 5 medidas, ou os
   3 dias). v(S) é a mudança na glicose prevista quando só os genes de S saem do padrão. Com 5 grupos
   são 2^5 = 32 previsões num lote só. No modelo linear (aditivo) o Shapley coincide com mudar uma
   medida de cada vez; no ensemble de MLPs, não.
2. Restrições ativas: o que segurou o plano (limite de mudança por gene, faixa observada no treino,
   energia diária, repetição de refeição, plausibilidade de Mahalanobis, preferências).
3. Frases curtas, por regra, sempre com "prevista pelo modelo".
"""
import itertools
import re
from math import factorial

import numpy as np
import pandas as pd

from . import config as C

N_DIAS, N_MED = len(C.FUTURO), len(C.MEDIDAS)
TOL_LIMITE = 1e-3          # gene contínuo "no limite" se estiver a menos disso da borda
MARGEM_CARDAPIO = 0.01     # no cardápio (discreto): a menos de 1 ponto percentual do limite
MARGEM_PLAUS = 0.98        # Mahalanobis ativa a partir de 98% do limite


def nome_medida(m):
    return C.ROTULOS[m].split(" (")[0]


def grupos_por_medida():
    return {m: np.arange(len(C.GENES)) % N_MED == j for j, m in enumerate(C.MEDIDAS)}


def grupos_por_dia():
    return {f"D{d}": np.arange(len(C.GENES)) // N_MED == i for i, d in enumerate(C.FUTURO)}


def shapley_grupos(modelo, h, x, grupos, base=None):
    """Shapley exato por grupo de genes. Fora da coalizão, os genes ficam em `base` (padrão: zeros =
    padrão D1–D6; no cardápio, o cardápio típico). Soma = glicose prevista com o plano − com `base`."""
    nomes = list(grupos)
    k = len(nomes)
    coalizoes = np.array(list(itertools.product([False, True], repeat=k)))      # (2^k, k)
    G = np.array([grupos[n] for n in nomes])                                    # (k, 15)
    usa = (coalizoes.astype(int) @ G.astype(int)) > 0                            # (2^k, 15)
    b = np.zeros(len(C.GENES)) if base is None else np.asarray(base, dtype=float)
    X = np.where(usa, np.asarray(x, dtype=float).reshape(1, -1), b.reshape(1, -1))
    v = modelo.prever_delta(h, X)[0]
    v = v - v[0]                                                                 # coalizão vazia = hábito
    pos = {tuple(c): i for i, c in enumerate(coalizoes)}
    phi = np.zeros(k)
    for i in range(k):
        for c in coalizoes[~coalizoes[:, i]]:
            s = int(c.sum())
            peso = factorial(s) * factorial(k - s - 1) / factorial(k)
            com = c.copy()
            com[i] = True
            phi[i] += peso * (v[pos[tuple(com)]] - v[pos[tuple(c)]])
    return pd.Series(phi, index=nomes)


def virgula(texto):
    """Decimal com vírgula nas frases (3.5 → 3,5)."""
    return re.sub(r"(\d)\.(\d)", r"\1,\2", texto)


def _linha(tipo, dia, medida, valor, limite, texto):
    return {"restricao": tipo, "dia": dia, "medida": medida, "valor": valor, "limite": limite,
            "texto": virgula(texto)}


def _plausibilidade(x, plaus, limite):
    linhas = []
    if plaus is None or not np.isfinite(limite):
        return linhas
    dist = plaus.distancia(np.asarray(x)[None])[0]
    for d, v in zip(C.FUTURO, dist):
        if v >= MARGEM_PLAUS * limite:
            linhas.append(_linha("plausibilidade", f"D{d}", "", v, limite,
                                 f"D{d}: a combinação de mudanças está no limite de plausibilidade "
                                 f"(distância de Mahalanobis {v:.2f}; limite {limite:.2f})."))
    return linhas


def restricoes_quantidades(x, dominio, plaus=None, limite_plaus=np.inf, travar=(), confiavel=None):
    """Restrições ativas de um plano do modo quantidades (DataFrame, uma linha por restrição)."""
    x3 = np.asarray(x).reshape(N_DIAS, N_MED)
    lo, hi = dominio["lo"].reshape(N_DIAS, N_MED), dominio["hi"].reshape(N_DIAS, N_MED)
    origem_lo = np.asarray(dominio.get("origem_lo", ["mudanca"] * len(C.GENES))).reshape(N_DIAS, N_MED)
    origem_hi = np.asarray(dominio.get("origem_hi", ["mudanca"] * len(C.GENES))).reshape(N_DIAS, N_MED)
    linhas = []
    for j, m in enumerate(C.MEDIDAS):
        if m in travar:
            linhas.append(_linha("preferencia", "D7–D9", m, 0.0, 0.0, f"{nome_medida(m)} travada por preferência."))
            continue
        if confiavel is not None and not confiavel[m]:
            linhas.append(_linha("poucos_dias", "D7–D9", m, 0.0, 0.0,
                                 f"{nome_medida(m)} fixa no padrão: poucos dias válidos em D1–D6."))
            continue
        for d in range(N_DIAS):
            v = x3[d, j]
            if abs(v) < 0.005:
                continue
            for borda, origem, cond in ((lo[d, j], origem_lo[d, j], v <= lo[d, j] + TOL_LIMITE),
                                        (hi[d, j], origem_hi[d, j], v >= hi[d, j] - TOL_LIMITE)):
                if not cond:
                    continue
                if origem == "treino":
                    texto = (f"{nome_medida(m)} em D{C.FUTURO[d]} parou em {100 * borda:+.0f}%: é a borda da faixa "
                             f"observada no treino (P5–P95); além disso o modelo estaria extrapolando.")
                else:
                    texto = (f"{nome_medida(m)} em D{C.FUTURO[d]} parou em {100 * borda:+.0f}%: "
                             f"limite de mudança por gene.")
                linhas.append(_linha("faixa_treino" if origem == "treino" else "limite_gene",
                                     f"D{C.FUTURO[d]}", m, v, borda, texto))
    pesos = dominio["pesos"]
    e_total = pesos.sum()                       # kcal do padrão (pesos = 4/4/9 × padrão)
    for d in range(N_DIAS):
        e = x3[d] @ pesos
        for borda in (dominio["e_lo"], dominio["e_hi"]):
            if borda != 0 and abs(e - borda) <= TOL_LIMITE * max(abs(borda), 1):
                linhas.append(_linha("energia", f"D{C.FUTURO[d]}", "", e / e_total, borda / e_total,
                                     f"D{C.FUTURO[d]}: energia no limite de {100 * borda / e_total:+.0f}% do padrão."))
    linhas += _plausibilidade(x, plaus, limite_plaus)
    return pd.DataFrame(linhas, columns=["restricao", "dia", "medida", "valor", "limite", "texto"])


def restricoes_cardapio(x, card, cromossomo, desvio_energia, limites_gene, plaus=None, limite_plaus=np.inf,
                        x_manter=None, e0=None):
    """Restrições ativas de um cardápio, em relação ao cardápio típico (mudanca_relativa). Como as escolhas
    são discretas, "ativa" = a menos de 1 p.p. do limite."""
    from .cardapio import NOMES_TIPO, REPETICAO_MAXIMA
    x_manter = np.zeros(len(C.GENES)) if x_manter is None else x_manter
    from .cardapio import mudanca_relativa
    x3 = mudanca_relativa(x, x_manter).reshape(N_DIAS, N_MED)
    linhas = []
    e0 = np.nan_to_num(card.padrao) @ C.PESOS_ENERGIA if e0 is None else e0
    energia = card.totais(np.asarray(cromossomo)[None])[0] @ C.PESOS_ENERGIA / e0 - 1
    for d, e in zip(C.FUTURO, energia):
        if abs(e) >= desvio_energia - MARGEM_CARDAPIO:
            linhas.append(_linha("energia", f"D{d}", "", e, np.sign(e) * desvio_energia,
                                 f"D{d}: energia em {100 * e:+.0f}% do cardápio típico "
                                 f"(limite ±{100 * desvio_energia:.0f}%)."))
    for m, lim in limites_gene.items():
        j = C.MEDIDAS.index(m)
        for d in range(N_DIAS):
            if np.isfinite(lim) and lim > 0 and abs(x3[d, j]) >= lim - MARGEM_CARDAPIO:
                linhas.append(_linha("limite_gene", f"D{C.FUTURO[d]}", m, x3[d, j], np.sign(x3[d, j]) * lim,
                                     f"{nome_medida(m)} em D{C.FUTURO[d]}: {100 * x3[d, j]:+.0f}% "
                                     f"(limite ±{100 * lim:.0f}% por gene)."))
    ids = card.escolhas(np.asarray(cromossomo)[None])[0]
    troca = card.trocadas(np.asarray(cromossomo)[None])[0].reshape(N_DIAS, -1)[:, :len(card.vagas)]
    ids = ids[troca]
    uso = pd.Series(ids[ids >= 0]).value_counts()
    for i, vezes in uso[uso >= REPETICAO_MAXIMA].items():
        o = card.opcoes.loc[i]
        linhas.append(_linha("repeticao", "D7–D9", "", int(vezes), REPETICAO_MAXIMA,
                             f"O {NOMES_TIPO.get(o.tipo, o.tipo)} do D{o.dia_estudo} já aparece {int(vezes)} vezes "
                             f"(máximo {REPETICAO_MAXIMA})."))
    linhas += _plausibilidade(x, plaus, limite_plaus)
    return pd.DataFrame(linhas, columns=["restricao", "dia", "medida", "valor", "limite", "texto"])


def _juntar(itens):
    itens = list(itens)
    return itens[0] if len(itens) == 1 else ", ".join(itens[:-1]) + " e " + itens[-1]


MUDANCA_MINIMA = 0.05     # mudanças menores que 5% não entram na lista (ficam na tabela de totais)


def frases(x, por_medida, por_dia, restricoes, compensa=None, livre=None, referencia="padrão"):
    """Frases curtas, por regra. x: mudança relativa em relação a "manter" (padrão ou cardápio típico). por_medida/por_dia: Shapley (mg/dL; negativo = reduz a glicose prevista)."""
    x3 = np.asarray(x).reshape(N_DIAS, N_MED)
    compensa = np.zeros((N_DIAS, N_MED), dtype=bool) if compensa is None else compensa
    livre = np.ones(N_MED, dtype=bool) if livre is None else np.asarray(livre)
    total = float(por_medida.sum())
    saida = []
    if total < -0.05:
        principal = por_medida.idxmin()
        saida.append(f"Redução prevista pelo modelo: {-total:.1f} mg/dL na média de D9. "
                     f"{nome_medida(principal)} responde por {-por_medida[principal]:.1f} mg/dL "
                     f"(Shapley por grupo).")
        for m, v in por_medida.items():
            if m != principal and v < -0.05:
                saida.append(f"{nome_medida(m)} reduz mais {-v:.1f} mg/dL da glicose prevista.")
            elif v > 0.05:
                saida.append(f"{nome_medida(m)} sobe a glicose prevista em {v:.1f} mg/dL; "
                             f"a mudança fica no plano por causa das restrições de energia.")
        dias = por_dia[por_dia < -0.05]
        if len(dias) >= 2:
            saida.append("Por dia: " + ", ".join(f"{d} {v:+.1f}" for d, v in por_dia.items()) + " mg/dL.")
            if por_dia.get("D7", 0) < 2 * por_dia.get("D9", 0) - 0.05:
                saida.append("O modelo dá mais peso a D7 que a D9. Isso reflete inércia de comportamento nos dados "
                             "(quem come menos em D7 tende a comer menos em D8), não um efeito fisiológico.")
    # Mudanças por medida (compensações de energia juntas numa frase só)
    for j, m in enumerate(C.MEDIDAS):
        if not livre[j]:
            continue
        mud = [(C.FUTURO[d], x3[d, j]) for d in range(N_DIAS)
               if abs(x3[d, j]) >= MUDANCA_MINIMA and not compensa[d, j]]
        if mud:
            sufixo = "" if referencia == "padrão" else f" em relação ao {referencia}"
            saida.append(f"{nome_medida(m)}{sufixo}: " + ", ".join(f"D{d} {100 * v:+.0f}%" for d, v in mud) + ".")
        comp = [(C.FUTURO[d], x3[d, j]) for d in range(N_DIAS) if compensa[d, j]]
        if comp:
            saida.append(f"{nome_medida(m)} {_juntar(f'{100 * v:+.0f}% em D{d}' for d, v in comp)}, "
                         f"só para manter a energia do dia dentro de ±{100 * C.DESVIO_ENERGIA:.0f}%.")
    if restricoes is not None and len(restricoes):
        for tipo, grupo in restricoes.groupby("restricao", sort=False):
            if tipo in {"preferencia", "poucos_dias"}:
                saida += list(grupo["texto"])
            elif len(grupo) <= 2:
                saida += list(grupo["texto"])
            else:
                rot = {"limite_gene": "limite de mudança por gene", "faixa_treino": "borda da faixa do treino",
                       "energia": "limite de energia", "repeticao": "limite de repetição",
                       "plausibilidade": "limite de plausibilidade"}.get(tipo, tipo)
                saida.append(f"{len(grupo)} genes ou dias estão no {rot}: o plano poderia ir mais longe sem ele.")
    return [virgula(f) for f in saida]
