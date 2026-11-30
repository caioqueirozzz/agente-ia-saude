"""NSGA-II implementado à mão (Deb et al., 2002): ordenação por não dominância, distância de
aglomeração e torneio por (rank, aglomeração). Restrições por dominância restrita: viável vence
inviável; entre inviáveis vence a menor violação.

Convenção: todos os objetivos são minimizados. `avaliar(pop) -> (F (n, m), violacao (n,))`.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .ag import diversidade


def matriz_dominancia(F, viol):
    """dom[i, j] = True se i domina j (com restrições)."""
    menor_igual = (F[:, None, :] <= F[None, :, :]).all(-1)
    menor = (F[:, None, :] < F[None, :, :]).any(-1)
    pareto = menor_igual & menor
    vi, vj = (viol <= 0)[:, None], (viol <= 0)[None, :]
    inviaveis = viol[:, None] < viol[None, :]
    return np.where(vi & vj, pareto, np.where(vi & ~vj, True, np.where(~vi & ~vj, inviaveis, False)))


def ordenar_nao_dominados(F, viol):
    """Devolve (rank por indivíduo, lista de frentes). Rank 0 = primeira frente."""
    dom = matriz_dominancia(F, viol)
    dominado_por = dom.sum(axis=0)
    rank = np.full(len(F), -1)
    frentes, atual, r = [], np.flatnonzero(dominado_por == 0), 0
    while len(atual):
        rank[atual] = r
        frentes.append(atual)
        dominado_por = dominado_por - dom[atual].sum(axis=0)
        dominado_por[rank >= 0] = -1
        atual = np.flatnonzero(dominado_por == 0)
        r += 1
    return rank, frentes


def distancia_aglomeracao(F):
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        ordem = np.argsort(F[:, k], kind="stable")
        faixa = F[ordem[-1], k] - F[ordem[0], k]
        d[ordem[[0, -1]]] = np.inf
        if faixa > 0:
            d[ordem[1:-1]] += (F[ordem[2:], k] - F[ordem[:-2], k]) / faixa
    return d


def aglomeracao_por_frente(F, frentes):
    crowd = np.zeros(len(F))
    for f in frentes:
        crowd[f] = distancia_aglomeracao(F[f])
    return crowd


def torneio_rank(rank, crowd, n, rng):
    """Torneio binário: vence o de menor rank; empate, o de maior distância de aglomeração."""
    a, b = rng.integers(len(rank), size=(2, n))
    melhor_a = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] >= crowd[b]))
    return np.where(melhor_a, a, b)


def hipervolume_2d(F2, ref):
    """Área dominada pelos pontos (minimização) até o ponto de referência."""
    P = F2[(F2 < ref).all(axis=1)]
    if not len(P):
        return 0.0
    P = P[np.argsort(P[:, 0])]
    area, melhor_y = 0.0, ref[1]
    for x, y in P:
        if y < melhor_y:
            area += (ref[0] - x) * (melhor_y - y)
            melhor_y = y
    return float(area)


def joelho(F2):
    """Índice do ponto de joelho: maior distância à reta entre os extremos (objetivos normalizados)."""
    if len(F2) <= 2:
        return int(np.argmin(F2[:, 0]))
    lo, hi = F2.min(axis=0), F2.max(axis=0)
    Z = (F2 - lo) / np.where(hi > lo, hi - lo, 1)
    a, b = Z[np.argmin(Z[:, 0])], Z[np.argmin(Z[:, 1])]
    v = b - a
    if not np.any(v):
        return int(np.argmin(F2[:, 0]))
    dist = np.abs(v[0] * (Z[:, 1] - a[1]) - v[1] * (Z[:, 0] - a[0])) / np.linalg.norm(v)
    return int(np.argmax(dist))


@dataclass
class ResultadoNSGA:
    populacao: np.ndarray
    F: np.ndarray
    violacao: np.ndarray
    rank: np.ndarray
    historico: pd.DataFrame
    avaliacoes: int

    def frente(self):
        """Índices da primeira frente viável (sem duplicatas de objetivos)."""
        ok = np.flatnonzero((self.rank == 0) & (self.violacao <= 0))
        _, unicos = np.unique(np.round(self.F[ok], 6), axis=0, return_index=True)
        return ok[np.sort(unicos)]


def evoluir(avaliar, inicial, gerar_filhos, geracoes, rng, ao_gerar=None):
    """Laço do NSGA-II. gerar_filhos(pop, rank, crowd, geracao, rng) -> filhos (mesmo tamanho de pop)."""
    pop = inicial.copy()
    F, viol = avaliar(pop)
    n = len(pop)
    avaliacoes = n
    rank, frentes = ordenar_nao_dominados(F, viol)
    crowd = aglomeracao_por_frente(F, frentes)
    linhas = []

    def registrar(g):
        viaveis = viol <= 0
        f0 = (rank == 0) & viaveis
        linhas.append({"geracao": g, "avaliacoes": avaliacoes,
                       "melhor_f1": F[viaveis, 0].min() if viaveis.any() else np.nan,
                       "medio_f1": F[viaveis, 0].mean() if viaveis.any() else np.nan,
                       "n_frente": int(f0.sum()), "taxa_viaveis": float(viaveis.mean()),
                       "diversidade": diversidade(pop)})
        if ao_gerar is not None:
            ao_gerar(linhas[-1], pop, F, viol, rank)

    registrar(0)
    for g in range(1, geracoes + 1):
        Q = gerar_filhos(pop, rank, crowd, g, rng)
        FQ, vQ = avaliar(Q)
        avaliacoes += len(Q)
        R, FR, vR = np.concatenate([pop, Q]), np.concatenate([F, FQ]), np.concatenate([viol, vQ])
        rR, frentes = ordenar_nao_dominados(FR, vR)
        escolhidos = []
        for f in frentes:
            if len(escolhidos) + len(f) <= n:
                escolhidos.extend(f)
            else:
                c = distancia_aglomeracao(FR[f])
                escolhidos.extend(f[np.argsort(-c, kind="stable")[:n - len(escolhidos)]])
                break
        escolhidos = np.array(escolhidos)
        pop, F, viol = R[escolhidos], FR[escolhidos], vR[escolhidos]
        rank, frentes = ordenar_nao_dominados(F, viol)
        crowd = aglomeracao_por_frente(F, frentes)
        registrar(g)
    return ResultadoNSGA(pop, F, viol, rank, pd.DataFrame(linhas), avaliacoes)
