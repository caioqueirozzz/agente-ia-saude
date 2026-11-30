"""Operadores genéticos e laço evolutivo, escritos à mão com NumPy (como nos slides).

Convenção: minimização. `pop` é uma matriz (indivíduos, genes); `custos` é um vetor.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- seleção

def selecao_elitista(custos, k):
    return np.argsort(custos, kind="stable")[:k]


def selecao_torneio(custos, n, k, rng):
    competidores = rng.integers(len(custos), size=(n, k))
    return competidores[np.arange(n), custos[competidores].argmin(axis=1)]


def selecao_roleta(custos, n, rng):
    """Roleta para minimização: aptidão = pior custo − custo (+ ε para todos terem chance)."""
    aptidao = custos.max() - custos + 1e-9
    return rng.choice(len(custos), size=n, p=aptidao / aptidao.sum())

# ---------------------------------------------------------------- cruzamento

def cruzamento_aritmetico(pai, mae, rng):
    peso = rng.random(size=(len(pai), 1))
    return peso * pai + (1 - peso) * mae


def cruzamento_uniforme(pai, mae, rng, p=0.5):
    return np.where(rng.random(size=pai.shape) < p, pai, mae)


def cruzamento_um_ponto(pai, mae, rng):
    corte = rng.integers(1, pai.shape[1], size=(len(pai), 1))
    return np.where(np.arange(pai.shape[1]) < corte, pai, mae)


def cruzamento_dois_pontos(pai, mae, rng):
    a, b = np.sort(rng.integers(1, pai.shape[1], size=(2, len(pai), 1)), axis=0)
    j = np.arange(pai.shape[1])
    return np.where((j >= a) & (j < b), mae, pai)


def cruzamento_blocos(pai, mae, rng, tamanho_bloco):
    """Troca blocos inteiros (um dia = um bloco), preservando a coerência de cada dia."""
    n_blocos = pai.shape[1] // tamanho_bloco
    de_pai = rng.random(size=(len(pai), n_blocos)) < 0.5
    return np.where(np.repeat(de_pai, tamanho_bloco, axis=1), pai, mae)

# ---------------------------------------------------------------- mutação

def mutacao_gaussiana(x, taxa, escala, rng):
    mutar = rng.random(size=x.shape) < taxa
    return x + rng.normal(size=x.shape) * escala * mutar


def mutacao_nao_uniforme(x, lo, hi, taxa, geracao, total, rng, b=2.0):
    """Michalewicz: o passo encolhe com as gerações (exploração → refinamento)."""
    mutar = rng.random(size=x.shape) < taxa
    fator = 1 - rng.random(size=x.shape) ** ((1 - geracao / total) ** b)
    para_cima = rng.random(size=x.shape) < 0.5
    passo = np.where(para_cima, (hi - x) * fator, -(x - lo) * fator)
    return x + passo * mutar


def mutacao_uniforme(x, lo, hi, taxa, rng):
    mutar = rng.random(size=x.shape) < taxa
    return np.where(mutar, rng.uniform(lo, hi, size=x.shape), x)


def mutacao_bitflip(bits, taxa, rng):
    return np.where(rng.random(size=bits.shape) < taxa, 1 - bits, bits)


def mutacao_swap(x, taxa, rng):
    """Troca dois genes de lugar em cada indivíduo sorteado."""
    x = x.copy()
    for i in np.flatnonzero(rng.random(len(x)) < taxa):
        a, b = rng.choice(x.shape[1], size=2, replace=False)
        x[i, [a, b]] = x[i, [b, a]]
    return x

# ---------------------------------------------------------------- utilidades

def diversidade(pop):
    """Distância euclidiana média entre pares de cromossomos."""
    if len(pop) < 2:
        return 0.0
    d = np.sqrt(((pop[:, None, :] - pop[None, :, :]) ** 2).sum(-1))
    return float(d[np.triu_indices(len(pop), 1)].mean())


def reparar(x, lo, hi, pesos, e_lo, e_hi):
    """Corta cada gene em [lo, hi] e depois corrige a energia de cada dia.

    x: (n, dias·medidas) em desvio relativo; lo, hi: (dias·medidas,).
    pesos: (medidas,) kcal por unidade de desvio; e_lo, e_hi: faixa de energia em desvio (kcal).
    A correção move, de forma proporcional, os genes com energia em direção ao limite que
    resolve o excesso. Genes travados têm lo = hi e não se movem.
    """
    n_med = len(pesos)
    x = np.clip(x, lo, hi).reshape(len(x), -1, n_med)
    lo3, hi3 = lo.reshape(-1, n_med), hi.reshape(-1, n_med)
    energia = x @ pesos
    subir, descer = energia < e_lo, energia > e_hi
    alvo = np.where(subir, e_lo, np.where(descer, e_hi, energia))
    extremo = np.where(subir[..., None], hi3, lo3)
    distancia = extremo @ pesos - energia
    fracao = np.divide(alvo - energia, distancia, out=np.zeros_like(energia),
                       where=(subir | descer) & (distancia != 0))
    x = x + fracao[..., None] * (extremo - x) * (pesos != 0)
    return x.reshape(len(x), -1)


def dentro_do_dominio(x, lo, hi, pesos, e_lo, e_hi, tol=1e-8):
    e = x.reshape(len(x), -1, len(pesos)) @ pesos
    return ((x >= lo - tol) & (x <= hi + tol)).all(axis=1) & \
        ((e >= e_lo - tol) & (e <= e_hi + tol)).all(axis=1)

# ---------------------------------------------------------------- laço

@dataclass
class ResultadoAG:
    melhor: np.ndarray
    melhor_custo: float
    historico: pd.DataFrame      # geração, avaliações, melhor, médio, diversidade
    avaliacoes: int
    populacao: np.ndarray | None
    custos: np.ndarray | None
    geracoes: int = 0            # gerações efetivamente rodadas
    motivo_parada: str = ""


def evoluir(avaliar, inicial, gerar_filhos, geracoes, elites, rng, ao_gerar=None,
            paciencia=None, tolerancia=0.01):
    """Laço geracional com elitismo e critério de parada.

    avaliar(pop) -> custos; gerar_filhos(pop, custos, geracao, rng) -> filhos (len(pop) − elites).
    Para em `geracoes` (máximo) ou, se `paciencia` for dado, depois de `paciencia` gerações seguidas
    sem melhora maior que `tolerancia` no melhor custo. Os elites passam sem reavaliação, então o
    melhor custo nunca piora.
    """
    pop = inicial.copy()
    custos = np.asarray(avaliar(pop), dtype=float)
    avaliacoes = len(pop)
    linhas = []

    def registrar(g):
        linhas.append({"geracao": g, "avaliacoes": avaliacoes, "melhor": custos.min(),
                       "medio": custos.mean(), "diversidade": diversidade(pop)})
        if ao_gerar is not None:
            ao_gerar(linhas[-1], pop, custos)

    registrar(0)
    referencia, sem_melhora, motivo, g = custos.min(), 0, "máximo de gerações", 0
    for g in range(1, geracoes + 1):
        filhos = gerar_filhos(pop, custos, g, rng)
        custo_f = np.asarray(avaliar(filhos), dtype=float)
        avaliacoes += len(filhos)
        e = selecao_elitista(custos, elites)
        pop = np.concatenate([pop[e], filhos])
        custos = np.r_[custos[e], custo_f]
        registrar(g)
        if custos.min() < referencia - tolerancia:
            referencia, sem_melhora = custos.min(), 0
        else:
            sem_melhora += 1
        if paciencia is not None and sem_melhora >= paciencia:
            motivo = f"{paciencia} gerações sem melhora > {tolerancia}"
            break
    i = custos.argmin()
    return ResultadoAG(pop[i].copy(), float(custos[i]), pd.DataFrame(linhas), avaliacoes, pop, custos,
                       geracoes=g, motivo_parada=motivo)


def busca_aleatoria(avaliar, inicial, sortear, orcamento, n_por_lote, rng):
    """Busca aleatória com o mesmo número total de avaliações (`orcamento`) que o AG gastou."""
    custos = np.asarray(avaliar(inicial), dtype=float)
    i = custos.argmin()
    melhor, melhor_custo = inicial[i].copy(), custos[i]
    avaliacoes, linhas = len(inicial), [{"geracao": 0, "avaliacoes": len(inicial), "melhor": melhor_custo}]
    g = 0
    while avaliacoes < orcamento:
        g += 1
        lote = sortear(min(n_por_lote, orcamento - avaliacoes), rng)
        c = np.asarray(avaliar(lote), dtype=float)
        avaliacoes += len(lote)
        if c.min() < melhor_custo:
            melhor, melhor_custo = lote[c.argmin()].copy(), c.min()
        linhas.append({"geracao": g, "avaliacoes": avaliacoes, "melhor": melhor_custo})
    return ResultadoAG(melhor, float(melhor_custo), pd.DataFrame(linhas), avaliacoes, None, None,
                       geracoes=g, motivo_parada="orçamento do AG esgotado")
