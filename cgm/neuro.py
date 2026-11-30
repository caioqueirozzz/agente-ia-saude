"""Neuroevolução: um AG escolhe os atributos e a arquitetura de uma MLP (slide "Para pensar no futuro").

Cromossomo misto (vetor de 11 números):
  [0..6]  bits dos grupos de atributos: histórico básico, histórico glicêmico novo, proteínas,
          gorduras, fibras, Fitbit, bio (HbA1c, IMC, idade). Carboidratos D7–D9 ficam sempre ligados:
          sem algum gene comportamental não haveria o que recomendar.
  [7]     neurônios por camada oculta, 2–16
  [8]     camadas ocultas, 1–2
  [9]     log10 do alpha (L2), −4 a 1
  [10]    bit da ativação (0 = relu, 1 = tanh)
Não há gene de taxa de aprendizado: o solver lbfgs (rápido para n pequeno) não usa taxa.

Fitness (minimizar): MAE de validação cruzada 5-fold DENTRO do treino + LAMBDA × nº de parâmetros.
Os genes entram como desvio relativo ao padrão pessoal, como no recomendador. O alvo é o delta
em relação à persistência (D9 − média D1–D6).
"""
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import ag
from . import config as C
from .modelos import desvios_observados

BIO = ["hba1c", "bmi", "age"]
GRUPOS = ["hist_basico", "hist_glicemico", "proteinas", "gorduras", "fibras", "fitbit", "bio"]
ROTULOS_GRUPOS = dict(zip(GRUPOS, ["Histórico básico", "Histórico glicêmico novo", "Proteínas D7–D9",
                                   "Gorduras D7–D9", "Fibras D7–D9", "Fitbit D7–D9", "HbA1c/IMC/idade"]))
MEDIDA_DO_GRUPO = {"proteinas": 1, "gorduras": 2, "fibras": 3, "fitbit": 4}
N_BITS = len(GRUPOS)
LO_NUM = np.array([2.0, 1.0, -4.0])
HI_NUM = np.array([16.0, 2.0, 1.0])
LAMBDA_PARAMETROS = 0.001          # mg/dL por parâmetro
POPULACAO, GERACOES, ELITES, TORNEIO = 10, 8, 2, 2
TAXA_BITFLIP, TAXA_MUT_NUM = 1 / N_BITS, 0.3
K_INTERNO, MAX_ITER, N_ENSEMBLE = 5, 500, 7


@dataclass(frozen=True)
class Arquitetura:
    grupos: tuple            # nomes dos grupos ligados
    neuronios: int
    camadas: int
    log_alpha: float
    ativacao: str

    @property
    def chave(self):
        return (self.grupos, self.neuronios, self.camadas, round(self.log_alpha, 2), self.ativacao)

    @property
    def ocultas(self):
        return (self.neuronios,) * self.camadas

    def historico(self):
        cols = []
        if "hist_basico" in self.grupos:
            cols += C.HISTORICO_BASICO
        if "hist_glicemico" in self.grupos:
            cols += C.HISTORICO_GLICEMICO
        if "bio" in self.grupos:
            cols += BIO
        return cols

    def indices_genes(self):
        medidas = [0] + [MEDIDA_DO_GRUPO[g] for g in self.grupos if g in MEDIDA_DO_GRUPO]
        return sorted(d * len(C.MEDIDAS) + m for d in range(len(C.FUTURO)) for m in medidas)

    def n_entradas(self):
        return len(self.historico()) + len(self.indices_genes())

    def n_parametros(self):
        tamanhos = [self.n_entradas(), *self.ocultas, 1]
        return sum(a * b + b for a, b in zip(tamanhos[:-1], tamanhos[1:]))

    def descricao(self):
        return (f"{'×'.join(map(str, self.ocultas))} {self.ativacao}, alpha=10^{self.log_alpha:.1f}, "
                f"{self.n_entradas()} entradas")


def decodificar(c):
    bits = np.round(c[:N_BITS]).astype(int)
    num = np.clip(c[N_BITS:N_BITS + 3], LO_NUM, HI_NUM)
    return Arquitetura(grupos=tuple(g for g, b in zip(GRUPOS, bits) if b),
                       neuronios=int(round(num[0])), camadas=1 if num[1] < 1.5 else 2,
                       log_alpha=float(np.round(num[2], 2)),
                       ativacao="tanh" if round(c[-1]) else "relu")


def sortear_cromossomos(n, rng):
    return np.column_stack([rng.integers(0, 2, size=(n, N_BITS)),
                            rng.uniform(LO_NUM, HI_NUM, size=(n, 3)),
                            rng.integers(0, 2, size=n)]).astype(float)


def matriz(tabela, arq):
    h = tabela[arq.historico()].to_numpy(dtype=float)
    d = desvios_observados(tabela)[:, arq.indices_genes()]
    return np.column_stack([h, d])


def alvo(tabela):
    return (tabela[C.ALVO] - tabela[C.BASE]).to_numpy(dtype=float)


def criar_mlp(arq, semente):
    mlp = MLPRegressor(hidden_layer_sizes=arq.ocultas, activation=arq.ativacao, solver="lbfgs",
                       alpha=10 ** arq.log_alpha, max_iter=MAX_ITER, early_stopping=False,
                       random_state=semente)
    return TransformedTargetRegressor(
        regressor=make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), mlp),
        transformer=StandardScaler())


def ajustar(arq, x, y, semente):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return criar_mlp(arq, semente).fit(x, y)


def fitness_interno(arq, tabela, semente):
    """MAE (mg/dL) do 5-fold interno + penalidade por parâmetros. Só usa `tabela` (o treino)."""
    x, y = matriz(tabela, arq), alvo(tabela)
    erros = np.empty(len(y))
    for tr, va in KFold(K_INTERNO, shuffle=True, random_state=semente).split(x):
        erros[va] = np.abs(ajustar(arq, x[tr], y[tr], semente).predict(x[va]) - y[va])
    mae = float(erros.mean())
    return mae + LAMBDA_PARAMETROS * arq.n_parametros(), mae


def neuroevoluir(tabela, semente=C.SEMENTE, populacao=POPULACAO, geracoes=GERACOES):
    """Roda o AG sobre arquiteturas usando só `tabela`. Devolve melhor arquitetura, histórico e cache."""
    rng = np.random.default_rng(semente)
    cache = {}

    def avaliar(pop):
        custos = []
        for c in pop:
            arq = decodificar(c)
            if arq.chave not in cache:
                fit, mae = fitness_interno(arq, tabela, semente)
                cache[arq.chave] = {"arquitetura": arq, "fitness": fit, "mae_interno": mae}
            custos.append(cache[arq.chave]["fitness"])
        return np.array(custos)

    def gerar(pop, custos, g, rng):
        n = len(pop) - ELITES
        pai = pop[ag.selecao_torneio(custos, n, TORNEIO, rng)]
        mae = pop[ag.selecao_torneio(custos, n, TORNEIO, rng)]
        bits_idx = list(range(N_BITS)) + [N_BITS + 3]
        num_idx = list(range(N_BITS, N_BITS + 3))
        filhos = np.empty_like(pai)
        filhos[:, bits_idx] = ag.mutacao_bitflip(
            ag.cruzamento_uniforme(pai[:, bits_idx], mae[:, bits_idx], rng), TAXA_BITFLIP, rng)
        num = ag.cruzamento_aritmetico(pai[:, num_idx], mae[:, num_idx], rng)
        filhos[:, num_idx] = np.clip(
            ag.mutacao_nao_uniforme(num, LO_NUM, HI_NUM, TAXA_MUT_NUM, g, geracoes, rng), LO_NUM, HI_NUM)
        return filhos

    res = ag.evoluir(avaliar, sortear_cromossomos(populacao, rng), gerar, geracoes, ELITES, rng)
    melhor = decodificar(res.melhor)
    return melhor, res.historico, cache


class EnsembleMLP:
    """Ensemble bootstrap de MLPs com a mesma arquitetura. Interface igual à do modelo linear."""

    def __init__(self, arquitetura, n_membros=N_ENSEMBLE, semente=C.SEMENTE):
        self.arquitetura = arquitetura
        self.n_membros = n_membros
        self.semente = semente
        self.historico = arquitetura.historico()
        self.nome = f"Ensemble de {n_membros} MLPs evoluídas"

    def fit(self, tabela):
        x, y = matriz(tabela, self.arquitetura), alvo(tabela)
        rng = np.random.default_rng(self.semente)
        self.membros_ = []
        for k in range(self.n_membros):
            i = rng.integers(len(x), size=len(x)) if self.n_membros > 1 else np.arange(len(x))
            self.membros_.append(ajustar(self.arquitetura, x[i], y[i], self.semente + k))
        self.n_treino_ = len(x)
        return self

    def _x(self, h, desvios):
        desvios = np.atleast_2d(desvios)
        return np.column_stack([np.tile(np.asarray(h, dtype=float), (len(desvios), 1)),
                                desvios[:, self.arquitetura.indices_genes()]])

    def prever_membros(self, h, desvios):
        x = self._x(h, desvios)
        membros = np.stack([m.predict(x) for m in self.membros_])
        return membros.mean(axis=0), membros

    def prever_delta(self, h, desvios):
        principal, membros = self.prever_membros(h, desvios)
        return principal, membros.std(axis=0)

    def efeito_genes(self, h, desvios, passo=0.05):
        """Derivada numérica (mg/dL por unidade de desvio) no ponto dado. Zero exato fora das entradas."""
        x0 = np.atleast_2d(desvios)[0]
        efeito = np.zeros(len(C.GENES))
        for j in self.arquitetura.indices_genes():
            mais, menos = x0.copy(), x0.copy()
            mais[j] += passo
            menos[j] -= passo
            p = self.prever_delta(h, np.stack([mais, menos]))[0]
            efeito[j] = (p[0] - p[1]) / (2 * passo)
        return efeito


def prever_tabela_ensemble(modelo, tabela):
    x = matriz(tabela, modelo.arquitetura)
    return tabela[C.BASE].to_numpy() + np.mean([m.predict(x) for m in modelo.membros_], axis=0)


def dobra_aninhada(tabela, i_teste, semente=C.SEMENTE):
    """Uma dobra externa do LOO aninhado: neuroevolução no treino, medição no participante de fora."""
    treino = tabela.drop(index=tabela.index[i_teste])
    teste = tabela.iloc[[i_teste]]
    assert teste.index[0] not in treino.index
    melhor, historico, cache = neuroevoluir(treino, semente)
    unica = EnsembleMLP(melhor, n_membros=1, semente=semente).fit(treino)
    ens = EnsembleMLP(melhor, semente=semente).fit(treino)
    entrada = cache[melhor.chave]
    return {
        "subject": teste.index[0],
        "prev_mlp_evoluida": float(prever_tabela_ensemble(unica, teste)[0]),
        "prev_ensemble": float(prever_tabela_ensemble(ens, teste)[0]),
        "fitness_interno": entrada["fitness"], "mae_interno": entrada["mae_interno"],
        "arquitetura": melhor, "historico": historico, "n_avaliadas": len(cache),
    }
