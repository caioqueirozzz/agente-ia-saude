"""Plausibilidade de um plano: distância de Mahalanobis de cada dia até os dias observados no treino.

Espaço usado: desvio relativo de cada dia em relação ao padrão da própria pessoa (5 medidas).
Assim medimos se a COMBINAÇÃO de mudanças (ex.: cortar carboidrato e subir gordura no mesmo dia)
já apareceu nos dados, e não se a pessoa come muito ou pouco. Isso evita que o AG explore regiões
onde o modelo nunca viu dados.
"""
import numpy as np

from . import config as C

QUANTIL_LIMITE = 0.95


class Plausibilidade:
    def fit(self, desvios_dias):
        d = np.asarray(desvios_dias, dtype=float)
        d = d[np.isfinite(d).all(axis=1)]
        self.media_ = d.mean(axis=0)
        cov = np.cov(d, rowvar=False)
        cov += 1e-6 * np.trace(cov) / len(cov) * np.eye(len(cov))
        self.inv_ = np.linalg.inv(cov)
        self.limite_ = float(np.quantile(self.distancia_dias(d), QUANTIL_LIMITE))
        self.n_dias_ = len(d)
        return self

    def distancia_dias(self, dias):
        z = np.asarray(dias, dtype=float) - self.media_
        return np.sqrt(np.einsum("...i,ij,...j->...", z, self.inv_, z))

    def distancia(self, x):
        """x: (n, 15) desvios do plano. Devolve (n, 3): distância de cada dia."""
        return self.distancia_dias(np.asarray(x).reshape(len(x), len(C.FUTURO), len(C.MEDIDAS)))

    def limite_pessoal(self):
        """O hábito (desvio zero) sempre é aceito, mesmo que esteja longe da média do treino."""
        return max(self.limite_, float(self.distancia_dias(np.zeros(len(C.MEDIDAS)))) + 1e-9)

    def violacao(self, x, limite=None):
        limite = self.limite_pessoal() if limite is None else limite
        return np.clip(self.distancia(x) - limite, 0, None).sum(axis=1)
