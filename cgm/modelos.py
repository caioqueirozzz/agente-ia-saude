"""Modelos de previsão da média Libre de D9, avaliação LOO e persistência em disco.

Convenção: os genes entram como desvio relativo ao padrão pessoal (`total / padrão − 1`) e o alvo
é o delta em relação à média Libre de D1–D6 (a persistência). Delta zero recupera a persistência.
"""
import json
import platform
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import LeaveOneOut

from . import config as C


def desvios_observados(tabela):
    """Matriz (n, 15) de desvios relativos dos genes observados em D7–D9."""
    plano = tabela[C.GENES].to_numpy(dtype=float).reshape(len(tabela), len(C.FUTURO), len(C.MEDIDAS))
    padrao = tabela[[f"padrao_{m}" for m in C.MEDIDAS]].to_numpy(dtype=float)[:, None, :]
    return (plano / padrao - 1).reshape(len(tabela), len(C.GENES))


def casos_completos(tabela, historico=C.HISTORICO_BASICO):
    padrao = tabela[[f"padrao_{m}" for m in C.MEDIDAS]]
    ok = tabela[historico + C.GENES + [C.ALVO]].notna().all(axis=1) & padrao.gt(0).all(axis=1)
    return tabela.loc[ok]


def comportamentos_diarios(tabela):
    """Totais diários observados (n·3, 5) em D7–D9, para limites e plausibilidade."""
    return tabela[C.GENES].to_numpy(dtype=float).reshape(-1, len(C.MEDIDAS))


def _ajustar_sinais(x, y, alpha, sinais):
    media, escala = x.mean(axis=0), x.std(axis=0)
    escala[escala == 0] = 1.0
    z = (x - media) / escala
    n_h = x.shape[1] - len(sinais)
    lo = np.r_[np.full(n_h, -np.inf), np.where(sinais > 0, 0, -np.inf)]
    hi = np.r_[np.full(n_h, np.inf), np.where(sinais < 0, 0, np.inf)]
    n = x.shape[1]
    ajuste = lsq_linear(np.vstack([z, np.sqrt(alpha) * np.eye(n)]),
                        np.r_[y - y.mean(), np.zeros(n)], bounds=(lo, hi), method="bvls")
    assert ajuste.success
    return media, escala, ajuste.x, y.mean()


@dataclass
class ModeloLinearSinais:
    """Regressão L2 com sinais restritos nos genes (carb/prot/gord ≥ 0; fibra/Fitbit ≤ 0).

    `genes` escolhe quais dos 15 genes entram (None = todos). Genes fora da entrada têm efeito zero.
    Guarda membros bootstrap para medir a incerteza entre ajustes.
    """
    historico: list = field(default_factory=lambda: list(C.HISTORICO_BASICO))
    alpha: float = C.ALPHA_LINEAR
    n_bootstrap: int = C.N_BOOTSTRAP_LINEAR
    semente: int = C.SEMENTE
    nome: str = "Linear com sinais"
    genes: list | None = None

    @property
    def indices_genes(self):
        return list(range(len(C.GENES))) if self.genes is None else sorted(self.genes)

    def fit(self, tabela):
        h = tabela[self.historico].to_numpy(dtype=float)
        self.medianas_ = np.nanmedian(h, axis=0)
        h = np.where(np.isnan(h), self.medianas_, h)
        idx = self.indices_genes
        x = np.column_stack([h, desvios_observados(tabela)[:, idx]])
        y = (tabela[C.ALVO] - tabela[C.BASE]).to_numpy(dtype=float)
        sinais = C.SINAIS[idx]
        self.principal_ = _ajustar_sinais(x, y, self.alpha, sinais)
        rng = np.random.default_rng(self.semente)
        self.membros_ = [
            _ajustar_sinais(x[i], y[i], self.alpha, sinais)
            for i in (rng.integers(len(x), size=len(x)) for _ in range(self.n_bootstrap))
        ]
        self.n_treino_ = len(x)
        return self

    def _matriz(self, h, desvios):
        h = np.where(np.isnan(h), self.medianas_, h)
        return np.column_stack([np.tile(h, (len(desvios), 1)), desvios[:, self.indices_genes]])

    @staticmethod
    def _delta(ajuste, x):
        media, escala, coef, intercepto = ajuste
        return ((x - media) / escala) @ coef + intercepto

    def prever_membros(self, h, desvios):
        """Delta do ajuste principal (m,) e de cada membro bootstrap (B, m), nos mesmos cenários."""
        desvios = np.atleast_2d(desvios)
        x = self._matriz(np.asarray(h, dtype=float), desvios)
        principal = self._delta(self.principal_, x)
        membros = np.stack([self._delta(m, x) for m in self.membros_]) if self.membros_ else principal[None]
        return principal, membros

    def prever_delta(self, h, desvios):
        """h: vetor histórico (k,); desvios: (m, 15). Devolve (delta, desvio-padrão entre membros)."""
        principal, membros = self.prever_membros(h, desvios)
        return principal, membros.std(axis=0)

    def _efeito(self, ajuste):
        _, escala, coef, _ = ajuste
        k = len(self.indices_genes)
        efeito = np.zeros(len(C.GENES))
        if k:
            efeito[self.indices_genes] = coef[-k:] / escala[-k:]
        return efeito

    def efeito_genes(self, h=None, desvios=None):
        """mg/dL por unidade de desvio relativo de cada gene (15,). No linear não depende do ponto."""
        return self._efeito(self.principal_)

    def efeito_membros(self):
        """(B, 15): efeito de cada gene em cada membro bootstrap."""
        return np.stack([self._efeito(m) for m in self.membros_])

    def coeficientes_genes(self):
        """Efeito em mg/dL de +10% em cada gene (ajuste principal)."""
        return pd.Series(0.10 * self.efeito_genes(), index=C.GENES)


def prever_tabela(modelo, tabela):
    """Previsão de D9 (mg/dL) para cada linha, com o comportamento observado."""
    h = tabela[modelo.historico].to_numpy(dtype=float)
    d = desvios_observados(tabela)
    delta = np.array([modelo.prever_delta(h[i], d[i:i + 1])[0][0] for i in range(len(tabela))])
    return tabela[C.BASE].to_numpy() + delta


def avaliar_loo(fabrica, tabela):
    """Previsões fora da dobra, deixando um participante de fora por vez."""
    prev = pd.Series(index=tabela.index, dtype=float)
    for treino, teste in LeaveOneOut().split(tabela):
        modelo = fabrica().fit(tabela.iloc[treino])
        prev.iloc[teste] = prever_tabela(modelo, tabela.iloc[teste])
    return prev


def metricas(observado, previsto):
    erro = np.asarray(previsto) - np.asarray(observado)
    return {"n": len(erro), "MAE": mean_absolute_error(observado, previsto),
            "RMSE": root_mean_squared_error(observado, previsto),
            "erro_mediano": float(np.median(np.abs(erro))), "vies": float(erro.mean())}


def anexar_contexto_treino(modelo, tabela, residuos_loo=None):
    """Guarda no modelo o que o recomendador precisa saber do treino (sem dados de quem vai usar)."""
    comp = comportamentos_diarios(tabela)
    modelo.limites_treino_ = np.nanquantile(comp, C.QUANTIS, axis=0)   # (2, 5)
    modelo.comportamentos_treino_ = comp
    from .plausibilidade import Plausibilidade
    modelo.plausibilidade_ = Plausibilidade().fit(desvios_observados(tabela).reshape(-1, len(C.MEDIDAS)))
    if residuos_loo is not None:
        modelo.residuos_loo_ = np.asarray(residuos_loo, dtype=float)
    return modelo


def faixa_incerteza(modelo, glicose, dp_membros, cobertura=0.8):
    """Faixa empírica: previsão + quantis dos resíduos LOO, alargada pela dispersão entre membros."""
    q = (1 - cobertura) / 2
    res = getattr(modelo, "residuos_loo_", None)
    if res is None or len(res) == 0:
        lo, hi = -2 * dp_membros, 2 * dp_membros
    else:
        r_lo, r_hi = np.quantile(res, [q, 1 - q])
        lo, hi = r_lo - dp_membros, r_hi + dp_membros
    return glicose + lo, glicose + hi


def salvar_modelo(modelo, caminho, metadados=None):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, caminho)
    meta = {"python": platform.python_version(), **(metadados or {})}
    caminho.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))


def carregar_modelo(caminho=C.PASTA_MODELOS / "modelo_producao.joblib"):
    return joblib.load(caminho)
