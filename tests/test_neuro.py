import numpy as np
import pandas as pd

from cgm import config as C
from cgm import neuro
from cgm.atributos import montar_tabela
from cgm.dados import numerar_dias, preparar_serie
from cgm.modelos import casos_completos

from conftest import gerar_serie


def test_decodificacao_respeita_limites_e_mantem_carboidratos():
    rng = np.random.default_rng(0)
    for c in neuro.sortear_cromossomos(200, rng) * rng.uniform(-3, 3, size=(200, 11)):
        arq = neuro.decodificar(c)
        assert 2 <= arq.neuronios <= 16 and arq.camadas in (1, 2) and -4 <= arq.log_alpha <= 1
        carbs = [i for i, g in enumerate(C.GENES) if g.endswith("carboidratos_g")]
        assert set(carbs) <= set(arq.indices_genes())
        assert arq.n_parametros() > 0


def test_ensemble_tem_interface_do_modelo_e_efeito_zero_fora_da_entrada():
    series = pd.concat([preparar_serie(gerar_serie(semente=300 + k), f"S{k}") for k in range(12)])
    tabela, _ = montar_tabela(numerar_dias(series, series.groupby("subject")["data"].min(), 9))
    tabela = casos_completos(tabela).assign(hba1c=5.5, bmi=25.0, age=40.0)
    arq = neuro.Arquitetura(("hist_basico", "fitbit"), 4, 1, -1.0, "relu")
    mod = neuro.EnsembleMLP(arq, n_membros=3).fit(tabela)
    h = tabela[mod.historico].iloc[0].to_numpy()
    principal, membros = mod.prever_membros(h, np.zeros((4, 15)))
    assert principal.shape == (4,) and membros.shape == (3, 4)
    efeito = mod.efeito_genes(h, np.zeros((1, 15)))
    fora = [i for i in range(15) if i not in arq.indices_genes()]
    assert np.all(efeito[fora] == 0)
