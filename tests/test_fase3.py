import numpy as np
import pandas as pd
import pytest

from cgm import config as C
from cgm import nsga2
from cgm.recomendador import recomendar

from conftest import gerar_serie


def test_ordenacao_nao_dominada_e_aglomeracao():
    F = np.array([[1, 5], [2, 3], [4, 1], [3, 4], [5, 5]], dtype=float)
    rank, frentes = nsga2.ordenar_nao_dominados(F, np.zeros(5))
    assert list(rank) == [0, 0, 0, 1, 2]
    d = nsga2.distancia_aglomeracao(F[frentes[0]])
    assert np.isinf(d[[0, 2]]).all() and np.isfinite(d[1])
    # inviável nunca fica na frente de um viável, mesmo com objetivos melhores
    rank, _ = nsga2.ordenar_nao_dominados(np.array([[0.0, 0.0], [9.0, 9.0]]), np.array([1.0, 0.0]))
    assert list(rank) == [1, 0]


def test_hipervolume_e_joelho():
    F2 = np.array([[0, 4], [1, 1], [4, 0]], dtype=float)
    assert nsga2.hipervolume_2d(F2, np.array([5.0, 5.0])) == 5 * 1 + 4 * 3 + 1 * 1
    assert nsga2.joelho(F2) == 1


def test_tres_planos_ordenados(modelo_sintetico):
    rec = recomendar(gerar_serie(n_dias=6, semente=21), modelo=modelo_sintetico, geracoes=30)
    assert rec.status == "plano" and list(rec.planos) == ["Conservador", "Equilibrado", "Intenso"]
    r, e = rec.reducoes["reducao_prevista"], rec.reducoes["esforco"]
    assert r.is_monotonic_increasing and e.is_monotonic_increasing
    assert (rec.reducoes["faixa_inf_80"] <= rec.reducoes["faixa_sup_80"]).all()
    assert len(rec.historico) == 31


@pytest.mark.parametrize("modo", ["quantidades", "cardapio"])
def test_planos_respeitam_piso_com_habito_acima(modelo_sintetico, monkeypatch, modo):
    serie = gerar_serie(n_dias=6, semente=22)
    rec = recomendar(serie, modelo=modelo_sintetico, modo=modo, geracoes=40)
    assert rec.status == "plano"
    previsao = modelo_sintetico.prever_membros
    deslocamento = C.PISO_GLICOSE - rec.contexto.glicose_manter + rec.reducoes.loc["Intenso", "reducao_prevista"] / 2

    def com_deslocamento(h, x):
        principal, membros = previsao(h, x)
        return principal + deslocamento, membros + deslocamento

    monkeypatch.setattr(modelo_sintetico, "prever_membros", com_deslocamento)
    com_piso = recomendar(serie, modelo=modelo_sintetico, modo=modo, geracoes=40)
    assert com_piso.contexto.glicose_manter > C.PISO_GLICOSE
    assert com_piso.status == "plano"
    assert (com_piso.previsoes["glicose_d9_prevista"] >= C.PISO_GLICOSE).all()
    assert (com_piso.fronteira["glicose_d9_prevista"] >= C.PISO_GLICOSE).all()


def test_cardapio_usa_refeicoes_reais_respeita_restricoes(modelo_sintetico):
    serie = gerar_serie(n_dias=6, semente=22)
    rec = recomendar(serie, modelo=modelo_sintetico, modo="cardapio", geracoes=40)
    assert rec.status == "plano"
    reais = (pd.to_numeric(serie["Carbs"], errors="coerce").dropna().round(6)).tolist()
    e0 = rec.referencia.iloc[0][C.MACROS[:3]].to_numpy() @ C.PESOS_ENERGIA[:3]   # energia do cardápio típico
    for nome, card in rec.cardapios.items():
        comidas = card.loc[~card["origem"].isin(["—", "típico"])]
        assert comidas["carboidratos_g"].round(6).isin(reais).all()          # refeição registrada
        assert comidas["origem"].str.extract(r"D(\d)")[0].astype(int).le(6).all()
        assert comidas.groupby(["origem", "refeicao"]).size().max() <= 2    # repetição ≤ 2
        energia = rec.planos[nome][C.MACROS[:3]].to_numpy() @ C.PESOS_ENERGIA[:3]
        assert (np.abs(energia / e0 - 1) <= C.DESVIO_ENERGIA + 1e-9).all()


def test_glicose_abaixo_do_piso_recomenda_manter(modelo_sintetico):
    serie = gerar_serie(n_dias=6, semente=23)
    serie["Libre GL"] = 75.0                       # histórico baixo: previsão já abaixo de 90 mg/dL
    rec = recomendar(serie, modelo=modelo_sintetico, geracoes=5)
    assert rec.status == "manter" and "piso" in rec.motivo and not rec.planos
