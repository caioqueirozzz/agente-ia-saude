import numpy as np
import pandas as pd
import pytest

from cgm import ag
from cgm import config as C
from cgm.atributos import atributos_historicos, padrao_pessoal, totais_diarios
from cgm.coorte import preparar_coorte
from cgm.dados import numerar_dias, preparar_serie
from cgm.recomendador import montar_dominio, otimizar_quantidades, recomendar

from conftest import gerar_serie


def test_cache_de_series_respeita_pasta_dos_csvs(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "PASTA_PROCESSADOS", tmp_path / "processed")
    a, b = tmp_path / "a", tmp_path / "b"
    for pasta, glicose, hba1c in ((a, 100, 5.2), (b, 140, 7.1)):
        participante = pasta / "CGMacros-001"
        participante.mkdir(parents=True)
        gerar_serie().assign(**{"Libre GL": glicose}).to_csv(
            participante / "CGMacros-001.csv", index=False)
        pd.DataFrame({"subject": [1], "a1c_pdl_lab": [hba1c]}).to_csv(pasta / "bio.csv", index=False)

    assert preparar_coorte(a).series["libre_gl"].eq(100).all()
    esperado = preparar_coorte(b, cache=False)
    assert esperado.series["libre_gl"].eq(140).all()
    assert esperado.bio["hba1c"].item() == 7.1
    atual = preparar_coorte(b)
    assert atual.bio["hba1c"].item() == 7.1
    pd.testing.assert_frame_equal(atual.series, esperado.series)
    assert preparar_coorte(a).series["libre_gl"].eq(100).all()


def test_recomenda_a_partir_de_csv_de_6_dias(tmp_path, modelo_sintetico):
    arquivo = tmp_path / "entrada.csv"
    gerar_serie(n_dias=6, semente=1).to_csv(arquivo, index=False)
    rec = recomendar(pd.read_csv(arquivo), modelo=modelo_sintetico)
    assert rec.status in {"plano", "manter"}
    assert "Manter hábito" in rec.previsoes.index
    assert (rec.previsoes["faixa_inf_80"] <= rec.previsoes["glicose_d9_prevista"]).all()
    for plano in rec.planos.values():
        assert plano.shape == (3, 5) and list(plano.index) == ["D7", "D8", "D9"]


def test_quatro_dias_gera_abstencao(modelo_sintetico):
    rec = recomendar(gerar_serie(n_dias=4), modelo=modelo_sintetico)
    assert rec.abstencao and "6 dias" in rec.motivo and not rec.planos


def test_formato_invalido_levanta_erro(modelo_sintetico):
    with pytest.raises(ValueError, match="Colunas obrigatórias"):
        recomendar(gerar_serie(n_dias=6).drop(columns=["Carbs"]), modelo=modelo_sintetico)


def test_atributos_nao_mudam_com_d7_d9():
    bruto = preparar_serie(gerar_serie(n_dias=9, semente=7), "X")
    serie = numerar_dias(bruto, bruto.groupby("subject")["data"].min(), 9)
    alterada = serie.copy()
    futuro = alterada["dia_estudo"].ge(7)
    alterada.loc[futuro, "libre_gl"] += 60
    alterada.loc[futuro & alterada["carbs"].notna(), "carbs"] *= 3
    alterada.loc[futuro, "calories_activity"] = np.nan
    pd.testing.assert_frame_equal(atributos_historicos(serie), atributos_historicos(alterada))
    for a, b in zip(padrao_pessoal(totais_diarios(serie)), padrao_pessoal(totais_diarios(alterada))):
        pd.testing.assert_frame_equal(a, b)


def test_reparo_respeita_limites_e_tamanho():
    rng = np.random.default_rng(0)
    lo, hi = np.tile([-0.3, -0.2, -0.3, 0, -0.1], 3), np.tile([0.3, 0.2, 0.1, 0, 0.3], 3)
    pesos = np.array([4 * 200, 4 * 80, 9 * 60, 0, 0])
    e = 0.1 * pesos.sum()
    pop = rng.normal(0, 1, size=(50, 15))
    x = ag.reparar(pop, lo, hi, pesos, -e, e)
    assert x.shape == (50, 15)
    assert ag.dentro_do_dominio(x, lo, hi, pesos, -e, e).all()


def test_ag_devolve_cromossomo_valido(modelo_sintetico):
    padrao = pd.Series([200.0, 80, 60, 20, 2000], index=C.MEDIDAS)
    dominio, _ = montar_dominio(padrao, padrao.gt(0), modelo_sintetico.limites_treino_, {})
    res = otimizar_quantidades(lambda p: (p ** 2).sum(axis=1) + p[:, 0], dominio, semente=3, geracoes=5)
    assert res.melhor.shape == (15,)
    assert ag.dentro_do_dominio(res.populacao, dominio["lo"], dominio["hi"], dominio["pesos"],
                                dominio["e_lo"], dominio["e_hi"]).all()


def test_mesma_semente_mesmo_resultado(modelo_sintetico):
    serie = gerar_serie(n_dias=6, semente=11)
    a = recomendar(serie, modelo=modelo_sintetico, semente=5, geracoes=6)
    b = recomendar(serie, modelo=modelo_sintetico, semente=5, geracoes=6)
    pd.testing.assert_frame_equal(a.previsoes, b.previsoes)
    pd.testing.assert_frame_equal(a.historico, b.historico)
    pd.testing.assert_frame_equal(a.reducoes, b.reducoes)


def test_elitismo_nunca_piora_o_melhor():
    rng = np.random.default_rng(1)

    def rastrigin(p):
        return 10 * p.shape[1] + (p ** 2 - 10 * np.cos(2 * np.pi * p)).sum(axis=1)

    def gerar(pop, custos, g, rng):
        n = len(pop) - 2
        filhos = ag.cruzamento_uniforme(pop[ag.selecao_roleta(custos, n, rng)],
                                        pop[ag.selecao_torneio(custos, n, 2, rng)], rng)
        return ag.mutacao_gaussiana(filhos, 0.5, 1.0, rng)

    res = ag.evoluir(rastrigin, rng.uniform(-5, 5, (20, 6)), gerar, 30, 2, rng)
    assert (np.diff(res.historico["melhor"]) <= 1e-12).all()
    assert res.avaliacoes == 20 + 30 * 18


def test_dominio_inviavel_gera_abstencao(modelo_sintetico):
    # Carboidratos 5× acima da coorte: o padrão −30% ainda fica acima do P95 do treino.
    rec = recomendar(gerar_serie(n_dias=6, escala_carb=5), modelo=modelo_sintetico)
    assert rec.abstencao and "domínio" in rec.motivo and not rec.planos


def test_medida_pouco_confiavel_fica_fixa(modelo_sintetico):
    serie = gerar_serie(n_dias=6, semente=2, fibra_ausente_dias=(0, 1, 2, 3))
    rec = recomendar(serie, modelo=modelo_sintetico, geracoes=6)
    assert not rec.padrao.at["fibras_g", "confiavel"]
    assert any("Fibras" in a for a in rec.avisos)
    for plano in rec.planos.values():
        np.testing.assert_allclose(plano["fibras_g"], rec.padrao.at["fibras_g", "padrao_d1_d6"])


def test_preferencia_trava_gene(modelo_sintetico):
    rec = recomendar(gerar_serie(n_dias=6, semente=4), modelo=modelo_sintetico, geracoes=6,
                     preferencias={"travar": ["proteinas_g", "fitbit_kcal"]})
    for plano in rec.planos.values():
        np.testing.assert_allclose(plano["proteinas_g"], rec.padrao.at["proteinas_g", "padrao_d1_d6"])
        np.testing.assert_allclose(plano["fitbit_kcal"], rec.padrao.at["fitbit_kcal", "padrao_d1_d6"])


def test_cruzamento_por_blocos_preserva_dias():
    rng = np.random.default_rng(0)
    pai, mae = np.zeros((40, 15)), np.ones((40, 15))
    filho = ag.cruzamento_blocos(pai, mae, rng, tamanho_bloco=5).reshape(40, 3, 5)
    assert np.all(filho.min(axis=2) == filho.max(axis=2))   # cada dia vem inteiro de um pai


def test_fitbit_nao_cai_depois_do_polimento(modelo_sintetico):
    assert (modelo_sintetico.efeito_genes()[4::5] <= 0).all()
    for s in range(6):
        rec = recomendar(gerar_serie(n_dias=6, semente=200 + s), modelo=modelo_sintetico, semente=s, geracoes=30)
        for plano in rec.planos.values():
            assert (plano["fitbit_kcal"] >= rec.padrao.at["fitbit_kcal", "padrao_d1_d6"] - 1e-6).all()


def test_polimento_zera_genes_sem_efeito_e_compensa_energia():
    from cgm.recomendador import polir
    pesos = C.PESOS_ENERGIA * np.array([200.0, 80, 60, 20, 2000])
    e = 0.10 * pesos.sum()
    dominio = {"lo": np.tile([-0.3, -0.3, -0.3, -0.3, -0.3], 3), "hi": np.tile([0.3] * 5, 3),
               "pesos": pesos, "e_lo": -e, "e_hi": e}
    efeito = np.tile([20.0, 0, 0, 0, -5.0], 3)          # só carboidrato e Fitbit têm efeito
    x = np.tile([-0.30, 0.25, 0.10, 0.05, -0.10], 3)
    y, compensa = polir(x, efeito, dominio)
    y = y.reshape(3, 5)
    assert np.allclose(y[:, 0], -0.30) and np.allclose(y[:, 3:], 0)   # fibra e Fitbit voltam ao padrão
    assert np.allclose(y @ pesos, -e)                                  # energia no limite, sem folga
    assert compensa[:, 1:3].any() and not compensa[:, [0, 3, 4]].any()
    assert ag.dentro_do_dominio(y.reshape(1, -1), dominio["lo"], dominio["hi"], pesos, -e, e)[0]


def test_parada_por_estagnacao_e_mesmo_orcamento():
    rng = np.random.default_rng(0)
    custo = lambda p: (p ** 2).sum(axis=1)

    def gerar(pop, c, g, rng):
        return ag.mutacao_gaussiana(pop[ag.selecao_torneio(c, len(pop) - 2, 3, rng)], 0.3, 0.1, rng)

    res = ag.evoluir(custo, rng.uniform(-1, 1, (12, 4)), gerar, 200, 2, rng, paciencia=10, tolerancia=0.01)
    assert res.geracoes < 200 and "sem melhora" in res.motivo_parada
    ale = ag.busca_aleatoria(custo, rng.uniform(-1, 1, (12, 4)),
                             lambda n, r: r.uniform(-1, 1, (n, 4)), res.avaliacoes, 10, rng)
    assert ale.avaliacoes == res.avaliacoes
