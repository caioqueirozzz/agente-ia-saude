import numpy as np
import pandas as pd

from cgm import config as C
from cgm import explicar as E
from cgm.recomendador import MENSAGEM_PISO, recomendar

from conftest import gerar_serie


class Produto:
    """Jogo não aditivo: Δ = x0 × x1 (só há efeito quando carboidrato de D7 e proteína de D7 mudam juntos)."""

    def prever_delta(self, h, X):
        return X[:, 0] * X[:, 1], None


def test_shapley_reparte_interacao_igualmente():
    x = np.zeros(15)
    x[[0, 1]] = [0.2, 0.5]
    s = E.shapley_grupos(Produto(), None, x, E.grupos_por_medida())
    assert np.isclose(s["carboidratos_g"], 0.05) and np.isclose(s["proteinas_g"], 0.05)
    assert np.isclose(s.sum(), 0.1)


def test_shapley_soma_e_linear_igual_a_um_de_cada_vez(modelo_sintetico):
    rng = np.random.default_rng(0)
    h = np.full(len(modelo_sintetico.historico), np.nan)
    x = rng.uniform(-0.3, 0.3, 15)
    total = modelo_sintetico.prever_delta(h, x[None])[0][0] - modelo_sintetico.prever_delta(h, np.zeros((1, 15)))[0][0]
    por_medida = E.shapley_grupos(modelo_sintetico, h, x, E.grupos_por_medida())
    por_dia = E.shapley_grupos(modelo_sintetico, h, x, E.grupos_por_dia())
    assert np.isclose(por_medida.sum(), total) and np.isclose(por_dia.sum(), total)
    for j, m in enumerate(C.MEDIDAS):
        so = np.where(np.arange(15) % 5 == j, x, 0.0)
        um = modelo_sintetico.prever_delta(h, so[None])[0][0] - modelo_sintetico.prever_delta(h, np.zeros((1, 15)))[0][0]
        assert np.isclose(por_medida[m], um)


def test_planos_trazem_shapley_restricoes_e_frases(modelo_sintetico):
    rec = recomendar(gerar_serie(n_dias=6, semente=21), modelo=modelo_sintetico, geracoes=30)
    for nome, r in rec.reducoes.iterrows():
        assert np.isclose(-rec.shapley[nome]["medida"].sum(), r.reducao_prevista)
        assert isinstance(rec.restricoes[nome], pd.DataFrame)
        assert any("prevista pelo modelo" in f for f in rec.explicacoes[nome])
    intenso = rec.desvios["Intenso"]
    no_limite = np.isclose(np.abs(intenso), C.DESVIO_MAXIMO, atol=1e-3).any()
    if no_limite:
        assert rec.restricoes["Intenso"]["restricao"].isin(["limite_gene", "faixa_treino"]).any()


def test_cardapio_respeita_30_por_cento_e_liberar_avisa(modelo_sintetico):
    serie = gerar_serie(n_dias=6, semente=22)
    rec = recomendar(serie, modelo=modelo_sintetico, modo="cardapio", geracoes=40)
    assert rec.status == "plano"
    from cgm.cardapio import mudanca_relativa
    for x in rec.desvios.values():                       # limite em relação ao cardápio típico
        assert np.abs(mudanca_relativa(x, rec.contexto.x_manter)).max() <= C.DESVIO_MAXIMO + 1e-9
    livre = recomendar(serie, modelo=modelo_sintetico, modo="cardapio", geracoes=40,
                       preferencias={"liberar_limite_gene": True})
    assert any("extrapolar" in a for a in livre.avisos)


def test_mensagem_do_piso(modelo_sintetico):
    serie = gerar_serie(n_dias=6, semente=23)
    serie["Libre GL"] = 75.0
    rec = recomendar(serie, modelo=modelo_sintetico, geracoes=5)
    assert rec.status == "manter" and rec.motivo == MENSAGEM_PISO
    assert MENSAGEM_PISO == "glicose prevista já abaixo do piso de 90 mg/dL: nenhuma mudança sugerida"
    assert rec.previsoes.loc["Manter hábito", "glicose_d9_prevista"] <= C.PISO_GLICOSE


def test_cardapio_tipico_e_manter_e_so_trocas_sao_descritas(modelo_sintetico):
    from cgm.cardapio import montar_cardapio
    from cgm.dados import selecionar_entrada
    from cgm.atributos import padrao_pessoal, totais_diarios
    serie, _ = selecionar_entrada(gerar_serie(n_dias=6, semente=22))
    padrao, _, confiavel = (t.iloc[0] for t in padrao_pessoal(totais_diarios(serie)))
    card = montar_cardapio(serie, padrao, confiavel)
    livres = confiavel.to_numpy()
    assert card.esforco(card.tipica[None], livres)[0] == 0
    assert card.repeticoes(card.tipica[None])[0] == 0          # repetir o típico é o hábito
    assert list(card.descrever(card.tipica)["texto"]) == ["Todas as refeições: como de costume."]
    um = card.tipica.copy()
    hi = card.limites()
    um[1] = (um[1] + 1) % (hi[1] + 1)                           # troca só o almoço de D7
    texto = list(card.descrever(um)["texto"])
    assert len(texto) == 2 and texto[0].startswith("D7") and texto[1] == "Demais refeições: como de costume."
    assert np.isclose(card.esforco(um[None], livres)[0] - 0.5 * np.abs(
        card.desvios(um[None], livres) - card.desvios(card.tipica[None], livres)).mean(), 1 / card.n_vagas_total)


def test_cardapio_tipico_e_a_combinacao_mais_proxima_do_dia_medio():
    import itertools
    from cgm.atributos import padrao_pessoal, totais_diarios
    from cgm.cardapio import PESOS_TIPICO, montar_cardapio
    from cgm.dados import selecionar_entrada
    serie, _ = selecionar_entrada(gerar_serie(n_dias=6, semente=24))
    padrao, _, confiavel = (t.iloc[0] for t in padrao_pessoal(totais_diarios(serie)))
    card = montar_cardapio(serie, padrao, confiavel)
    M = card.opcoes[C.MACROS].to_numpy(dtype=float)
    p = padrao[C.MACROS].to_numpy(dtype=float)
    alvo = np.r_[p[:3] @ C.PESOS_ENERGIA[:3], p]
    w = np.array([PESOS_TIPICO[k] for k in ("energia", *C.MACROS)])

    def dist(ids):
        tot = M[list(ids)].sum(axis=0)
        return (w * (np.r_[tot[:3] @ C.PESOS_ENERGIA[:3], tot] / alvo - 1) ** 2).sum()

    melhor = min(dist(c) for c in itertools.product(*card.indices_por_vaga) if len(set(c)) == len(c))
    escolhido = [ix[k] for ix, k in zip(card.indices_por_vaga, card.tipica[:len(card.vagas)])]
    assert np.isclose(dist(escolhido), melhor)
    assert card.info_tipico["combinacoes"] == np.prod([len(ix) for ix in card.indices_por_vaga])


def test_piso_na_escolha_dos_planos():
    from cgm.recomendador import escolher_planos
    glicose = np.array([92.0, 89.0, 85.0])
    F = np.column_stack([np.maximum(glicose, C.PISO_GLICOSE), [0.01, 0.02, 0.03]])
    planos = escolher_planos(F, glicose, glicose_manter=95.0)
    assert planos["Intenso"] == 1                    # 89 com menos esforço; nunca o 85 só por ser mais baixo
    F[:, 1] = [0.01, 0.04, 0.03]                     # o de 89 custa mais que o de 85: empate saturado → menor esforço
    assert escolher_planos(F, glicose, 95.0)["Intenso"] == 2
    F[:, 1] = [0.01, 0.04, 0.05]                     # 89 custa mais e 85 mais ainda: fica o de 89 (maior redução)
    assert escolher_planos(F, glicose, 95.0)["Intenso"] == 1


def test_mudanca_relativa_do_cardapio():
    from cgm.cardapio import mudanca_relativa
    assert np.isclose(mudanca_relativa(0.5, 0.2), 0.25)              # +25%, não +30%
    assert abs(mudanca_relativa(0.5, 0.2)) > 0.20                    # barrado por ±20%
    assert mudanca_relativa(0.3, -1.0) == 0.0                         # proteção para 1 + x0 ≤ 0
