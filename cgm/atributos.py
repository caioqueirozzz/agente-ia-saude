"""Atributos de D1–D6, padrão pessoal e genes de D7–D9 (Fase 2 do notebook 00).

Regra central contra vazamento: tudo que descreve o histórico filtra `dia_estudo` em 1..6
antes de agregar. Só `genes_futuros` olha D7–D9.
"""
import numpy as np
import pandas as pd

from . import config as C

CHAVES = ["subject", "dia_estudo"]


def refeicoes_validas(serie):
    """Linhas com refeição registrada; fibra fora de 0–176 g vira ausente."""
    ref = (serie.loc[serie["meal_type"].notna()]
           .rename(columns=dict(zip(["carbs", "protein", "fat", "fiber"], C.MACROS))).copy())
    invalida = ref["fibras_g"].notna() & ~ref["fibras_g"].between(*C.FAIXA_FIBRA)
    ref["fibras_g"] = ref["fibras_g"].mask(invalida)
    ref["minuto_refeicao"] = ref["timestamp"].dt.hour * 60 + ref["timestamp"].dt.minute
    return ref


def totais_diarios(serie):
    """Uma linha por (subject, dia_estudo). Macro do dia fica ausente se alguma refeição não tem o valor."""
    ref = refeicoes_validas(serie)
    por_ref = ref.groupby(CHAVES)
    soma = por_ref[C.MACROS].sum(min_count=1)
    macros = soma.where(por_ref[C.MACROS].count().eq(por_ref.size(), axis="index"))
    por_dia = serie.groupby(CHAVES)
    diario = (
        por_dia.agg(libre_media_mg_dl=("libre_gl", "mean"),
                    fitbit_minutos=("calories_activity", "count"))
        .join(por_ref.agg(refeicoes=("meal_type", "size"),
                          primeira_refeicao_min=("minuto_refeicao", "min"),
                          ultima_refeicao_min=("minuto_refeicao", "max")))
        .join(macros)
    )
    diario["fitbit_dia_valido"] = diario["fitbit_minutos"].ge(C.MINUTOS_FITBIT)
    diario["fitbit_kcal"] = (por_dia["calories_activity"].sum(min_count=1)
                             .where(diario["fitbit_dia_valido"]))
    return diario


def _so_historico(df):
    return df.loc[df["dia_estudo"].isin(C.HISTORICO)] if "dia_estudo" in df else df


def atributos_historicos(serie, diario=None):
    """Atributos de D1–D6 por participante. Nunca lê D7–D9."""
    serie = _so_historico(serie)
    if diario is None:
        diario = totais_diarios(serie)
    diario = diario.loc[diario.index.get_level_values("dia_estudo").isin(C.HISTORICO)]
    hist = diario.groupby(level="subject")
    att = hist.agg(
        d1_d6_libre_media_mg_dl=("libre_media_mg_dl", "mean"),
        d1_d6_carboidratos_media_g=("carboidratos_g", "mean"),
        d1_d6_refeicoes_media=("refeicoes", "mean"),
        d1_d6_primeira_refeicao_mediana_min=("primeira_refeicao_min", "median"),
        d1_d6_ultima_refeicao_mediana_min=("ultima_refeicao_min", "median"),
        d1_d6_fitbit_mediana_kcal=("fitbit_kcal", "median"),
    )
    g = serie.groupby("subject")["libre_gl"]
    att["d1_d6_libre_desvio_mg_dl"] = g.std()
    medias = diario["libre_media_mg_dl"].unstack("dia_estudo").reindex(columns=list(C.HISTORICO))
    x = np.array(C.HISTORICO) - np.mean(C.HISTORICO)
    att["d1_d6_libre_tendencia_mg_dl_dia"] = medias.dot(x) / np.square(x).sum()
    # Atributos glicêmicos novos
    att["d1_d6_libre_mediana_mg_dl"] = g.median()
    att["d1_d6_libre_cv"] = g.std() / g.mean()
    no_alvo = serie["libre_gl"].between(*C.FAIXA_TIR).where(serie["libre_gl"].notna())
    att["d1_d6_tir_70_180"] = no_alvo.groupby(serie["subject"]).mean()
    noite = serie["timestamp"].dt.hour.between(C.HORAS_NOTURNAS[0], C.HORAS_NOTURNAS[1] - 1)
    att["d1_d6_libre_noturna_mg_dl"] = serie.loc[noite].groupby("subject")["libre_gl"].mean()
    return att[C.HISTORICO_BASICO + C.HISTORICO_GLICEMICO]


def padrao_pessoal(diario):
    """Média de D1–D6 de cada medida e quantos dias válidos a sustentam.

    Uma medida com menos de DIAS_MINIMOS_PADRAO dias válidos (ou padrão ≤ 0) é marcada como pouco
    confiável: o gene correspondente fica fixo no padrão e não é otimizado.
    """
    hist = diario.loc[diario.index.get_level_values("dia_estudo").isin(C.HISTORICO), C.MEDIDAS]
    g = hist.groupby(level="subject")
    padrao = g.mean()
    dias = g.count()
    confiavel = dias.ge(C.DIAS_MINIMOS_PADRAO) & padrao.gt(0)
    return padrao, dias, confiavel


def genes_futuros(diario):
    """15 genes observados (5 medidas × D7–D9) e o alvo (média Libre de D9)."""
    dias = diario.index.get_level_values("dia_estudo")
    chaves = pd.MultiIndex.from_product([C.FUTURO, C.MEDIDAS])
    genes = diario.loc[dias.isin(C.FUTURO), C.MEDIDAS].unstack("dia_estudo")
    genes = genes.swaplevel(axis=1).reindex(columns=chaves)
    genes.columns = C.GENES
    alvo = diario["libre_media_mg_dl"].unstack("dia_estudo").get(9)
    genes[C.ALVO] = alvo
    return genes


def montar_tabela(serie_9_dias, bio=None):
    """Tabela de treino: uma linha por participante com histórico, padrão, genes e alvo."""
    diario = totais_diarios(serie_9_dias)
    att = atributos_historicos(serie_9_dias, diario)
    padrao, dias, confiavel = padrao_pessoal(diario)
    tabela = att.join(padrao.add_prefix("padrao_")).join(dias.add_prefix("dias_validos_"))
    tabela = tabela.join(genes_futuros(diario))
    if bio is not None:
        ctx = bio.set_index("subject")
        cols = [c for c in ("hba1c", "grupo_hba1c", "age", "bmi", "gender") if c in ctx]
        tabela = tabela.join(ctx[cols])
    return tabela.sort_index(), diario
