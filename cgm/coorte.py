"""Monta a coorte inteira a partir dos CSVs oficiais (usado pelo treino, notebook e app)."""
from dataclasses import dataclass

import pandas as pd

from . import config as C
from .atributos import montar_tabela
from .dados import carregar_bio, carregar_coorte, cobertura_diaria, janelas_coorte, numerar_dias


@dataclass
class Coorte:
    series: pd.DataFrame       # todas as linhas de minuto, todos os participantes
    bio: pd.DataFrame
    janelas: pd.DataFrame      # elegibilidade de treino e de inferência
    serie_9_dias: pd.DataFrame # D1–D9 de quem é elegível ao treino
    tabela: pd.DataFrame       # uma linha por participante elegível ao treino
    diario: pd.DataFrame       # totais por participante e dia_estudo


def preparar_coorte(pasta=C.PASTA_CSV, cache=True):
    series = carregar_coorte(pasta, cache=cache)
    bio = carregar_bio(pasta)
    janelas = janelas_coorte(cobertura_diaria(series)).merge(
        bio[["subject", "grupo_hba1c"]], on="subject", how="left")
    treino = janelas.loc[janelas["elegivel_treino"]].set_index("subject")["d1"]
    serie_9 = numerar_dias(series, treino, C.DIAS_JANELA)
    tabela, diario = montar_tabela(serie_9, bio)
    return Coorte(series, bio, janelas, serie_9, tabela, diario)


def serie_d1_d6(coorte, subject):
    """Linhas brutas de D1–D6 de um participante (janela de inferência)."""
    j = coorte.janelas.set_index("subject")
    if subject not in j.index or not j.at[subject, "elegivel_inferencia"]:
        raise KeyError(f"{subject} não tem seis dias completos e consecutivos.")
    d1 = j.at[subject, "d1_inferencia"]
    s = coorte.series
    return s.loc[s["subject"].eq(subject) & s["data"].between(d1, d1 + pd.Timedelta(days=5))]
