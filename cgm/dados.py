"""Leitura, limpeza, cobertura e seleção de dias (Fase 1 do notebook 00)."""
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

NUMERICAS = ("libre_gl", "dexcom_gl", "hr", "calories_activity", "mets", "intensity", "steps",
             "calories", "carbs", "protein", "fat", "fiber", "sugar", "amount_consumed")
COLUNAS_ENTRADA = ("timestamp", "libre_gl", "meal_type", "carbs", "protein", "fat", "fiber")
COLUNAS_OPCIONAIS = ("calories_activity",)   # um arquivo oficial tem Steps no lugar; vira ausente


def normalizar_colunas(df):
    return df.rename(columns=lambda c: re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_"))


def preparar_serie(df, subject):
    """Padroniza uma série minuto a minuto no formato do CGMacros (arquivo ou entrada do usuário)."""
    df = normalizar_colunas(df.copy())
    df = df.drop(columns=["unnamed_0", "recordindex"], errors="ignore")
    faltando = [c for c in COLUNAS_ENTRADA if c not in df]
    if faltando:
        raise ValueError(f"Colunas obrigatórias ausentes: {faltando}")
    for nome in COLUNAS_OPCIONAIS:
        if nome not in df:
            df[nome] = np.nan
    df["subject"] = subject
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed", errors="raise")
    t = df["timestamp"]
    if t.isna().any() or t.ne(t.dt.floor("min")).any() or t.duplicated().any():
        raise ValueError(f"Timestamp ausente, fora da grade de minutos ou duplicado: {subject}")
    df["meal_type"] = (df["meal_type"].astype("string").str.strip().str.lower()
                       .replace({"": pd.NA, "snacks": "snack", "snack 1": "snack"}))
    for nome in NUMERICAS:
        if nome in df:
            df[nome] = pd.to_numeric(df[nome], errors="coerce")
    for sensor in ("libre_gl", "dexcom_gl"):
        if sensor in df:
            df[sensor] = df[sensor].where(df[sensor].between(*C.FAIXA_GLICOSE))
    df["data"] = df["timestamp"].dt.normalize()
    return df.sort_values("timestamp").reset_index(drop=True)


def carregar_participante(arquivo):
    arquivo = Path(arquivo)
    return preparar_serie(pd.read_csv(arquivo), arquivo.stem)


def carregar_bio(pasta=C.PASTA_CSV):
    bio = normalizar_colunas(pd.read_csv(Path(pasta) / "bio.csv"))
    bio["subject"] = bio["subject"].map("CGMacros-{:03d}".format)
    bio = bio.rename(columns={"a1c_pdl_lab": "hba1c"})
    bio["grupo_hba1c"] = pd.cut(bio["hba1c"], bins=[-np.inf, 5.7, 6.5, np.inf],
                                labels=C.GRUPOS, right=False)
    return bio


def carregar_coorte(pasta=C.PASTA_CSV, cache=True):
    """Lê todos os CSVs de participantes e guarda um Parquet por pasta de origem."""
    pasta = Path(pasta).expanduser().resolve()
    chave = sha256(str(pasta).encode()).hexdigest()
    arquivo_cache = C.PASTA_PROCESSADOS / f"series_limpas_{chave}.parquet"
    if cache and arquivo_cache.is_file():
        return pd.read_parquet(arquivo_cache)
    arquivos = sorted(pasta.glob("CGMacros-*/CGMacros-*.csv"))
    if not arquivos:
        raise FileNotFoundError(f"Nenhum CSV de participante em {pasta}.")
    series = pd.concat([carregar_participante(a) for a in arquivos], ignore_index=True)
    if cache:
        arquivo_cache.parent.mkdir(parents=True, exist_ok=True)
        series.to_parquet(arquivo_cache, index=False)
    return series


def cobertura_diaria(series):
    """Uma linha por participante e data, com datas sem registro preenchidas com zero."""
    contagens = series.groupby(["subject", "data"]).agg(
        minutos_registrados=("timestamp", "size"),
        minutos_libre=("libre_gl", "count"),
        refeicoes=("meal_type", "count"),
    )
    datas = [
        (s, d) for s, g in contagens.groupby(level="subject")
        for d in pd.date_range(g.index.get_level_values("data").min(),
                               g.index.get_level_values("data").max(), freq="D")
    ]
    diario = contagens.reindex(pd.MultiIndex.from_tuples(datas, names=["subject", "data"]),
                               fill_value=0).reset_index()
    diario["cobertura_libre"] = diario["minutos_libre"] / C.MINUTOS_DIA
    diario["falha_cgm"] = diario["cobertura_libre"].lt(C.COBERTURA_MINIMA)
    diario["falha_refeicoes"] = diario["refeicoes"].lt(C.REFEICOES_MINIMAS)
    diario["completo"] = ~(diario["falha_cgm"] | diario["falha_refeicoes"])
    return diario


def _sequencias(dias):
    """Tamanho acumulado da sequência de dias completos e consecutivos em cada data."""
    dias = dias.sort_values("data")
    quebra = ~dias["completo"] | dias["data"].diff().ne(pd.Timedelta(days=1))
    return dias, dias["completo"].astype(int).groupby(quebra.cumsum()).cumsum()


def primeira_janela(dias, n_dias):
    """Data inicial da primeira sequência de n_dias completos, ou NaT."""
    dias, corridas = _sequencias(dias)
    fins = dias.loc[corridas.eq(n_dias).to_numpy(), "data"]
    return fins.iloc[0] - pd.Timedelta(days=n_dias - 1) if not fins.empty else pd.NaT


def ultima_janela(dias, n_dias):
    """Data inicial da sequência de n_dias completos mais recente, ou NaT."""
    dias, corridas = _sequencias(dias)
    fins = dias.loc[corridas.ge(n_dias).to_numpy(), "data"]
    return fins.iloc[-1] - pd.Timedelta(days=n_dias - 1) if not fins.empty else pd.NaT


def janelas_coorte(diario):
    """Dois critérios de elegibilidade por participante.

    - elegivel_treino: nove dias completos e consecutivos (D1–D9, com D9 observado);
    - elegivel_inferencia: seis dias completos e consecutivos (D1–D6).
    Para quem é elegível ao treino, a janela de inferência é o D1–D6 da janela de treino.
    """
    linhas = []
    for subject, dias in diario.groupby("subject", sort=True):
        _, corridas = _sequencias(dias)
        d1_treino = primeira_janela(dias, C.DIAS_JANELA)
        d1_inf = d1_treino if pd.notna(d1_treino) else primeira_janela(dias, C.DIAS_HISTORICO)
        linhas.append({
            "subject": subject, "maior_sequencia": int(corridas.max()),
            "dias_completos": int(dias["completo"].sum()),
            "d1": d1_treino, "d1_inferencia": d1_inf,
        })
    janelas = pd.DataFrame(linhas)
    janelas["elegivel_treino"] = janelas["d1"].notna()
    janelas["elegivel_inferencia"] = janelas["d1_inferencia"].notna()
    return janelas


def numerar_dias(series, inicios, n_dias):
    """Mantém n_dias a partir de cada data inicial e numera dia_estudo = 1..n_dias.

    `inicios` é uma Series subject → data de D1.
    """
    inicios = inicios.dropna().rename("d1")
    limpo = series.merge(inicios, left_on="subject", right_index=True, how="inner")
    limpo["dia_estudo"] = (limpo["data"] - limpo["d1"]).dt.days + 1
    limpo = limpo.loc[limpo["dia_estudo"].between(1, n_dias)].drop(columns="d1")
    return limpo.sort_values(["subject", "timestamp"]).reset_index(drop=True)


def selecionar_entrada(serie, subject="entrada"):
    """Recorta D1–D6 de uma série de uma pessoa (inferência).

    Usa a sequência de seis dias completos mais recente, porque D7 deve vir logo depois de D6.
    Devolve (serie_d1_d6 ou None, informações de cobertura).
    """
    serie = preparar_serie(serie, subject)
    diario = cobertura_diaria(serie)
    d1 = ultima_janela(diario, C.DIAS_HISTORICO)
    info = {
        "datas_recebidas": int(diario["data"].nunique()),
        "dias_completos": int(diario["completo"].sum()),
        "cobertura": diario[["data", "cobertura_libre", "refeicoes", "completo"]],
    }
    if pd.isna(d1):
        return None, info
    return numerar_dias(serie, pd.Series({subject: d1}), C.DIAS_HISTORICO), info
