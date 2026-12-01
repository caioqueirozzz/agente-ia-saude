"""Constantes do projeto. Valores herdados do notebook 00 (Fases 1–4)."""
import os
from math import ceil
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
PASTA_CSV = Path(os.environ.get("CGMACROS_CSV_DIR", RAIZ / "cgmacros" / "CGMacros")).expanduser()
PASTA_PROCESSADOS = RAIZ / "data" / "processed"
PASTA_MODELOS = RAIZ / "models"
PASTA_ENTRADAS = RAIZ / "data" / "entradas"

SEMENTE = 42

# Limpeza e janela
MINUTOS_DIA = 24 * 60
DIAS_JANELA = 9
DIAS_HISTORICO = 6
HISTORICO = tuple(range(1, DIAS_HISTORICO + 1))
FUTURO = (7, 8, 9)
COBERTURA_MINIMA = 0.80
COBERTURA_FITBIT_MINIMA = 0.80
MINUTOS_FITBIT = ceil(COBERTURA_FITBIT_MINIMA * MINUTOS_DIA)
REFEICOES_MINIMAS = 1
FAIXA_GLICOSE = (40, 400)
FAIXA_FIBRA = (0, 176)
GRUPOS = ["Saudável", "Pré-diabetes", "Diabetes tipo 2"]

# Comportamentos e genes
MEDIDAS = ["carboidratos_g", "proteinas_g", "gorduras_g", "fibras_g", "fitbit_kcal"]
MACROS = MEDIDAS[:4]
ROTULOS = dict(zip(MEDIDAS, ["Carboidratos (g)", "Proteínas (g)", "Gorduras (g)",
                             "Fibras (g)", "Fitbit (kcal)"]))
GENES = [f"d{dia}_{medida}" for dia in FUTURO for medida in MEDIDAS]
DIAS_MINIMOS_PADRAO = 3   # dias válidos para confiar no padrão de uma medida

# Atributos
BASE = "d1_d6_libre_media_mg_dl"
ALVO = "d9_libre_media_mg_dl"
HISTORICO_BASICO = [
    BASE, "d1_d6_libre_desvio_mg_dl", "d1_d6_libre_tendencia_mg_dl_dia",
    "d1_d6_carboidratos_media_g", "d1_d6_refeicoes_media",
    "d1_d6_primeira_refeicao_mediana_min", "d1_d6_ultima_refeicao_mediana_min",
    "d1_d6_fitbit_mediana_kcal",
]
HISTORICO_GLICEMICO = [
    "d1_d6_libre_mediana_mg_dl", "d1_d6_libre_cv", "d1_d6_tir_70_180",
    "d1_d6_libre_noturna_mg_dl",
]
FAIXA_TIR = (70, 180)
HORAS_NOTURNAS = (0, 6)   # [0h, 6h)

# Modelo linear com sinais (Fase 4 antiga)
ALPHA_LINEAR = 10.0
SINAIS = np.tile([1, 1, 1, -1, -1], len(FUTURO))
N_BOOTSTRAP_LINEAR = 100

# Domínio de busca
DESVIO_MAXIMO = 0.30
DESVIO_ENERGIA = 0.10
QUANTIS = (0.05, 0.95)
PESOS_ENERGIA = np.array([4.0, 4.0, 9.0, 0.0, 0.0])
PENALIDADE_DESVIO = 10.0

# AG (quantidades, objetivo único). População, mutação e torneio: melhor configuração da varredura
# com orçamento fixo (resultados/rigor_varredura.csv). A varredura mede a OTIMIZAÇÃO (% do ótimo do
# linprog) sobre um modelo já treinado, não a previsão; por isso não gera vazamento.
POPULACAO = 16
GERACOES = 200            # máximo; para antes por estagnação
PACIENCIA_AG = 30         # gerações sem melhora > TOLERANCIA_AG no melhor custo
TOLERANCIA_AG = 0.01
EFEITO_NULO = 1e-6        # |efeito| abaixo disso: gene sem efeito no modelo
ELITES = 2
TORNEIO = 5
TAXA_MUTACAO = 0.20
ESCALA_MUTACAO = 0.10

# NSGA-II (Fase 3): objetivos = glicose prevista e esforço, nos dois modos. A incerteza da
# redução (desvio-padrão entre membros do bootstrap) foi o 3º objetivo; saiu porque acompanha o esforço
# (correlação na frente em resultados/fase3_correlacao_incerteza.csv) e porque uma fronteira 2D é mais
# fácil de explicar. Continua na saída como faixa de 80% da redução de cada plano. Comparação 2 × 3 objetivos:
# resultados/fase3_objetivos_2x3.csv.
N_OBJETIVOS_NSGA = 2
# Nomes das faixas (app, resumo, README): a glicose de cada cenário tem um intervalo de previsão; a
# redução tem uma faixa que mede só a incerteza do ajuste (bootstrap pareado).
NOME_INTERVALO = "intervalo de previsão de 80%"
NOME_FAIXA_REDUCAO = "faixa de 80% da redução (incerteza do ajuste do modelo, bootstrap pareado)"
AVISO_FAIXA_REDUCAO = ("A faixa da redução não inclui o erro do modelo comum aos dois cenários nem mede o "
                       "efeito real.")
PISO_GLICOSE = 90.0       # hipótese acadêmica: planos com previsão menor são inviáveis
POPULACAO_NSGA = 60
GERACOES_NSGA = 100
TAXA_MUTACAO_NSGA = 0.20
CRUZAMENTO_QUANTIDADES = "blocos"   # troca dias inteiros; venceu o aritmético em hipervolume
                                     # em 32/44 pessoas (resultados/rigor_cruzamento.csv)
FRACAO_CONSERVADOR = 0.25  # conservador: menor esforço com ≥ 25% da maior redução da frente
REDUCAO_MINIMA = 0.1      # mg/dL; abaixo disso a frente não traz redução e recomendamos manter
