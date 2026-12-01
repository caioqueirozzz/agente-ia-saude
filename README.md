# Agente de planejamento D7–D9 (CGMacros)

O agente recebe seis dias de uma pessoa (D1–D6: glicose do Libre, refeições com macros e gasto do Fitbit) e devolve três planos para os três dias seguintes (D7–D9): Conservador, Equilibrado e Intenso. Cada plano vem com a redução da glicose média de D9 **prevista pelo modelo**, uma faixa de 80% da redução (incerteza do ajuste do modelo, bootstrap pareado) e uma explicação. O algoritmo genético aparece duas vezes: primeiro para escolher o modelo (neuroevolução e seleção de atributos), depois para montar os planos (NSGA-II).

Usamos o [CGMacros v1.0.0](https://doi.org/10.13026/3z8q-x658) (PhysioNet). As reduções são previsões de um modelo observacional treinado com 39 pessoas, não efeito causal nem orientação médica.

**Equipe:** Caio Figueiredo Molla de Queiroz e Roberto Saldanha Honorato Filho.

## Como rodar

**Entrega ao professor:** envie apenas [`Notebooks/projeto_completo_final.ipynb`](Notebooks/projeto_completo_final.ipynb). Ele inclui o código das cinco fases e as saídas da execução. Para reexecutá-lo fora do repositório, use as dependências indicadas no próprio notebook e ajuste `PASTA_CSV` para a pasta extraída do CGMacros v1.0.0 (com `bio.csv` e as subpastas dos participantes). Não são necessários `cgm/`, scripts, modelos ou resultados prontos. A neuroevolução roda por padrão; para omitir essa etapa demorada, use `RODAR_NEUROEVOLUCAO = False`.

É preciso **Python ≥ 3.11**, porque o pandas 3 exige essa versão. O arquivo `.python-version` fixa a 3.11, e testamos com a 3.11.2.

Para reproduzir os MAEs da neuroevolução, use **Python 3.11.2** e as versões exatas de `requirements.txt`. A reprodução com os CSVs oficiais usou NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1 e scikit-learn 1.9.1, com `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` no comando de neuroevolução. Versões diferentes podem selecionar arquiteturas diferentes.

```sh
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt          # requirements-dev.txt: + playwright, nbconvert, ipykernel
```

Os dados brutos não estão no Git. Baixe o CGMacros do PhysioNet e extraia os CSVs em `cgmacros/CGMacros/`, com uma pasta por participante e o `bio.csv`. Depois, na raiz do projeto:

```sh
.venv/bin/python -m pytest                            # 36 testes (os do app pulam sem models/ e data/entradas/)
.venv/bin/python scripts/rodar_neuroevolucao.py       # LOO aninhado da neuroevolução (~3 min em 16 núcleos)
.venv/bin/python scripts/rodar_selecao_linear.py      # AG de seleção de atributos do modelo linear (~8 s)
.venv/bin/python -m cgm.treinar_producao              # salva models/modelo_producao.joblib e modelo_alternativo.joblib
.venv/bin/python scripts/exportar_6_dias.py CGMacros-018
.venv/bin/python scripts/exportar_6_dias.py CGMacros-001   # exemplo extra do slide 8 (nunca visto: falta fibra de D9)
.venv/bin/python scripts/rodar_ajustes_fase3.py       # 2 × 3 objetivos, cardápio típico, Mahalanobis (~1,5 min)
.venv/bin/python scripts/rodar_rigor_ag.py            # sementes, linprog, varredura, cruzamentos (~5 min)
.venv/bin/python scripts/rodar_coorte.py              # agente nos 44 participantes (~35 s)
.venv/bin/streamlit run app.py                        # demonstração
.venv/bin/python scripts/capturar_app.py              # prints das abas em figuras/app_*.png (usa o Chrome do sistema)
```

Em um clone limpo, instale `requirements-dev.txt` e aponte `PASTA_CSV` na primeira célula do [notebook](Notebooks/00_projeto_completo.ipynb) para os CSVs extraídos, se não estiverem no caminho padrão. Também é possível definir `CGMACROS_CSV_DIR` antes de iniciar o kernel. O notebook usa `cgm/` e os resultados que já vêm no repositório e gera automaticamente os modelos locais e os artefatos necessários que faltarem. Use `RECALCULAR = True` para refazer todos os experimentos.

```sh
.venv/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1200 Notebooks/00_projeto_completo.ipynb
```

Para usar o agente direto no Python:

```python
import pandas as pd
from cgm.recomendador import recomendar
rec = recomendar(pd.read_csv("data/entradas/CGMacros-018_d1_d6.csv"), modo="quantidades")  # ou "cardapio"
print(rec.resumo())
```

## Como funciona

1. **Dados** (`cgm/dados.py`)
   - Um dia é válido com ≥ 80% dos minutos com Libre e ≥ 1 refeição registrada.
   - Para treinar, a pessoa precisa de 9 dias válidos seguidos e de todos os atributos. Para receber recomendação bastam 6 dias: são 44 pessoas.
   - Situação de cada pessoa em relação ao treino:
     - **no treino:** 39 casos completos, os únicos que entram em qualquer ajuste;
     - **elegível, mas sem atributos completos (o modelo não viu):** `CGMacros-001` (falta fibra de D9), `CGMacros-016` e `CGMacros-019` (faltam fibras de D7–D9) e `CGMacros-033` (falta Fitbit de D9);
     - **fora do treino:** `CGMacros-018`, que tem 8 dias seguidos. É a pessoa da demonstração. O `CGMacros-007` não tem nenhum dia válido.
2. **Atributos** (`cgm/atributos.py`)
   - O histórico de D1–D6 tem 8 atributos: média, desvio e tendência da glicose, carboidratos, refeições, horários e Fitbit.
   - Os genes são os 5 totais diários (carboidratos, proteínas, gorduras, fibras e Fitbit) em D7, D8 e D9, medidos como desvio relativo ao padrão da própria pessoa.
   - O alvo é a glicose média de D9.
3. **Modelo** (`cgm/modelos.py`, `cgm/neuro.py`)
   - Comparamos persistência, Ridge, linear com sinais, MLPs e ensemble em LOO. Onde há escolha, usamos LOO aninhado.
   - O modelo de produção é linear com sinais, com 100 membros de bootstrap, e usa só carboidratos de D7–D9 (ver Resultados).
4. **Otimizador** (`cgm/ag.py`, `cgm/nsga2.py`, `cgm/recomendador.py`)
   - O NSGA-II foi escrito à mão com NumPy e minimiza a glicose de D9 prevista e o esforço. Planos com previsão abaixo de 90 mg/dL são inviáveis nos dois modos.
   - Restrições: ±30% por medida e por dia, faixa P5–P95 do treino, energia diária a ±10% e plausibilidade por distância de Mahalanobis.
   - Os três planos saem da frente de Pareto:
     - Intenso: a maior redução;
     - Conservador: o menor esforço com ≥ 25% da maior redução;
     - Equilibrado: o joelho entre os dois.
5. **Cardápio** (`cgm/cardapio.py`)
   - No segundo modo, o cromossomo escolhe refeições reais que a pessoa registrou em D1–D6.
   - "Manter" é o cardápio típico: a combinação de uma refeição registrada por vaga cujos totais ficam mais perto do dia médio de D1–D6. Energia e carboidratos têm peso 2; proteína, gordura e fibra, peso 1. É uma busca exaustiva, sem otimizador: 1.065 combinações na mediana.
   - Quem costuma fazer mais refeições do que há vagas ganha uma segunda vaga de lanche.
   - O esforço é a fração de vagas trocadas.
6. **Explicação** (`cgm/explicar.py`)
   - Shapley exato por grupo (5 medidas ou 3 dias), restrições ativas e frases curtas por regra.
7. **App** (`app.py`)
   - Sete abas: Paciente, Preferências, Evolução ao vivo, Planos, Por quê?, Simulador "e se…" e Bastidores.
   - O app não desenha curva minuto a minuto do futuro: o modelo prevê só a média de D9.

**Vazamento:**
- A pessoa de teste nunca entra em escala, imputação, seleção, hiperparâmetros, neuroevolução nem limites do AG.
- Na inferência, nenhuma função do recomendador lê D7–D9.
- O intervalo de previsão usa resíduos das dobras externas.

## Resultados

### Previsão (LOO externo, 39 pessoas, `resultados/modelos_comparacao.csv`)

| Modelo | MAE (mg/dL) | RMSE (mg/dL) | Usa genes D7–D9 |
| --- | ---: | ---: | :---: |
| Persistência (D9 = média de D1–D6) | **9,18** | **14,32** | não |
| Ridge: histórico | 10,04 | 16,68 | não |
| Linear com sinais, 15 genes | 10,05 | 15,36 | sim |
| **Linear com sinais, seleção por AG (só carboidratos)** — produção | 9,54 | 14,85 | sim |
| Ridge: histórico + 15 genes | 11,23 | 16,78 | sim |
| Ensemble de 7 MLPs evoluídas — modelo alternativo do app | 11,51 | 18,45 | sim |
| MLP evoluída (neuroevolução) | 12,62 | 19,02 | sim |
| MLP fixa (8 ReLU, scikit-learn) | 14,09 | 19,19 | sim |
| MLP fixa Keras (versão 1, não reexecutada) | 15,21 | 20,19 | sim |

- **Nenhum modelo vence a persistência.** O de produção é o melhor entre os que usam o comportamento de D7–D9, que é o que o AG precisa para recomendar.
- **Otimismo da seleção** (`figuras/otimismo_selecao.png`): a MLP evoluída tinha MAE interno médio de 10,22 e externo de 12,62; o linear selecionado, 9,84 e 9,54.
- **Por que só carboidratos:**
  - a regra foi gravada antes de rodar: o modelo selecionado substitui o linear se ficar abaixo de 10,05;
  - carboidratos entraram em 100% das 39 dobras;
  - o desvio de carboidratos em D7 tem correlação de 0,44 com a mudança da glicose até D9, contra 0,05 em D9. Isso é inércia de comportamento, não fisiologia.

### Otimizador (`resultados/rigor_*.csv`)

20 sementes × 44 pessoas, AG de objetivo único (custo = glicose prevista + 10 × esforço) contra busca aleatória com o mesmo número de avaliações:

| Modelo | AG: % do ótimo | Busca aleatória: % do ótimo | Desvio-padrão do AG entre sementes | AG vence |
| --- | ---: | ---: | ---: | ---: |
| Linear com sinais, 15 genes | 99,7% | 76,6% | 0,014 mg/dL | 100% das execuções |
| Produção (só carboidratos) | 99,3% | 81,6% | 0,016 mg/dL | 100% das execuções |

*% do ótimo = (custo de manter − custo do método) / (custo de manter − custo do `linprog`), ou seja, a fração da melhora possível que o método alcança. Mediana entre pessoas da mediana entre sementes. O ótimo exato só existe porque o modelo é linear; no cardápio, que é combinatório, não há solver exato simples.*

- **Hiperparâmetros:**
  - população 16, mutação 0,2 e torneio 5 vieram da varredura com orçamento fixo de 2.000 avaliações: 99,73% do ótimo, contra 88,74% na pior configuração (`figuras/ag_varredura_heatmap.png`);
  - a varredura mede o otimizador sobre um modelo já treinado e não usa a glicose observada de ninguém, então não gera vazamento.
- **Estratégias simples** (mediana em 44 pessoas):

  | Estratégia | Redução prevista | Esforço |
  | --- | ---: | ---: |
  | Cortar 10% dos carboidratos | 2,97 mg/dL | 2,0% |
  | Busca aleatória | 8,09 mg/dL | 15,2% |
  | AG | 8,91 mg/dL | 5,7% |

- **Limite por gene:** com ±10%, ±20% e ±30%, o Intenso mediano prevê 3,0, 5,9 e 8,9 mg/dL (`figuras/ag_sensibilidade_limites.png`).
- **Cruzamento:**
  - no modo quantidades, o cruzamento por blocos diários venceu o aritmético em hipervolume em 32 de 44 pessoas;
  - no cardápio, em média só 0,034% dos candidatos sorteados ao acaso são viáveis, contra 89,3% da população final do NSGA-II com cruzamento por dia (mediana de 100%).
- **2 objetivos, não 3:**
  - a incerteza saiu dos objetivos porque, no modo quantidades, a correlação dela com o esforço nos pontos da frente é 0,95; no cardápio é 0,40, e mesmo assim preferimos uma fronteira 2D, que é mais fácil de explicar;
  - no cardápio, o hipervolume mediano com 2 objetivos é de 5,76, contra 6,24 com 3; 2 objetivos venceram em 7 de 31 pessoas (`resultados/fase3_objetivos_2x3.csv`);
  - a incerteza continua em cada plano como faixa de 80% da redução.
- **Mahalanobis:**
  - no modo quantidades, 0 de 193.920 avaliações violaram a restrição; os limites de ±30% seguram antes;
  - no cardápio, 1.320 de 193.920 candidatos avaliados violaram a restrição. Nenhum plano selecionado na ablação sem a restrição a violaria, mas a trajetória da busca pode mudar.

### O agente na coorte (`resultados/coorte_recomendacoes.csv`)

| Modo | Planos | "Manter" | Redução mediana C / E / I (mg/dL) | Tempo por pessoa |
| --- | ---: | ---: | --- | ---: |
| Quantidades | 32 | 12 (piso de 90 mg/dL) | 2,3 / 5,1 / 8,9 | 1,09 s |
| Cardápio | 29 | 15 (12 pelo piso, 3 sem plano que reduza) | 2,7 / 4,8 / 5,9 | 2,01 s |

- No cardápio, o Conservador mediano troca 1 refeição, o Equilibrado 2 e o Intenso 4. Nenhum dos 183 planos rotulados nos dois modos prevê D9 abaixo de 90 mg/dL.
- No modo quantidades, a faixa de 80% da redução tem largura mediana de 5,8 mg/dL, e o intervalo de previsão de 80% da glicose de cada cenário tem 34,0. A diferença vem do pareamento: manter e plano vêm do mesmo membro do bootstrap. A faixa da redução não inclui o erro do modelo comum aos dois cenários nem mede o efeito real.

### Exemplo: CGMacros-018

| Modo | Plano | Redução prevista | Faixa de 80% da redução | O que muda |
| --- | --- | ---: | ---: | --- |
| Quantidades | Conservador | 2,3 mg/dL | 0,9 a 3,6 | carboidratos de D7 −11% |
| Quantidades | Equilibrado | 5,4 mg/dL | 2,1 a 8,5 | carboidratos de D7 −25% |
| Quantidades | Intenso | 8,9 mg/dL | 4,4 a 13,5 | carboidratos −30% em D7 e D8, gordura +5% para segurar a energia |
| Cardápio | Conservador | 3,8 mg/dL | 1,5 a 6,0 | no lanche da tarde de D7, repetir o lanche do D1 (16 g de carboidrato em vez de 57 g) |

O cardápio completo e as explicações estão em [`resultados/exemplo_cardapio.md`](resultados/exemplo_cardapio.md), e as telas do app em `figuras/app_*.png`.

## Decisões

- **Persistência como referência.** Qualquer modelo precisa ser comparado com "D9 = média de D1–D6". Mostramos isso mesmo com o resultado contra nós.
- **Linear com sinais no otimizador.** O sinal forçado impede o AG de explorar efeitos implausíveis do tipo "comer mais carboidrato baixa a glicose". O ensemble de MLPs fica no app como modelo alternativo, com o MAE dele visível.
- **Piso de 90 mg/dL.** É uma restrição acadêmica sobre a previsão pontual de D9, não uma garantia clínica. Se manter já está no piso ou abaixo, o agente não sugere mudança. Se não encontra alternativa viável com redução, também não propõe um plano.
- **Dois nomes, duas faixas.**
  - A glicose de cada cenário tem um **intervalo de previsão de 80%**: resíduos do LOO externo mais a dispersão entre membros.
  - A redução tem uma **faixa de 80% da redução (incerteza do ajuste do modelo, bootstrap pareado)**: para cada membro do bootstrap, manter − plano. O erro comum aos dois cenários cancela.
  - A faixa da redução não inclui o erro do modelo comum aos dois cenários nem mede o efeito real.
- **Cardápio típico como "manter".**
  - No cardápio, o esforço conta refeições trocadas, e o cardápio típico é escolhido em conjunto para ficar perto do dia médio.
  - A diferença que sobra fica em `resultados/cardapio_tipico_vs_dia_medio.csv`. A energia difere em mediana 2,5% em valor absoluto; em 4 pessoas passa de 10%, e o app avisa.
  - Em 2 pessoas o cardápio não cobre todas as refeições do dia.
  - O "manter" do cardápio prevê em mediana +0,37 mg/dL em relação ao do modo quantidades, e as mesmas 12 pessoas ficam abaixo do piso nos dois modos.
- **Sementes e versões fixas.** A semente é 42 e as versões estão em `requirements.txt` e nos JSON de `resultados/`.

## O que não deu para fazer

- **Validar a recomendação de verdade.** Não há contrafactual: ninguém seguiu os planos. Tudo o que medimos é a qualidade da previsão (LOO) e do otimizador (gap até o `linprog`).
- **Usar proteína, gordura, fibra e Fitbit.** O modelo de produção só enxerga carboidratos, porque os outros genes pioraram o LOO externo.
- **Vencer a persistência.** Nenhum modelo com genes de D7–D9 ficou abaixo de 9,18 mg/dL.
- **Usar fotos das refeições e microbioma.** Ficaram de fora.
- **Ter um solver exato para o cardápio.** É combinatório; comparamos o NSGA-II só com a busca aleatória.
- **Fazer uma neuroevolução maior.** O orçamento foi limitado pelo tempo (população 10, 8 gerações); com 39 pessoas, mais busca tende a aumentar o otimismo.

## Estrutura

```
cgm/            pacote: dados, atributos, modelos, neuro, ag, nsga2, cardapio, plausibilidade, explicar, recomendador
app.py          demonstração em Streamlit
scripts/        execuções pesadas que gravam resultados/ e figuras/
resultados/     CSV e JSON gerados pelos scripts (no Git)
figuras/        gráficos e prints do app (no Git)
tests/          testes com dados sintéticos e do caminho da demonstração
docs/           roteiro da apresentação, perguntas da defesa e histórico da versão 1
Notebooks/      00_projeto_completo.ipynb; versao_1/ guarda os notebooks da versão anterior
```

Dados brutos e processados (`cgmacros/`, `data/`) e modelos treinados (`models/`) ficam fora do Git.

## Histórico

A primeira versão (MLP Keras, AG de objetivo único, cinco notebooks) está em [`docs/historico_versao_1.md`](docs/historico_versao_1.md) e em [`Notebooks/versao_1/`](Notebooks/versao_1/), mantida para registro.
