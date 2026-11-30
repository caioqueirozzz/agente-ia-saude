# Agente de IA para recomendação em saúde

O projeto usa o [CGMacros v1.0.0](https://doi.org/10.13026/3z8q-x658). O enunciado pede usar os dados de seis dias (**D1–D6**) para recomendar um comportamento para os três dias seguintes (**D7–D9**), com o objetivo de reduzir a glicose em **D9**. Comparamos uma rede neural MLP com referências simples e usamos um modelo linear com restrições de sinal para pontuar os planos explorados por um algoritmo genético. A redução estimada não é evidência de efeito clínico.

Os notebooks das cinco fases ficam em [`Notebooks/`](Notebooks/).

## Fase 1: Limpeza dos dados

### Resumo do que foi feito

- Verificamos o SHA-256 do ZIP oficial, extraímos os CSVs e unimos os dados de `bio.csv` às séries pelo identificador do participante.
- O [notebook da Fase 1](Notebooks/01_limpeza_dados.ipynb) calcula a cobertura diária por sensor, conta as refeições registradas e mostra a lista de participantes elegíveis, as datas selecionadas e o mapa de cobertura.
- **43 de 45 participantes** passaram na regra inicial: 14 saudáveis, 15 com pré-diabetes e 14 com diabetes tipo 2. O arquivo `data/processed/cgmacros_d1_d9.parquet` contém **557.115 linhas** de **387 dias-participante**.
- **Exclusões:** `CGMacros-007` não atingiu a cobertura mínima do Libre em nenhuma das oito datas registradas; `CGMacros-018` teve uma sequência máxima de oito dias válidos.

A sensibilidade abaixo mantém o mínimo de uma refeição registrada por dia. Na última coluna, ambos os sensores precisam cumprir o limiar no mesmo dia.

| Cobertura mínima por sensor | Só Libre | Libre e Dexcom |
| --- | ---: | ---: |
| 70% | 43 | 42 |
| 80% | 43 | 42 |
| 90% | 42 | 41 |

Para reproduzir a fase, coloque os CSVs oficiais extraídos em `cgmacros/CGMacros/` e, na raiz do projeto, execute:

```sh
jupyter nbconvert --to notebook --execute --inplace Notebooks/01_limpeza_dados.ipynb
```

### Decisões tomadas

- **Definição de dia válido:** pelo menos 80% dos 1.440 minutos do dia com glicose válida no Libre (1.152 minutos) e pelo menos uma refeição registrada. Esse critério não exige que todos os campos estejam preenchidos.
- **Janela D1–D9:** usamos a primeira janela de nove dias de calendário consecutivos que cumpre a regra. Dias faltantes interrompem a sequência; não imputamos valores nem criamos linhas para preencher lacunas.
- **Sensor principal:** o Libre tem menos valores ausentes nas séries publicadas, o que preserva mais janelas. No critério inicial, Dexcom e frequência cardíaca são auditados, mas não obrigatórios. O Dexcom também foi usado na análise de sensibilidade.
- **Padronização:** normalizamos cabeçalhos e rótulos de lanche, removemos colunas auxiliares de índice e mantivemos `Intensity`, `METs` e `Steps` separados; não presumimos equivalência de unidades. Valores de glicose fora da faixa do dicionário foram tratados como ausentes.
- **Grupos do estudo:** usamos a HbA1c de `bio.csv`: abaixo de 5,7% (saudável), de 5,7% a menos de 6,5% (pré-diabetes) e a partir de 6,5% (diabetes tipo 2).
- **Escopo e versionamento:** fotos e microbioma não são usados nesta fase. O ZIP, os dados extraídos e o Parquet ficam fora do Git.

## Fase 2: Atributos e comportamento

### Resumo do que foi feito

- O [notebook da Fase 2](Notebooks/02_atributos.ipynb) transforma as séries da Fase 1 em **43 linhas, uma por participante**. A tabela separa os atributos de D1–D6, o contexto basal (HbA1c e grupo), o comportamento observado em D7–D9 e o alvo: **média do Libre em D9 (mg/dL)**.
- O histórico reúne média, desvio-padrão e tendência da glicose; médias diárias de carboidratos e refeições; medianas dos horários da primeira e da última refeição; e mediana do gasto Fitbit com uma flag de cobertura.
- O notebook gera gráficos descritivos e exporta `fase2_dataset.parquet`, `fase2_dataset.csv` e `fase2_limites_comportamento.csv` em `data/processed/`. Os arquivos ficam fora do Git. Ainda não há modelo treinado nem recomendação.

Para reproduzir após executar a Fase 1, rode na raiz do projeto:

```sh
jupyter nbconvert --to notebook --execute --inplace Notebooks/02_atributos.ipynb
```

### Decisões tomadas

- **Opção A, escolhida pelo usuário:** cinco totais por dia em D7, D8 e D9 — carboidratos, proteínas, gorduras, fibras e calorias Fitbit —, formando **15 genes**. Usamos os macros registrados nas refeições sem multiplicar por `Amount Consumed`, pois há ausências e valores fora da escala percentual.
- **Fibras:** valores fora de 0–176 g por refeição viram ausentes, conforme a faixa do dicionário. Se uma refeição registrada não tiver fibra válida, o total daquele dia também fica ausente: somar só as refeições válidas subestimaria o valor. Não substituímos por zero nem removemos participantes.
- **Atividade:** somamos as calorias Fitbit dos minutos disponíveis quando há ao menos 80% de cobertura no dia; abaixo disso, o total fica ausente. Não extrapolamos minutos faltantes. O valor é uma estimativa de gasto do relógio, não uma prescrição de exercício.
- **Limites para a busca:** registramos mínimo, máximo e percentis 5 e 95 de cada gene como referências dos dados observados, não como limites clínicos. Com **43 participantes e 15 genes**, combinações válidas isoladamente podem não ter suporte em conjunto. A etapa de avaliação deve recalcular os limites apenas com os dados de treino e a busca deve evitar combinações sem suporte.

## Fase 3: Previsão com MLP

### Resumo do que foi feito

- O [notebook da Fase 3](Notebooks/03_previsao_mlp.ipynb) compara persistência, Ridge e uma MLP Keras. Ridge e MLP são avaliadas com e sem os 15 genes. O notebook inclui curvas de aprendizagem e um diagnóstico de como a rede reage a mudanças nos genes de carboidratos e calorias Fitbit.
- A MLP com 15 genes foi ajustada nos 39 casos completos e exportada em `models/fase3_mlp.keras`. A ordem das entradas fica em `models/fase3_mlp_entradas.json`. O modelo recebe valores nas unidades originais e devolve a glicose esperada de D9 em mg/dL. Ambos são gerados localmente, fora do Git.

| Modelo (39 casos completos) | MAE (mg/dL) | RMSE (mg/dL) |
| --- | ---: | ---: |
| Persistência | **9,18** | **14,32** |
| Ridge: histórico | 10,04 | 16,68 |
| Ridge: histórico + 15 genes | 11,23 | 16,78 |
| MLP: histórico | 11,62 | 17,35 |
| MLP: histórico + 15 genes | 15,21 | 20,19 |

Neste teste, **a persistência teve o menor erro** e acrescentar os 15 genes piorou a previsão em Ridge e na MLP. Com imputação nos 43 participantes, a MLP com genes ainda teve MAE de 13,58 mg/dL, contra 8,88 da persistência na mesma coorte. A sensibilidade também foi um alerta: por exemplo, aumentar isoladamente os carboidratos de D8 reduziu a estimativa em 81% dos pontos examinados. O modelo exportado é útil para uma demonstração exploratória, mas esses resultados não sustentam ranquear planos como recomendações confiáveis.

Para reproduzir após a Fase 2, com TensorFlow CPU instalado (`python -m pip install tensorflow-cpu==2.20.0` no Linux usado aqui), execute:

```sh
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 Notebooks/03_previsao_mlp.ipynb
```

### Decisões tomadas

- **Coorte principal:** conforme a escolha do usuário, comparamos todos os modelos nos **39 casos completos**. A imputação pela mediana nos 43 participantes é apenas um teste extra, com medianas calculadas somente no treino.
- **Validação por participante:** o teste deixa uma pessoa de fora a cada rodada. A MLP escolhe o número de épocas com validação interna e depois é ajustada novamente em todo o treino daquela dobra. Nenhum ajuste de escala, imputação ou parada usa dados do teste.
- **Alvo e arquitetura:** aprendemos a diferença em relação à média do Libre de D1–D6, que é a referência de persistência. Somamos essa média de volta para avaliar MAE e RMSE em mg/dL. A MLP tem oito neurônios ReLU, regularização L2 e saída linear. Não usamos o ID, a flag de Fitbit constante, a HbA1c ou seu grupo como entrada na comparação principal.
- **Limite de interpretação:** a validação usa comportamentos registrados, não um ensaio das recomendações. A sensibilidade a genes é um diagnóstico do modelo, não uma relação causal. O artefato é um protótipo para a próxima fase, não uma orientação em saúde.

## Fase 4: Algoritmo genético

### Resumo do que foi feito

- O [notebook da Fase 4](Notebooks/04_algoritmo_genetico.ipynb) ajusta uma regressão linear regularizada com sinais restritos. Na validação **deixando uma pessoa de fora** nos 39 casos completos, obteve **MAE de 10,05 e RMSE de 15,36 mg/dL**. Superou a MLP com genes (15,21 e 20,19), mas não a persistência (9,18 e 14,32). Sete dos 15 coeficientes ficaram exatamente zero no ajuste final: proteínas de D7–D9, gorduras de D7/D9 e fibras e Fitbit de D8.
- O algoritmo genético usa seleção por torneio, elitismo, cruzamento aritmético e mutação gaussiana. Comparado com a busca aleatória, parte da mesma população e usa **752 avaliações por método por pessoa**. Com os limites ampliados, obteve menor custo nos **42 casos pesquisáveis**. A redução prevista mediana frente a manter o padrão foi **11,51 mg/dL** no AG e **9,47 mg/dL** na busca aleatória; são diferenças entre previsões, não reduções observadas.
- Exportamos `fase4_planos_exploratorios.csv` (uma linha por participante e dia D7–D9) e `fase4_comparacao_buscas.csv` (resultados dos dois métodos) em `data/processed/`, fora do Git. `CGMacros-019` ficou sem alternativa por não ter dia histórico com total válido de fibra.

| Limites relativos ao padrão pessoal | Casos pesquisáveis | Vitórias do AG por custo | Redução mediana prevista (AG) | Redução mediana prevista (aleatória) |
|---|---:|---:|---:|---:|
| ±30% por gene e ±10% de energia (padrão atual) | 42/43 | 42/42 | 11,51 mg/dL | 9,47 mg/dL |
| ±15% por gene e ±5% de energia (execução anterior) | 42/43 | 42/42 | 5,76 mg/dL | 4,75 mg/dL |

Para reproduzir, mantenha os artefatos das fases 1 e 2 e as saídas do notebook da Fase 3. O leitor da tabela HTML da Fase 3 usa `lxml`. Na raiz, execute:

```sh
jupyter nbconvert --to notebook --execute --inplace Notebooks/04_algoritmo_genetico.ipynb
```

### Decisões tomadas

- **Modelo revisado antes da busca:** aprendemos D9 menos a média do Libre de D1–D6. Os 15 genes são desvios relativos às médias pessoais de D1–D6. Os coeficientes de carboidratos, proteínas e gorduras são não negativos; os de fibras e Fitbit, não positivos. O histórico não tem restrição de sinal e não impusemos pesos diferentes por dia. Os sinais são hipóteses do modelo, não efeitos clínicos.
- **Limites experimentais:** a pedido do usuário, ampliamos o desvio permitido de cada gene para **±30% do padrão pessoal**, mantendo a interseção com **P5–P95 da mesma medida em D7–D9**, calculado apenas no treino. Agrupamos os três dias ao calcular esses percentis: limites separados por dia, especialmente para proteína, deixavam poucas interseções viáveis com os padrões pessoais. O modelo continua distinguindo os três dias.
- **Energia e penalidade:** ampliamos o limite da energia diária aproximada (`4 × carboidratos + 4 × proteínas + 9 × gorduras`) para **±10%** do padrão histórico. O custo é a glicose prevista mais 10 vezes a média dos desvios relativos absolutos. Se o custo não melhorar ou faltar domínio viável, não propomos mudança. Fitbit é gasto estimado, não uma prescrição de exercício.
- **Plausibilidade:** todos os 42 planos selecionados excederam pelo menos um dos limites anteriores. Houve dias com redução de energia de até 10% e genes que atingiram 30% de desvio. Os percentis restringem cada medida isoladamente, mas não garantem que as combinações tenham sido observadas nem que sejam adequadas à saúde.
- **Sem vazamento na simulação:** quando o participante pertence aos 39 casos completos, sua pontuação e seus limites vêm da dobra em que ficou de fora. As outras pessoas não foram usadas para ajustar o modelo. Restrições e melhor fitness não validam efeito causal nem tornam os cenários apropriados para uso em saúde.

## Fase 5: Resultados e conclusão

### Resumo do que foi feito

- O [notebook da Fase 5](Notebooks/05_resultados_conclusao.ipynb) reúne a avaliação dos modelos, as distribuições das reduções simuladas, as mudanças por gene e dia, e um exemplo de plano D7–D9 por grupo. A persistência teve o menor MAE (9,18 mg/dL em 39 casos); o AG venceu a busca aleatória por custo nos 42 casos pesquisáveis, o que não significa que previu melhor a glicose observada.
- Entre os participantes com alternativa simulada, a redução mediana prevista foi de **11,83 mg/dL** no grupo saudável (13/14 com alternativa), **11,11 mg/dL** em pré-diabetes (15/15) e **11,46 mg/dL** em diabetes tipo 2 (14/14). As mudanças medianas mais próximas dos limites foram carboidratos em D7 (−29,96%) e D8 (−29,21%) e Fitbit em D7 (+29,62%).
- A função `recomendar(participante)` consulta os artefatos da coorte e retorna o padrão de D1–D6, o plano simulado de D7–D9 e a previsão de D9, ou o status de abstenção. Não executa nova busca nem extrapola para pessoas fora da coorte.

### Decisões tomadas

- **Comparações separadas:** os erros de previsão usam D9 observado; as reduções por plano comparam previsões do mesmo modelo. Mantivemos os limites atuais (±30% por gene e ±10% de energia), com a execução anterior (±15% e ±5%) como análise de sensibilidade.
- **Grupos e exemplos:** mostramos quantos participantes tinham uma alternativa em cada grupo e escolhemos o exemplo mais próximo da mediana do grupo, não o de maior ganho. As diferenças entre grupos são descritivas.
- **Limites e próximos passos:** os macros foram registrados, não medidos como consumo; a amostra é pequena e não há contrafactual observado. Mais dados, validação externa, índice glicêmico e avaliação separada de fotos e microbioma são extensões possíveis. Qualquer uso clínico exigiria avaliação prospectiva com supervisão profissional.

## Como executar

**Pacote `cgm/` e app (branch `agente-planejamento`):** testado com Python 3.11.2 e as versões de `requirements.txt`.

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest                           # testes (os do app pulam sem models/ e data/entradas/)
.venv/bin/python scripts/rodar_neuroevolucao.py      # Fase 2: LOO aninhado (~3 min em 16 núcleos)
.venv/bin/python scripts/rodar_selecao_linear.py     # seleção de atributos do modelo linear por AG
.venv/bin/python -m cgm.treinar_producao             # salva models/modelo_producao.joblib e modelo_alternativo.joblib
.venv/bin/python scripts/exportar_6_dias.py CGMacros-018   # gera data/entradas/CGMacros-018_d1_d6.csv
.venv/bin/python scripts/rodar_ajustes_fase3.py      # correlação incerteza × esforço e ablação de Mahalanobis
.venv/bin/python scripts/rodar_rigor_ag.py           # Fase 3C: sementes, linprog, varredura (~5 min)
.venv/bin/streamlit run app.py                       # demonstração
.venv/bin/python scripts/capturar_app.py             # prints de cada aba em figuras/app_*.png (usa o Chrome do sistema)
```

```python
import pandas as pd
from cgm.recomendador import recomendar
rec = recomendar(pd.read_csv("data/entradas/CGMacros-018_d1_d6.csv"), modo="quantidades")  # ou "cardapio"
print(rec.resumo())
```

**Rigor do AG de recomendação.** 20 sementes × 44 pessoas, AG de objetivo único (custo = glicose de D9 prevista + 10 × esforço) contra busca aleatória com o mesmo número de avaliações (`resultados/rigor_sementes_resumo.csv`).

| Modelo | AG: % do ótimo | Busca aleatória: % do ótimo | Desvio-padrão do AG entre sementes | AG vence |
| --- | ---: | ---: | ---: | ---: |
| Linear com sinais, 15 genes (antigo) | 99,7% | 76,6% | 0,014 mg/dL | 100% das execuções |
| Produção: linear com sinais, só carboidratos | 99,3% | 81,6% | 0,016 mg/dL | 100% das execuções |

*% do ótimo = (custo de manter − custo do método) / (custo de manter − custo do `linprog`), ou seja, a fração da melhora possível no custo que o método alcança. Mediana entre pessoas da mediana entre sementes. O ótimo exato só existe porque o modelo é linear; no modo cardápio não há solver exato simples.*

**Hiperparâmetros do AG.** População 16, mutação 0,2 e torneio 5 vieram da varredura com orçamento fixo (`figuras/ag_varredura_heatmap.png`). A varredura mede o otimizador (% do ótimo do `linprog` sobre um modelo já treinado), não a previsão: ela não usa a glicose observada de ninguém e por isso não gera vazamento.

**Versão para entrega:** abra o [notebook completo](Notebooks/00_projeto_completo.ipynb) e preencha os campos de identificação. Ele executa as cinco fases em ordem a partir dos CSVs oficiais, sem depender dos outros notebooks nem de artefatos intermediários. Por padrão, lê `cgmacros/CGMacros/`; ajuste `PASTA_CSV` na primeira célula se os dados estiverem em outro local.

```sh
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 Notebooks/00_projeto_completo.ipynb
```

**Versão por fase:** use um ambiente Python com Jupyter/nbconvert, NumPy, pandas, PyArrow, Matplotlib, scikit-learn, SciPy, TensorFlow CPU e lxml. Execute os notebooks na ordem abaixo, preservando as saídas e os artefatos em `data/processed/`. Use o mesmo comando acima, substituindo o caminho pelo notebook de cada fase.

1. [Limpeza dos dados](Notebooks/01_limpeza_dados.ipynb)
2. [Atributos e comportamento](Notebooks/02_atributos.ipynb)
3. [Previsão com MLP](Notebooks/03_previsao_mlp.ipynb)
4. [Algoritmo genético](Notebooks/04_algoritmo_genetico.ipynb)
5. [Resultados e conclusão](Notebooks/05_resultados_conclusao.ipynb)
