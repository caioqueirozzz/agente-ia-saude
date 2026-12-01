# Roteiro da apresentação (12 slides, ~14 min 45 s)

Todos os números vêm de `resultados/`. O plano B da demonstração são os prints em `figuras/app_*.png`.

**Divisão da fala:**
- **Caio:** slides 1–6 (problema, dados, modelos e o AG da aula);
- **Roberto:** slides 7–11 (NSGA-II, demonstração, explicação, rigor, limitações);
- **Conclusão** (slide 12) a dois.

| Slide | Quem | Tempo |
| --- | --- | ---: |
| 1. O problema | Caio | 0:45 |
| 2. Dados e limpeza | Caio | 1:00 |
| 3. A rede neural perdeu para a persistência | Caio | 1:30 |
| 4. O AG também escolheu os atributos do linear | Caio | 1:15 |
| 5. AG da aula → nosso código | Caio | 1:30 |
| 6. Por que AG para recomendar? | Caio | 1:00 |
| 7. NSGA-II e os três planos | Roberto | 1:15 |
| 8. Demonstração ao vivo com o 018 | Roberto | 3:00 |
| 9. Explicação por Shapley | Roberto | 1:00 |
| 10. Rigor | Roberto | 1:15 |
| 11. Limitações | Roberto | 0:45 |
| 12. Conclusão | Caio e Roberto | 0:30 |
| **Total** | | **14:45** |

Caio fala ~7 min e Roberto ~7 min 15 s. A demonstração é o ponto de risco: se passar de 3 min, abrir os prints em vez de esperar o app.

---

## 1. O problema — *Caio* (0:45)

- Entrada: seis dias de uma pessoa (D1–D6), com glicose do Libre, refeições com macros e gasto do Fitbit.
- Saída: um plano para D7–D9 que reduza a **glicose média de D9 prevista pelo modelo**, em três versões (Conservador, Equilibrado e Intenso), cada uma com a faixa de 80% da redução (incerteza do ajuste do modelo, bootstrap pareado) e uma explicação.
- Aviso único: é uma previsão de um modelo observacional com 39 pessoas, não efeito causal nem orientação médica.

## 2. Dados e limpeza — *Caio* (1:00)

- CGMacros v1.0.0: 45 participantes.
- Dia válido: ≥ 80% dos minutos com Libre e ≥ 1 refeição.
- Treino: 9 dias válidos seguidos, 43 pessoas, 39 com todos os atributos.
- Inferência: 6 dias, 44 pessoas.
- O `CGMacros-018` tem 8 dias seguidos: fica fora do treino e vira a nossa demonstração.
- Genes: 5 totais diários × D7–D9, medidos como desvio em relação ao dia médio da própria pessoa.

## 3. A rede neural perdeu para a persistência — *Caio* (1:30)

Figuras: `figuras/neuro_modelos_mae.png` e `figuras/otimismo_selecao.png`.

- No último slide, o professor sugeriu usar AG para otimizar uma rede neural: **fizemos e medimos**.
- Neuroevolução: o AG escolhe grupos de atributos, neurônios, camadas, regularização e ativação, avaliado com LOO aninhado (39 × 5-fold).
- A persistência (D9 = média de D1–D6) tem MAE de **9,18 mg/dL**. Nenhum modelo a vence.
- **Otimismo:**
  - por dentro, a MLP evoluída parecia boa (MAE interno médio de **10,2**);
  - por fora, deu **12,6**;
  - o ensemble de 7 redes deu 11,5.
- O resultado negativo conta a favor: sem o LOO aninhado, teríamos reportado 10,2.

## 4. O AG também escolheu os atributos do modelo linear — *Caio* (1:15)

- Modelo linear com sinal forçado: carboidrato, proteína e gordura só podem subir a glicose; fibra e Fitbit só podem baixar.
- AG de seleção de atributos com LOO aninhado. A regra foi gravada antes de rodar: o modelo selecionado substitui o linear se ficar abaixo de 10,05.
- Resultado: MAE externo de **9,54**, então ele substitui. Ficou **só carboidratos** de D7–D9, escolhidos em 100% das dobras.
- Por dentro 9,84, por fora 9,54: sem otimismo.
- Correlação com a mudança da glicose: carboidratos de D7 0,44, de D9 0,05. É inércia de comportamento, não fisiologia.

## 5. AG da aula → nosso código — *Caio* (1:30)

Os mesmos conceitos dos slides do professor, nos três AGs do projeto. O código fica em `cgm/ag.py` (operadores), `cgm/neuro.py`, `scripts/rodar_selecao_linear.py`, `cgm/nsga2.py`, `cgm/recomendador.py` e `cgm/cardapio.py`. Tudo foi escrito à mão com NumPy, sem DEAP nem pymoo.

| Conceito da aula | Neuroevolução (MLP) | Seleção do linear | NSGA-II: quantidades / cardápio |
| --- | --- | --- | --- |
| **População** | 10 arquiteturas | 10 máscaras | 60 planos |
| **Cromossomo** | misto, 11 números: 7 bits de grupos, neurônios (2–16), camadas (1–2), log₁₀ α (−4 a 1), bit de ativação | 6 bits: carboidratos, proteínas, gorduras, fibras, Fitbit, histórico glicêmico | 15 reais (5 medidas × D7–D9) / inteiros: uma refeição por vaga + nível de Fitbit por dia |
| **Gene** | um grupo de atributos ou um hiperparâmetro | um grupo ligado ou desligado | mudança de uma medida num dia / qual refeição ocupa uma vaga |
| **Inicialização** | aleatória | aleatória | aleatória no domínio + o hábito / aleatória + o cardápio típico |
| **Fitness** | MAE do 5-fold interno + 0,001 × nº de parâmetros | MAE do 5-fold interno + 0,001 × nº de parâmetros | 2 objetivos: glicose de D9 prevista (piso de 90) e esforço; restrições por dominância restrita |
| **Seleção** | torneio de 2 + elitismo de 2 | torneio de 2 + elitismo de 2 | torneio binário por (rank, aglomeração) + sobrevivência elitista (pais + filhos) |
| **Cruzamento** | uniforme nos bits, aritmético nos números | uniforme | por blocos diários / por dia, um ponto ou dois pontos |
| **Mutação** | bit-flip (taxa 1/7) e não uniforme | bit-flip (taxa 1/6) | gaussiana + reparo (limites e energia) / troca de refeição dentro do tipo + troca entre dias |
| **Parada** | 8 gerações | 8 gerações | 100 gerações |

Há ainda um quarto AG, de objetivo único, só para medir o gap até o `linprog` (slide 6): população 16, torneio de 5, cruzamento aritmético, mutação gaussiana, elitismo de 2 e parada por estagnação.

## 6. Por que AG para recomendar? — *Caio* (1:00)

- **No caso linear existe ótimo exato** (`linprog`), então medimos o gap:
  - o AG chega a **99,3%** da melhora possível (produção) e a **99,7%** (modelo de 15 genes);
  - a busca aleatória com o mesmo orçamento fica em 81,6% e 76,6%;
  - o AG vence em 100% das 880 execuções.
- Legenda da tabela: % do ótimo = (custo de manter − custo do AG) / (custo de manter − custo do `linprog`).
- **O cardápio é combinatório:** escolher refeições reais por vaga e por dia, com energia, repetição, plausibilidade e o piso de glicose prevista. Em média só 0,034% dos cardápios sorteados ao acaso são viáveis; aí não há solver exato simples, e o AG é a ferramenta.

## 7. NSGA-II e os três planos — *Roberto* (1:15)

Figura: `figuras/ag_pareto_exemplo.png`.

- **Dois objetivos:** a glicose de D9 prevista e o esforço. Planos com previsão abaixo de 90 mg/dL são inviáveis.
  - A incerteza era o 3º objetivo. Saiu porque acompanha o esforço (correlação de 0,95 no modo quantidades) e porque uma fronteira 2D se explica melhor.
  - Ela continua em cada plano como faixa de 80% da redução. A faixa da redução não inclui o erro do modelo comum aos dois cenários nem mede o efeito real.
- **Restrições:**
  - ±30% por medida e por dia;
  - faixa do treino;
  - energia a ±10%;
  - Mahalanobis.
- **Planos:**
  - Intenso = maior redução;
  - Conservador = menor esforço com ≥ 25% dela;
  - Equilibrado = joelho entre os dois.
- **Cardápio:** "manter" é o cardápio típico, a combinação de refeições da própria pessoa mais perto do seu dia médio (busca exaustiva). O esforço é a fração de refeições trocadas.

## 8. Demonstração ao vivo: CGMacros-018 — *Roberto* (3:00)

Plano B: `figuras/app_evolucao.png`, `app_planos.png`, `app_porque.png`, `app_simulador.png` e `app_planos_cardapio.png`.

**1. Otimizar e ver os planos (~1:15).** Abrir o app (o 018 já vem carregado), clicar em **Otimizar** na aba Evolução ao vivo (~1 s) e ir para **Planos**.

| Modo | Plano | Redução prevista | Faixa de 80% da redução | O que muda |
| --- | --- | ---: | ---: | --- |
| Quantidades | Conservador | 2,3 mg/dL | 0,9 a 3,6 | carboidratos de D7 −11% |
| Quantidades | Equilibrado | 5,4 mg/dL | 2,1 a 8,5 | carboidratos de D7 −25% |
| Quantidades | Intenso | 8,9 mg/dL | 4,4 a 13,5 | carboidratos −30% em D7 e D8 |
| Cardápio (se der tempo) | Conservador | 3,8 mg/dL | — | uma troca: no lanche da tarde de D7, o lanche do D1 (16 g de carboidrato) no lugar do típico (57 g) |

**Segunda opção de pessoa nunca vista** (se perguntarem, ou se o 018 der problema).
- O `CGMacros-001` tem 9 dias, mas falta a fibra de D9; por isso não está nos 39 casos do treino.
- Para usá-lo, gerar o arquivo com `python scripts/exportar_6_dias.py CGMacros-001` e enviar `data/entradas/CGMacros-001_d1_d6.csv` em "Enviar CSV".
- No modo quantidades: Conservador 2,0, Equilibrado 4,7 e Intenso 7,4 mg/dL. No cardápio, o Conservador troca 1 refeição (2,1 mg/dL).
- Para mostrar o "manter": o `CGMacros-019` (também nunca visto) tem previsão de 86,6 mg/dL e recebe "glicose prevista já abaixo do piso de 90 mg/dL: nenhuma mudança sugerida".

**2. Mostrar o "Por quê?" (~0:30).** No Equilibrado, carboidratos respondem pela redução inteira.

**3. Simulador com o modelo de produção (~0:30).** Partir de "Manter hábito", com glicose prevista de **103,7 mg/dL**. Subir proteína de D7 em +30%: continua **103,7**, porque o modelo de produção só usa carboidratos. Baixar carboidratos de D7 em −30%: vai para **97,3**.

**4. Trocar para o ensemble (~0:45).**
- Na barra lateral, escolher **Alternativo: ensemble de 7 MLPs**. O MAE de **11,51 mg/dL** fica na tela, ao lado da persistência (9,18).
- Clicar em Otimizar de novo e voltar ao Simulador, em "Manter hábito": **95,8 mg/dL**.
- O ensemble só usa carboidratos e **gorduras**, então proteína e Fitbit também não mexem nele; quem mexe é a gordura:
  - gordura de D8 +30% → **98,7** (sobe);
  - gordura de D9 +30% → **92,0** (desce: comer mais gordura no próprio D9 "baixaria" a glicose);
  - carboidratos de D7 −30% → **96,0** (sobe um pouco).
- Fala: "é por isso que o otimizador usa o linear com sinais: a rede, além de errar mais, aprende efeitos sem sentido".

## 9. Explicação por Shapley — *Roberto* (1:00)

Figura: `figuras/app_porque.png`.

- Os jogadores são grupos de genes: as 5 medidas (32 combinações) ou os 3 dias (8).
- O Shapley é exato porque são poucos grupos. A soma das contribuições é exatamente a redução prevista.
- No modelo linear, o Shapley coincide com "mudar uma medida de cada vez". No ensemble, ele reparte a interação entre medidas.
- Também mostramos as restrições ativas (por exemplo, "carboidratos em D7 parou em −30%: limite por gene") e frases por regra.
- Honestidade: "o modelo dá mais peso a D7 que a D9 — inércia de comportamento, não efeito fisiológico".

## 10. Rigor — *Roberto* (1:15)

Figuras: `figuras/ag_varredura_heatmap.png`, `figuras/ag_convergencia_diversidade.png` e `figuras/ag_sensibilidade_limites.png`.

- **20 sementes:** o desvio-padrão do AG entre sementes é de 0,016 mg/dL. A parada vem por estagnação, com mediana de ~118 gerações.
- **Varredura** com orçamento fixo:
  - melhor configuração: população 16, mutação 0,2 e torneio 5, com 99,73%;
  - pior: população 64, mutação 0,05 e torneio 2, com 88,74%;
  - é avaliação do otimizador, sem vazamento.
- **Estratégias simples** (mediana em 44 pessoas):

  | Estratégia | Redução prevista | Esforço |
  | --- | ---: | ---: |
  | Cortar 10% dos carboidratos | 3,0 mg/dL | 2% |
  | Busca aleatória | 8,1 mg/dL | 15% |
  | AG | 8,9 mg/dL | 6% |

- **Limite por gene** de ±10/20/30%: o Intenso mediano prevê 3,0, 5,9 e 8,9 mg/dL.
- **O sistema sabe não recomendar:** 12 das 44 pessoas recebem "glicose prevista já abaixo do piso de 90 mg/dL: nenhuma mudança sugerida", nos dois modos.

## 11. Limitações — *Roberto* (0:45)

- 39 pessoas, e nenhum modelo vence a persistência.
- Não há contrafactual: medimos a previsão e o otimizador, não o efeito de seguir o plano.
- O modelo só enxerga carboidratos, e o peso de D7 é inércia de comportamento.
- Os macros são registrados pela própria pessoa.
- Uso clínico exigiria estudo prospectivo e supervisão profissional.

## 12. Conclusão — *Caio e Roberto* (0:30)

- *Caio:* o AG apareceu três vezes. Escolheu a rede (e mostrou o otimismo), escolheu os atributos do linear (só carboidratos) e montou os planos, chegando a 99% do ótimo onde dá para medir.
- *Roberto:* o agente entrega três planos explicados em ~1 s, com a faixa de 80% da redução (bootstrap pareado), e se recusa a recomendar quando a previsão já está abaixo do piso. Tudo é reproduzível pelos scripts e pelo notebook.
