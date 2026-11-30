# Roteiro da apresentação (11 slides, ~15 min)

Todos os números vêm de `resultados/`. O plano B da demonstração são os prints em `figuras/app_*.png`.

**Divisão da fala:**
- **Caio:** slides 1–5 (problema, dados, modelos);
- **Roberto:** slides 6–10 (otimização, demonstração, explicação, rigor, limitações);
- **Conclusão** (slide 11) a dois: Caio abre, Roberto fecha.

---

## 1. O problema — *Caio*

- Entrada: seis dias de uma pessoa (D1–D6), com glicose do Libre, refeições com macros e gasto do Fitbit.
- Saída: um plano de comportamento para D7–D9 que reduza a **glicose média de D9 prevista pelo modelo**.
- Três planos (Conservador, Equilibrado e Intenso), cada um com faixa de 80% e explicação.
- Aviso único: é uma previsão de um modelo observacional com 39 pessoas, não efeito causal nem orientação médica.

## 2. Dados e limpeza — *Caio*

- CGMacros v1.0.0: 45 participantes.
- Dia válido: ≥ 80% dos minutos com Libre e ≥ 1 refeição.
- Treino: 9 dias válidos seguidos, 43 pessoas, 39 com todos os atributos.
- Inferência: 6 dias, 44 pessoas.
- O `CGMacros-018` tem 8 dias seguidos: fica fora do treino e vira a nossa demonstração.
- Genes: 5 totais diários × D7–D9, medidos como desvio em relação ao padrão da própria pessoa.

## 3. A rede neural perdeu para a persistência — *Caio*

Figuras: `figuras/neuro_modelos_mae.png` e `figuras/otimismo_selecao.png`.

- A persistência (D9 = média de D1–D6) tem MAE de **9,18 mg/dL**. Nenhum modelo a vence.
- Neuroevolução: o AG escolhe grupos de atributos, neurônios, camadas, regularização e ativação, avaliado com LOO aninhado (39 × 5-fold).
- **Otimismo:**
  - por dentro, a MLP evoluída parecia boa (MAE interno médio de **10,2**);
  - por fora, deu **12,6**;
  - o ensemble de 7 redes deu 11,5.
- O resultado negativo conta a favor: sem o LOO aninhado, teríamos reportado 10,2.

## 4. O AG também escolheu os atributos do modelo linear — *Caio*

- Modelo linear com sinal forçado: carboidrato, proteína e gordura só podem subir a glicose; fibra e Fitbit só podem baixar.
- AG de seleção de atributos com LOO aninhado. A regra foi gravada antes de rodar: o modelo selecionado substitui o linear se ficar abaixo de 10,05.
- Resultado: MAE externo de **9,54**, então ele substitui. Ficou **só carboidratos** de D7–D9, escolhidos em 100% das dobras.
- Por dentro 9,84, por fora 9,54: sem otimismo.
- Correlação com a mudança da glicose: carboidratos de D7 0,44, de D9 0,05. É inércia de comportamento, não fisiologia.

## 5. Por que AG para recomendar? — *Caio*

- **No caso linear existe ótimo exato** (`linprog`), então medimos o gap:
  - o AG chega a **99,3%** da melhora possível (produção) e a **99,7%** (modelo de 15 genes);
  - a busca aleatória com o mesmo orçamento fica em 81,6% e 76,6%;
  - o AG vence em 100% das 880 execuções.
- Legenda da tabela: % do ótimo = (custo de manter − custo do AG) / (custo de manter − custo do `linprog`).
- **O cardápio é combinatório:** escolher refeições reais por vaga e por dia, com energia, repetição e plausibilidade. Só 0,03% dos cardápios sorteados ao acaso são viáveis; aí não há solver exato simples, e o AG é a ferramenta.

## 6. NSGA-II e os três planos — *Roberto*

Figura: `figuras/ag_pareto_exemplo.png`.

- **NSGA-II escrito à mão:** ordenação por não dominância, distância de aglomeração, torneio por rank e restrições por dominância restrita.
- **Dois objetivos:** a glicose de D9 prevista (saturada no piso de 90 mg/dL) e o esforço.
  - A incerteza era o 3º objetivo. Saiu porque acompanha o esforço (correlação de 0,95 no modo quantidades) e porque uma fronteira 2D se explica melhor.
- **Restrições:**
  - ±30% por medida e por dia;
  - faixa do treino;
  - energia a ±10%;
  - Mahalanobis.
- **Planos:**
  - Intenso = maior redução;
  - Conservador = menor esforço com ≥ 25% dela;
  - Equilibrado = joelho entre os dois.
- **Cardápio:** "manter" é o cardápio típico; esforço = fração de refeições trocadas.

## 7. Demonstração ao vivo: CGMacros-018 — *Roberto*

Caminho: abrir o app → exemplo carregado → **Otimizar** (aba Evolução ao vivo) → **Planos** → **Por quê?** → **Simulador**. O plano B são os prints `figuras/app_evolucao.png`, `app_planos.png`, `app_porque.png` e `app_simulador.png`.

- **Quantidades:**

  | Plano | Redução prevista | Faixa de 80% | O que muda |
  | --- | ---: | ---: | --- |
  | Conservador | 2,3 mg/dL | 0,9 a 3,6 | carboidratos de D7 −11% |
  | Equilibrado | 5,4 mg/dL | 2,1 a 8,5 | carboidratos de D7 −25% |
  | Intenso | 8,9 mg/dL | 4,4 a 13,5 | carboidratos −30% em D7 e D8 |

- **Cardápio:**
  - Conservador = pular o lanche de D7, com **1,5 mg/dL** de redução prevista;
  - Intenso = 4 trocas, com 2,5 mg/dL.
- **Tempo:** a otimização leva ~1–2 s, e a página carrega em ~5 s.
- **Para mostrar no simulador:** mexer em proteína ou Fitbit não muda nada, porque o modelo de produção não usa essas medidas.

## 8. Explicação por Shapley — *Roberto*

Figura: `figuras/app_porque.png`.

- Os jogadores são grupos de genes: as 5 medidas (32 combinações) ou os 3 dias (8).
- O Shapley é exato porque são poucos grupos. A soma das contribuições é exatamente a redução prevista.
- No modelo linear, o Shapley coincide com "mudar uma medida de cada vez". No ensemble de MLPs, ele reparte a interação entre medidas.
- Também mostramos as restrições ativas (por exemplo, "carboidratos em D7 parou em −30%: limite por gene") e frases por regra.
- Honestidade: "o modelo dá mais peso a D7 que a D9 — inércia de comportamento, não efeito fisiológico".

## 9. Rigor — *Roberto*

Figuras: `figuras/ag_varredura_heatmap.png`, `figuras/ag_convergencia_diversidade.png` e `figuras/ag_sensibilidade_limites.png`.

- **20 sementes:** o desvio-padrão do AG entre sementes é de 0,016 mg/dL. A parada vem por estagnação, com mediana de 118 gerações.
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
- **O sistema sabe não recomendar:** 12 das 44 pessoas recebem "glicose prevista já abaixo do piso de 90 mg/dL: nenhuma mudança sugerida".

## 10. Limitações — *Roberto*

- 39 pessoas, e nenhum modelo vence a persistência.
- Não há contrafactual: medimos a previsão e o otimizador, não o efeito de seguir o plano.
- O modelo só enxerga carboidratos, e o peso de D7 é inércia de comportamento.
- Os macros são registrados pela própria pessoa.
- O cardápio típico tem em mediana 27% menos energia que o dia médio, então o "manter" do cardápio já prevê menos.
- Uso clínico exigiria estudo prospectivo e supervisão profissional.

## 11. Conclusão — *Caio e Roberto*

- *Caio:* o AG apareceu duas vezes:
  - para escolher modelos, onde mostrou o otimismo da seleção e escolheu um linear de só carboidratos;
  - para montar planos, chegando a 99% do ótimo onde dá para medir e resolvendo o cardápio, onde não há solver exato.
- *Roberto:* o agente entrega três planos explicados em ~1 s, com faixa pareada, e se recusa a recomendar quando a previsão já está abaixo do piso. Código, resultados e app estão no GitHub, e tudo é reproduzível pelos scripts e pelo notebook.
