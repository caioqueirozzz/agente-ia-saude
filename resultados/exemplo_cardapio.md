# Exemplo de cardápio — CGMacros-018 (modo cardápio, semente 42)

Pessoa que o modelo nunca viu (só tem 6 dias completos seguidos).

## Cardápio típico (o "manter" do modo cardápio)

- Café da manhã típico: o do D1 às 09:36 (66 g de carboidrato, 66 g de proteína, 10 g de gordura).
- Almoço típico: o do D3 às 13:28 (19 g de carboidrato, 32 g de proteína, 15 g de gordura).
- Lanche típico: o do D1 às 16:38 (16 g de carboidrato, 3 g de proteína, 8 g de gordura).
- Jantar típico: o do D2 às 17:28 (59 g de carboidrato, 12 g de proteína, 18 g de gordura).

Um dia do cardápio típico tem 160 g de carboidrato, contra 227 g no dia médio de D1–D6. Por isso a glicose de D9 prevista mantendo o cardápio típico é 94,9 mg/dL, contra 103,7 mg/dL mantendo o padrão médio (modo quantidades).

Restrições, todas em relação ao cardápio típico: energia a ±10% por dia, ±30% por medida e por dia, e cada refeição trocada aparece no máximo 2 vezes. Esforço = fração de vagas trocadas + 0,5 × média das mudanças nos totais (desempate).

## Conservador: redução prevista pelo modelo 1,5 mg/dL (faixa de 80%: 0,6 a 2,4), esforço 8%

- D7 — lanche: pular (o lanche típico é o do D1, com 16 g de carboidrato).
- Demais refeições: como de costume.

Por quê:

- Redução prevista pelo modelo: 1,5 mg/dL na média de D9. Carboidratos responde por 1,5 mg/dL (Shapley por grupo).
- Carboidratos em relação ao cardápio típico: D7 -10%.
- Gorduras em relação ao cardápio típico: D7 -16%.
- Fibras em relação ao cardápio típico: D7 -27%.
- D7: energia em -10% do cardápio típico (limite ±10%).

## Equilibrado: redução prevista pelo modelo 2,1 mg/dL (faixa de 80%: 1,0 a 3,2), esforço 16%

- D7 — lanche: pular (o lanche típico é o do D1, com 16 g de carboidrato).
- D8 — lanche: pular (o lanche típico é o do D1, com 16 g de carboidrato).
- Demais refeições: como de costume.

Por quê:

- Redução prevista pelo modelo: 2,1 mg/dL na média de D9. Carboidratos responde por 2,1 mg/dL (Shapley por grupo).
- Por dia: D7 -1,5, D8 -0,6, D9 +0,0 mg/dL.
- O modelo dá mais peso a D7 que a D9. Isso reflete inércia de comportamento nos dados (quem come menos em D7 tende a comer menos em D8), não um efeito fisiológico.
- Carboidratos em relação ao cardápio típico: D7 -10%, D8 -10%.
- Gorduras em relação ao cardápio típico: D7 -16%, D8 -16%.
- Fibras em relação ao cardápio típico: D7 -27%, D8 -27%.
- D7: energia em -10% do cardápio típico (limite ±10%).
- D8: energia em -10% do cardápio típico (limite ±10%).

## Intenso: redução prevista pelo modelo 2,5 mg/dL (faixa de 80%: 1,2 a 3,8), esforço 31%

- D7 — almoço: repetir o almoço do D1 (16 g de carboidrato; o almoço típico é o do D3, com 19 g de carboidrato).
- D7 — lanche: pular (o lanche típico é o do D1, com 16 g de carboidrato).
- D8 — almoço: repetir o almoço do D1 (16 g de carboidrato; o almoço típico é o do D3, com 19 g de carboidrato).
- D8 — lanche: pular (o lanche típico é o do D1, com 16 g de carboidrato).
- Demais refeições: como de costume.

Por quê:

- Redução prevista pelo modelo: 2,5 mg/dL na média de D9. Carboidratos responde por 2,5 mg/dL (Shapley por grupo).
- Por dia: D7 -1,8, D8 -0,7, D9 +0,0 mg/dL.
- O modelo dá mais peso a D7 que a D9. Isso reflete inércia de comportamento nos dados (quem come menos em D7 tende a comer menos em D8), não um efeito fisiológico.
- Carboidratos em relação ao cardápio típico: D7 -12%, D8 -12%.
- Proteínas em relação ao cardápio típico: D7 +27%, D8 +27%.
- Gorduras em relação ao cardápio típico: D7 -17%, D8 -17%.
- Fibras em relação ao cardápio típico: D7 -36%, D8 -36%.
- O almoço do D1 já aparece 2 vezes (máximo 2).

## Comparação: limite por gene liberado

Sem o limite de ±30%, o Intenso prevê 7,5 mg/dL (faixa de 80%: 3,0 a 11,9) e chega a -36% de carboidratos num dia em relação ao cardápio típico (em fração do padrão). Fora de ±30% o modelo extrapola.
