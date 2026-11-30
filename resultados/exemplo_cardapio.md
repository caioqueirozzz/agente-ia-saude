# Exemplo de cardápio — CGMacros-018 (modo cardápio, semente 42)

Pessoa que o modelo nunca viu (só tem 8 dias completos seguidos; o treino exige 9).

Faixa de 80% da redução = incerteza do ajuste do modelo (bootstrap pareado). A faixa da redução não inclui o erro do modelo comum aos dois cenários nem mede o efeito real.

## Cardápio típico (o "manter" do modo cardápio)

Combinação de uma refeição registrada por vaga cujos totais ficam mais perto do dia médio de D1–D6 (busca exaustiva em 7200 combinações).

- Café da manhã: o do D3 às 08:20 (73 g de carboidrato, 66 g de proteína, 42 g de gordura).
- Almoço: o do D3 às 13:28 (19 g de carboidrato, 32 g de proteína, 15 g de gordura).
- Lanche 1: o do D4 às 16:43 (57 g de carboidrato, 8 g de proteína, 13 g de gordura).
- Lanche 2: o do D6 às 22:19 (59 g de carboidrato, 56 g de proteína, 16 g de gordura).
- Jantar: o do D2 às 20:23 (22 g de carboidrato, 0 g de proteína, 0 g de gordura).
- Diferença em relação ao dia médio de D1–D6: energia +2%, carboidratos +1%, proteínas +3%, gorduras +1%, fibras +0%.

Um dia do cardápio típico tem 230 g de carboidrato, contra 227 g no dia médio de D1–D6. A glicose de D9 prevista mantendo o cardápio típico é 104,1 mg/dL, contra 103,7 mg/dL mantendo o dia médio (modo quantidades).

Restrições, todas em relação ao cardápio típico: energia a ±10% por dia, ±30% por medida e por dia, e cada refeição trocada aparece no máximo 2 vezes. Esforço = fração de vagas trocadas + 0,5 × média das mudanças nos totais (desempate).

## Conservador: redução prevista pelo modelo 3,8 mg/dL (faixa de 80% da redução: 1,5 a 6,0), esforço 7%

- D7 — lanche 1: repetir o lanche do D1 (16 g de carboidrato; no cardápio típico é o do D4, com 57 g de carboidrato).
- Demais refeições: como de costume.

Por quê:

- Redução prevista pelo modelo: 3,8 mg/dL na média de D9. Carboidratos responde por 3,8 mg/dL (Shapley por grupo).
- Carboidratos em relação ao cardápio típico: D7 -18%.
- Gorduras em relação ao cardápio típico: D7 -6%.
- Fibras em relação ao cardápio típico: D7 +18%.
- D7: energia em -10% do cardápio típico (limite ±10%).

## Equilibrado: redução prevista pelo modelo 7,8 mg/dL (faixa de 80% da redução: 3,6 a 11,8), esforço 26%

- D7 — almoço: repetir o almoço do D1 (16 g de carboidrato; no cardápio típico é o do D3, com 19 g de carboidrato).
- D7 — lanche 1: pular (no cardápio típico é o do D4, com 57 g de carboidrato).
- D7 — jantar: repetir o jantar do D4 (15 g de carboidrato; no cardápio típico é o do D2, com 22 g de carboidrato).
- D8 — lanche 1: repetir o lanche do D1 (16 g de carboidrato; no cardápio típico é o do D4, com 57 g de carboidrato).
- Demais refeições: como de costume.

Por quê:

- Redução prevista pelo modelo: 7,8 mg/dL na média de D9. Carboidratos responde por 7,8 mg/dL (Shapley por grupo).
- Por dia: D7 -6,2, D8 -1,5, D9 +0,0 mg/dL.
- O modelo dá mais peso a D7 que a D9. Isso reflete inércia de comportamento nos dados (quem come menos em D7 tende a comer menos em D8), não um efeito fisiológico.
- Carboidratos em relação ao cardápio típico: D7 -29%, D8 -18%.
- Proteínas em relação ao cardápio típico: D7 +20%.
- Gorduras em relação ao cardápio típico: D7 -12%, D8 -6%.
- Fibras em relação ao cardápio típico: D7 -18%, D8 +18%.
- D7: energia em -10% do cardápio típico (limite ±10%).
- D8: energia em -10% do cardápio típico (limite ±10%).
- Carboidratos em D7: -29% (limite ±30% por gene).

## Intenso: redução prevista pelo modelo 8,8 mg/dL (faixa de 80% da redução: 4,3 a 13,3), esforço 39%

- D7 — almoço: repetir o almoço do D1 (16 g de carboidrato; no cardápio típico é o do D3, com 19 g de carboidrato).
- D7 — lanche 1: pular (no cardápio típico é o do D4, com 57 g de carboidrato).
- D7 — jantar: repetir o jantar do D4 (15 g de carboidrato; no cardápio típico é o do D2, com 22 g de carboidrato).
- D8 — almoço: repetir o almoço do D1 (16 g de carboidrato; no cardápio típico é o do D3, com 19 g de carboidrato).
- D8 — lanche 1: pular (no cardápio típico é o do D4, com 57 g de carboidrato).
- D8 — jantar: repetir o jantar do D4 (15 g de carboidrato; no cardápio típico é o do D2, com 22 g de carboidrato).
- Demais refeições: como de costume.

Por quê:

- Redução prevista pelo modelo: 8,8 mg/dL na média de D9. Carboidratos responde por 8,8 mg/dL (Shapley por grupo).
- Por dia: D7 -6,2, D8 -2,5, D9 +0,0 mg/dL.
- O modelo dá mais peso a D7 que a D9. Isso reflete inércia de comportamento nos dados (quem come menos em D7 tende a comer menos em D8), não um efeito fisiológico.
- Carboidratos em relação ao cardápio típico: D7 -29%, D8 -29%.
- Proteínas em relação ao cardápio típico: D7 +20%, D8 +20%.
- Gorduras em relação ao cardápio típico: D7 -12%, D8 -12%.
- Fibras em relação ao cardápio típico: D7 -18%, D8 -18%.
- D7: energia em -10% do cardápio típico (limite ±10%).
- D8: energia em -10% do cardápio típico (limite ±10%).
- Carboidratos em D7: -29% (limite ±30% por gene).
- Carboidratos em D8: -29% (limite ±30% por gene).
- O almoço do D1 já aparece 2 vezes (máximo 2).
- O jantar do D4 já aparece 2 vezes (máximo 2).

## Comparação: limite por gene liberado

Sem o limite de ±30%, o Intenso prevê 13,1 mg/dL (faixa de 80% da redução: 5,3 a 20,2) e chega a -53% de carboidratos num dia em relação ao cardápio típico. Fora de ±30% o modelo extrapola.
