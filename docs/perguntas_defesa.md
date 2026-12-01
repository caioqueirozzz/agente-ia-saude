# Perguntas prováveis na defesa (com resposta curta)

Números de `resultados/`. Se a pergunta for sobre outro número, abra o CSV indicado.

**Por que o modelo final só usa carboidratos?**
- O AG de seleção de atributos, com LOO aninhado, escolheu carboidratos em 100% das 39 dobras, proteínas em 54% e gorduras em 0% (`resultados/selecao_linear_execucao.json`).
- A regra estava escrita antes de rodar: substituir o linear de 15 genes se o MAE externo ficasse abaixo de 10,05. Deu 9,54.
- Os outros genes pioravam a previsão fora da amostra. Isso não quer dizer que proteína ou fibra não importem; com 39 pessoas, o modelo não consegue aprender o efeito delas.

**O que é Shapley e por que exato?**
- O Shapley reparte a mudança na glicose prevista entre os "jogadores" pela contribuição média de cada um em todas as ordens de entrada.
- Usamos grupos como jogadores: 5 medidas (2⁵ = 32 previsões) ou 3 dias (8). É pouco, então calculamos todas as combinações em vez de amostrar.
- Assim a soma das contribuições é exatamente a redução prevista, e há teste para isso (`tests/test_fase4.py`). No modelo linear, o resultado coincide com mudar uma medida por vez.

**Por que piso de 90 mg/dL?**
- É uma restrição acadêmica, não um alvo clínico: o otimizador descarta planos cuja glicose de D9 prevista fica abaixo de 90 mg/dL. Isso não garante que a glicose real respeite o piso.
- 12 das 44 pessoas já têm previsão abaixo do piso e recebem "nenhuma mudança sugerida".

**Por que a faixa de 80% da redução é pareada? E qual a diferença para o intervalo de previsão?**
- A pergunta é "quanto o plano muda em relação a manter". Para cada um dos 100 membros do bootstrap calculamos manter − plano, e a faixa vem dos quantis 10% e 90% dessas diferenças.
- O erro comum aos dois cenários (por exemplo, o intercepto) cancela. Por isso ela mede só a incerteza do ajuste do modelo.
- A glicose de cada cenário tem outra coisa, o **intervalo de previsão de 80%**: resíduos do LOO externo mais a dispersão entre membros.
- No modo quantidades, a largura mediana da faixa da redução é 5,8 mg/dL, contra 34,0 mg/dL do intervalo de previsão (`resultados/coorte_execucao.json`).
- A faixa da redução não inclui o erro do modelo comum aos dois cenários nem mede o efeito real.

**Se a persistência ganha, por que não usar a persistência?**
- A persistência não depende do comportamento de D7–D9: não serve para recomendar nada.
- Entre os modelos que usam comportamento, o de produção é o melhor (9,54) e fica a 0,36 mg/dL da persistência.

**Houve vazamento?**
- A pessoa de teste nunca entra em escala, imputação, seleção, hiperparâmetros, neuroevolução nem limites do AG: usamos LOO aninhado onde há escolha.
- Na inferência, só D1–D6 são lidos.
- A faixa usa resíduos das dobras externas.
- A varredura de hiperparâmetros do AG avalia o otimizador sobre um modelo fixo e não usa a glicose observada.

**Por que a neuroevolução piorou?**
- Com 39 pessoas, escolher entre muitas arquiteturas pelo erro interno superajusta a própria escolha. Por dentro dava 10,2; por fora, 12,6.
- O LOO aninhado mostra isso; um LOO simples teria escondido.

**Por que um AG se existe `linprog`?**
- O `linprog` só resolve o caso linear de objetivo único, e o usamos para medir o gap: o AG chega a 99,3% do ótimo.
- O cardápio é combinatório e com restrições: em média só 0,034% dos cardápios aleatórios são viáveis. O NSGA-II também entrega a fronteira inteira, não um ponto.

**Por que 2 objetivos e não 3?**
- No modo quantidades, a incerteza tem correlação de 0,95 com o esforço nos pontos da frente: é quase redundante.
- No cardápio, a correlação é 0,40, e o NSGA-II com 3 objetivos teve hipervolume um pouco maior (6,24 contra 5,76; 2 objetivos venceram em 7 de 31 pessoas). Preferimos uma fronteira 2D, que é mais clara.
- A incerteza continua em cada plano como faixa de 80% da redução.

**A restrição de Mahalanobis serve para quê, se nunca fica ativa?**
- No modo quantidades, 0 de 193.920 avaliações a violaram, porque os limites de ±30% seguram antes.
- No cardápio, 1.320 de 193.920 candidatos avaliados violaram a restrição. Na ablação, nenhum plano selecionado sem a restrição a violaria, embora a trajetória da busca possa mudar.
- É uma salvaguarda para preferências mais soltas (por exemplo, "liberar limite por gene").

**Por que o modelo dá mais peso a D7 que a D9?**
- Os dados mostram inércia: o desvio de carboidratos de D7 se correlaciona 0,65 com o de D8.
- A correlação do desvio com a mudança da glicose é 0,44 em D7 e 0,05 em D9 (`resultados/neuroevolucao_correlacoes.csv`).
- É padrão de comportamento, não fisiologia; o app diz isso na explicação.

**O que é o "cardápio típico"?**
- É o "manter" do modo cardápio: a combinação de uma refeição registrada por vaga (café, almoço, lanche, jantar) cujos totais diários ficam mais perto do dia médio de D1–D6.
- Distância relativa com peso 2 em energia e carboidratos e peso 1 em proteína, gordura e fibra. A busca é exaustiva: 1.065 combinações na mediana, 291.600 no máximo.
- A diferença que sobra fica em `resultados/cardapio_tipico_vs_dia_medio.csv`: mediana de 2,5% em energia, em valor absoluto. Em 4 pessoas passa de 10%, e o app avisa.
- Com isso, o "manter" do cardápio prevê em mediana +0,37 mg/dL em relação ao modo quantidades.
- O Conservador do 018 troca uma refeição: o lanche da tarde de D7 vira o lanche do D1, com 16 g de carboidrato no lugar de 57 g.

**Por que não usaram o ensemble no otimizador, se ele usa mais medidas?**
- Ele erra mais (MAE 11,51 contra 9,54) e aprende efeitos sem sentido. No 018, subir a gordura de D9 em 30% baixa a glicose prevista de 95,8 para 92,0, e cortar 30% dos carboidratos de D7 a sobe para 96,0.
- O otimizador exploraria exatamente esses efeitos. No app ele aparece como modelo alternativo, com o MAE visível.

**Como sabem que o AG convergiu?**
- Parada por estagnação: 30 gerações sem melhora maior que 0,01, com máximo de 200. A mediana foi de 118 gerações.
- Com 20 sementes, o desvio-padrão do melhor custo é de 0,016 mg/dL (`figuras/ag_convergencia_diversidade.png`).

**O 018 é mesmo "nunca visto"?**
- Sim. Ele tem 8 dias válidos seguidos e o treino exige 9; portanto não está nos 39 casos de nenhum modelo, nem nos limites do treino.
- Treino é o conjunto dos 39 casos completos, não os 43 com 9 dias. `CGMacros-001`, `CGMacros-016`, `CGMacros-019` e `CGMacros-033` têm 9 dias, mas falta algum gene (fibra ou Fitbit em D7–D9). Por isso o modelo também nunca os viu.

**O que fariam com mais tempo?**
- Um estudo em que pessoas sigam os planos (contrafactual), mais participantes, índice glicêmico das refeições, fotos e uma neuroevolução com orçamento maior, sempre com LOO aninhado.
