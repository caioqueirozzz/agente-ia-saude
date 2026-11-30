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
- É uma hipótese acadêmica, não um alvo clínico: abaixo de 90, o custo satura e o otimizador não ganha nada reduzindo mais. Assim ele não premia hipoglicemia.
- 12 das 44 pessoas já têm previsão abaixo do piso e recebem "nenhuma mudança sugerida".

**Por que a faixa de 80% é pareada?**
- A pergunta é "quanto o plano muda em relação a manter". Para cada um dos 100 membros do bootstrap calculamos manter − plano, e a faixa vem dos quantis 10% e 90% dessas diferenças.
- O erro comum aos dois cenários (por exemplo, o intercepto) cancela.
- No modo quantidades, a largura mediana fica em 5,8 mg/dL, contra 34,1 mg/dL da faixa da glicose de cada cenário (`resultados/coorte_execucao.json`).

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
- O cardápio é combinatório e com restrições: só 0,03% dos cardápios aleatórios são viáveis. O NSGA-II também entrega a fronteira inteira, não um ponto.

**Por que 2 objetivos e não 3?**
- No modo quantidades, a incerteza tem correlação de 0,95 com o esforço nos pontos da frente: é quase redundante.
- No cardápio, a correlação é 0,47, e o NSGA-II com 3 objetivos teve hipervolume um pouco maior (6,61 contra 6,42). Preferimos uma fronteira 2D, que é mais clara.
- A incerteza continua em cada plano como faixa de 80%.

**A restrição de Mahalanobis serve para quê, se nunca fica ativa?**
- No modo quantidades, 0 de 193.920 avaliações a violaram, porque os limites de ±30% seguram antes.
- No cardápio, ela barrou 794 de 175.740 avaliações durante a busca, mas nenhum plano final mudaria sem ela.
- É uma salvaguarda para preferências mais soltas (por exemplo, "liberar limite por gene").

**Por que o modelo dá mais peso a D7 que a D9?**
- Os dados mostram inércia: o desvio de carboidratos de D7 se correlaciona 0,65 com o de D8.
- A correlação do desvio com a mudança da glicose é 0,44 em D7 e 0,05 em D9 (`resultados/neuroevolucao_correlacoes.csv`).
- É padrão de comportamento, não fisiologia; o app diz isso na explicação.

**O que é o "cardápio típico"?**
- Em cada vaga (café, almoço, lanche, jantar), é a refeição registrada em D1–D6 mais próxima da média daquele tipo, nos macros padronizados. Ele é o "manter" do modo cardápio.
- O esforço é a fração de vagas trocadas. O Conservador do 018 troca uma refeição: pula o lanche de D7.
- Efeito colateral medido: o cardápio típico tem em mediana 27% menos energia que o dia médio.

**Como sabem que o AG convergiu?**
- Parada por estagnação: 30 gerações sem melhora maior que 0,01, com máximo de 200. A mediana foi de 118 gerações.
- Com 20 sementes, o desvio-padrão do melhor custo é de 0,016 mg/dL (`figuras/ag_convergencia_diversidade.png`).

**O 018 é mesmo "nunca visto"?**
- Sim. Ele tem 8 dias válidos seguidos e o treino exige 9; portanto não está nos 39 casos de nenhum modelo, nem nos limites do treino.

**O que fariam com mais tempo?**
- Um estudo em que pessoas sigam os planos (contrafactual), mais participantes, índice glicêmico das refeições, fotos e uma neuroevolução com orçamento maior, sempre com LOO aninhado.
