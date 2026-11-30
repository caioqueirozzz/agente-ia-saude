"""Modo cardápio: o cromossomo escolhe refeições REAIS que a própria pessoa registrou em D1–D6.

Para cada dia D7–D9 há um bloco de genes: um por "vaga" de refeição (café da manhã, almoço, jantar,
lanche...) e um gene de atividade em 3 níveis (−10%, 0, +10% do Fitbit habitual).
Cada gene de refeição é o índice de uma refeição observada daquele tipo; nos lanches, o último
índice significa "pular o lanche". Os totais diários resultantes alimentam o mesmo modelo.

"Manter" no cardápio = cardápio típico: a COMBINAÇÃO de uma refeição observada por vaga cujos totais
diários ficam mais perto do dia médio de D1–D6 (busca exaustiva; distância relativa ao quadrado com
peso 2 em energia e carboidratos e peso 1 em proteína, gordura e fibra), e o Fitbit em 0%. Esforço = fração de
vagas trocadas (refeições e atividade) + 0,5 × média dos |desvios| dos totais em relação ao típico;
o segundo termo só desempata cardápios com o mesmo número de trocas.
Representação inteira → operadores dos slides para inteiros: um ponto, dois pontos, por dia
(blocos), troca de refeição dentro do tipo e swap entre dias.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import ag
from . import config as C
from .atributos import refeicoes_validas

def mudanca_relativa(x, x0):
    """Mudança relativa em relação a "manter": (1 + x) / (1 + x0) − 1, com x e x0 em desvio relativo ao
    dia médio. Onde 1 + x0 ≤ 0 (manter sem a medida), devolve 0. Usada nos limites por medida, nas
    restrições ativas e nas explicações do cardápio, para os três usarem o mesmo cálculo."""
    x, x0 = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(x0, dtype=float))
    base = 1.0 + x0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(base > 0, (1.0 + x) / np.where(base > 0, base, 1.0) - 1.0, 0.0)


NOMES_TIPO = {"breakfast": "café da manhã", "lunch": "almoço", "dinner": "jantar", "snack": "lanche"}
ORDEM_TIPO = ["breakfast", "lunch", "snack", "dinner"]
PULAVEIS = {"snack"}
NIVEIS_FITBIT = np.array([-0.10, 0.0, 0.10])
REPETICAO_MAXIMA = 2


@dataclass
class Cardapio:
    opcoes: pd.DataFrame          # uma linha por refeição observada (com id_opcao)
    vagas: list                   # tipos das vagas de um dia, na ordem
    indices_por_vaga: list        # para cada vaga, array de id_opcao possíveis
    pulavel: np.ndarray           # (vagas,) bool
    fitbit_livre: bool
    padrao: np.ndarray            # (5,) padrão D1–D6 (NaN → 0 nos cálculos)
    tipica: np.ndarray = None     # cromossomo do cardápio típico ("manter")
    info_tipico: dict = None      # diferença típico × dia médio, combinações avaliadas, refeições extras

    @property
    def tamanho_bloco(self):
        return len(self.vagas) + 1

    @property
    def n_genes(self):
        return len(C.FUTURO) * self.tamanho_bloco

    def limites(self):
        """Maior valor inteiro de cada gene (o menor é 0)."""
        por_dia = [len(ix) - 1 + int(p) for ix, p in zip(self.indices_por_vaga, self.pulavel)]
        por_dia.append(2 if self.fitbit_livre else 1)
        return np.tile(por_dia, len(C.FUTURO))

    def sortear(self, n, rng):
        hi = self.limites()
        pop = rng.integers(0, hi + 1, size=(n, self.n_genes))
        if not self.fitbit_livre:
            pop[:, self.tamanho_bloco - 1::self.tamanho_bloco] = 1
        return pop

    def escolhas(self, pop):
        """(n, 3, vagas) com id_opcao de cada vaga, ou −1 para lanche pulado."""
        pop = np.asarray(pop).reshape(len(pop), len(C.FUTURO), self.tamanho_bloco)
        ids = np.full(pop.shape[:2] + (len(self.vagas),), -1)
        for v, (ix, pula) in enumerate(zip(self.indices_por_vaga, self.pulavel)):
            g = pop[:, :, v]
            valido = g < len(ix)
            ids[:, :, v] = np.where(valido, ix[np.minimum(g, len(ix) - 1)], -1)
        return ids

    def totais(self, pop):
        """(n, 3, 5) totais diários: 4 macros somados das refeições + Fitbit."""
        ids = self.escolhas(pop)
        macros = np.vstack([self.opcoes[C.MACROS].to_numpy(dtype=float), np.zeros((1, 4))])
        tot = macros[ids].sum(axis=2)                                     # id −1 → linha de zeros
        nivel = np.asarray(pop).reshape(len(pop), len(C.FUTURO), self.tamanho_bloco)[:, :, -1]
        fit = np.nan_to_num(self.padrao[4]) * (1 + NIVEIS_FITBIT[nivel])
        return np.concatenate([tot, fit[..., None]], axis=2)

    def desvios(self, pop, livres):
        """Desvio relativo ao padrão (n, 15). Medidas não livres (pouco confiáveis) ficam em 0."""
        p = self.padrao
        with np.errstate(divide="ignore", invalid="ignore"):
            d = self.totais(pop) / p - 1
        d[..., ~livres] = 0.0
        return np.nan_to_num(d).reshape(len(pop), len(C.GENES))

    def trocadas(self, pop):
        """(n, genes) bool: vaga (ou nível de atividade) diferente do cardápio típico."""
        t = np.asarray(pop) != self.tipica
        if not self.fitbit_livre:
            t[:, self.tamanho_bloco - 1::self.tamanho_bloco] = False
        return t

    @property
    def n_vagas_total(self):
        return len(C.FUTURO) * (len(self.vagas) + int(self.fitbit_livre))

    def esforco(self, pop, livres):
        pop = np.asarray(pop)
        x0 = self.desvios(self.tipica[None], livres)
        dif = np.abs(self.desvios(pop, livres) - x0).mean(axis=1)
        return self.trocadas(pop).sum(axis=1) / self.n_vagas_total + 0.5 * dif

    def repeticoes(self, pop):
        """Excesso de repetições entre as vagas TROCADAS: soma de max(0, vezes − REPETICAO_MAXIMA)
        por refeição. Repetir a refeição típica é o hábito e não conta."""
        pop = np.asarray(pop)
        ids = self.escolhas(pop).reshape(len(pop), len(C.FUTURO), -1)
        troca = self.trocadas(pop).reshape(len(pop), len(C.FUTURO), -1)[:, :, :len(self.vagas)]
        excesso = np.zeros(len(pop))
        for i in range(len(pop)):
            linha = ids[i][troca[i]]
            _, cont = np.unique(linha[linha >= 0], return_counts=True)
            excesso[i] = np.clip(cont - REPETICAO_MAXIMA, 0, None).sum()
        return excesso

    def descrever(self, cromossomo):
        """Tabela legível: uma linha por vaga TROCADA; as mantidas viram "demais refeições: como de costume"."""
        crom = np.asarray(cromossomo)
        ids = self.escolhas(crom[None])[0]
        tip = self.escolhas(self.tipica[None])[0]
        troca = self.trocadas(crom[None])[0].reshape(len(C.FUTURO), self.tamanho_bloco)
        nivel = crom.reshape(len(C.FUTURO), self.tamanho_bloco)[:, -1]
        vazio = {m: 0.0 for m in C.MACROS}
        linhas = []
        for d, dia in enumerate(C.FUTURO):
            for v, tipo in enumerate(self.vagas):
                if not troca[d, v]:
                    continue
                nome = NOMES_TIPO.get(tipo, tipo)
                if self.vagas.count(tipo) > 1:                       # ex.: "lanche 2"
                    nome += f" {self.vagas[:v + 1].count(tipo)}"
                t = self.opcoes.loc[tip[d, v]]
                tipico = f"no cardápio típico é o do D{t.dia_estudo}, com {t.carboidratos_g:.0f} g de carboidrato"
                if ids[d, v] < 0:
                    linhas.append({"dia": f"D{dia}", "refeicao": nome, "origem": "—", **vazio, "foto": None,
                                   "texto": f"D{dia} — {nome}: pular ({tipico})."})
                    continue
                o = self.opcoes.loc[ids[d, v]]
                linhas.append({"dia": f"D{dia}", "refeicao": nome, "origem": f"D{o.dia_estudo} {o.hora}",
                               **{m: o[m] for m in C.MACROS}, "foto": o.get("image_path"),
                               "texto": (f"D{dia} — {nome}: repetir o {NOMES_TIPO.get(tipo, tipo)} do D{o.dia_estudo} "
                                         f"({o.carboidratos_g:.0f} g de carboidrato; {tipico}).")})
            if self.fitbit_livre and troca[d, -1]:
                linhas.append({"dia": f"D{dia}", "refeicao": "atividade", "origem": "—", **vazio, "foto": None,
                               "texto": f"D{dia} — atividade: {100 * NIVEIS_FITBIT[nivel[d]]:+.0f}% de gasto Fitbit."})
        n_mantidas = self.n_vagas_total - int(troca.sum())
        if n_mantidas:
            linhas.append({"dia": "D7–D9", "refeicao": "demais", "origem": "típico", **vazio, "foto": None,
                           "texto": ("Demais refeições: como de costume." if len(linhas)
                                     else "Todas as refeições: como de costume.")})
        return pd.DataFrame(linhas)

    def descrever_tipico(self):
        """Uma linha por vaga: qual refeição observada entra no cardápio típico, e quanto ele difere do dia médio."""
        linhas, vistos = [], {}
        for v, tipo in enumerate(self.vagas):
            vistos[tipo] = vistos.get(tipo, 0) + 1
            n_tipo = self.vagas.count(tipo)
            nome = NOMES_TIPO.get(tipo, tipo).capitalize() + (f" {vistos[tipo]}" if n_tipo > 1 else "")
            o = self.opcoes.loc[self.indices_por_vaga[v][self.tipica[v]]]
            linhas.append(f"{nome}: o do D{o.dia_estudo} às {o.hora} ({o.carboidratos_g:.0f} g de carboidrato, "
                          f"{o.proteinas_g:.0f} g de proteína, {o.gorduras_g:.0f} g de gordura).")
        if self.info_tipico:
            d = self.info_tipico
            linhas.append(f"Diferença em relação ao dia médio de D1–D6: energia {100 * d['energia']:+.0f}%, "
                          f"carboidratos {100 * d['carboidratos_g']:+.0f}%, proteínas {100 * d['proteinas_g']:+.0f}%, "
                          f"gorduras {100 * d['gorduras_g']:+.0f}%"
                          + (f", fibras {100 * d['fibras_g']:+.0f}%" if np.isfinite(d["fibras_g"]) else "") + ".")
            if d["refeicoes_extras"]:
                linhas.append(f"Você registrou em mediana {d['refeicoes_dia']:.0f} refeições por dia; o cardápio "
                              f"tem {len(self.vagas)} vagas e não inclui as refeições extras.")
        return linhas


def montar_cardapio(serie_d1_d6, padrao, confiavel):
    """Opções de refeição e vagas por dia a partir do histórico. Devolve None se não houver opções."""
    ref = refeicoes_validas(serie_d1_d6)
    ref = ref.loc[ref["dia_estudo"].isin(C.HISTORICO)]
    obrig = ["carboidratos_g", "proteinas_g", "gorduras_g"] + (["fibras_g"] if confiavel["fibras_g"] else [])
    ref = ref.dropna(subset=obrig).copy()
    ref["fibras_g"] = ref["fibras_g"].fillna(0.0)
    ref["tipo"] = ref["meal_type"].astype(str)
    ref["hora"] = ref["timestamp"].dt.strftime("%H:%M")
    if ref.empty:
        return None
    opcoes = ref[["dia_estudo", "tipo", "hora", *C.MACROS] +
                 (["image_path"] if "image_path" in ref else [])].reset_index(drop=True)
    opcoes.index.name = "id_opcao"
    # Vagas por dia: mediana de ocorrências diárias de cada tipo (dias sem o tipo contam como 0).
    contagem = (ref.groupby(["dia_estudo", "tipo"]).size().unstack(fill_value=0)
                .reindex(index=list(C.HISTORICO), fill_value=0))
    n_tipo = {}
    tipos = sorted(contagem.columns, key=lambda t: ORDEM_TIPO.index(t) if t in ORDEM_TIPO else 99)
    for t in tipos:
        n = int(np.round(contagem[t].median()))
        if n == 0 and (contagem[t] > 0).sum() >= 3:
            n = 1
        n_tipo[t] = n
    # Quem come mais refeições por dia do que há vagas ganha uma segunda vaga de lanche.
    refeicoes_dia = float(contagem.sum(axis=1).median())
    if "snack" in n_tipo and n_tipo["snack"] < 2 and refeicoes_dia > sum(n_tipo.values()) \
            and (contagem["snack"] > 0).sum() >= 3:
        n_tipo["snack"] += 1
    vagas = [t for t in tipos for _ in range(n_tipo[t])]
    if not vagas:
        return None
    indices = [opcoes.index[opcoes["tipo"].eq(t)].to_numpy() for t in vagas]
    tipica_dia, info = cardapio_tipico(opcoes, indices, padrao, confiavel)
    info["refeicoes_dia"] = refeicoes_dia
    info["refeicoes_extras"] = refeicoes_dia > len(vagas)
    info["vagas"] = len(vagas)
    tipica = np.tile(list(tipica_dia) + [1], len(C.FUTURO))      # Fitbit no nível 1 = 0%
    return Cardapio(opcoes, vagas, indices, np.array([t in PULAVEIS for t in vagas]),
                    bool(confiavel["fitbit_kcal"]), padrao.to_numpy(dtype=float), tipica, info)


PESOS_TIPICO = {"energia": 2.0, "carboidratos_g": 2.0, "proteinas_g": 1.0, "gorduras_g": 1.0, "fibras_g": 1.0}
MAX_COMBINACOES = 300_000


def cardapio_tipico(opcoes, indices, padrao, confiavel):
    """Busca exaustiva: uma refeição observada por vaga, totais diários mais perto do dia médio.

    Distância = Σ peso × (total / dia médio − 1)², com energia = 4·carb + 4·prot + 9·gord.
    A mesma refeição não ocupa duas vagas no mesmo dia. Devolve (posição escolhida em cada vaga, info).
    """
    macros = opcoes[C.MACROS].to_numpy(dtype=float)
    opcoes_vaga = [np.asarray(ix) for ix in indices]
    while np.prod([len(o) for o in opcoes_vaga], dtype=float) > MAX_COMBINACOES:   # segurança; raro
        k = int(np.argmax([len(o) for o in opcoes_vaga]))
        opcoes_vaga[k] = opcoes_vaga[k][:-1]
    grade = np.stack(np.meshgrid(*[np.arange(len(o)) for o in opcoes_vaga], indexing="ij"), -1)
    grade = grade.reshape(-1, len(opcoes_vaga))
    ids = np.column_stack([o[grade[:, v]] for v, o in enumerate(opcoes_vaga)])
    tot = macros[ids].sum(axis=1)                                            # (K, 4)
    p = padrao.reindex(C.MACROS).to_numpy(dtype=float)
    alvo = np.r_[p[:3] @ C.PESOS_ENERGIA[:3], p]
    total = np.column_stack([tot[:, :3] @ C.PESOS_ENERGIA[:3], tot])
    nomes = ["energia", *C.MACROS]
    pesos = np.array([PESOS_TIPICO[n] for n in nomes])
    pesos[-1] *= float(bool(confiavel["fibras_g"]))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = total / alvo - 1
    ok = np.isfinite(alvo) & (alvo > 0)
    dist = (pesos[ok] * rel[:, ok] ** 2).sum(axis=1)
    if len(opcoes_vaga) > 1:                                                 # sem repetir refeição no dia
        s = np.sort(ids, axis=1)
        dist = np.where((s[:, 1:] == s[:, :-1]).any(axis=1), np.inf, dist)
    melhor = int(np.argmin(dist))
    escolha = np.array([int(np.flatnonzero(indices[v] == ids[melhor, v])[0]) for v in range(len(indices))])
    info = {n: float(rel[melhor, k]) if ok[k] else np.nan for k, n in enumerate(nomes)}
    info["combinacoes"] = int(len(ids))
    return escolha, info


def gerador_filhos(card, cruzamento="dia", taxa_troca=None, taxa_swap=0.2):
    """Operadores para inteiros. cruzamento: 'um_ponto', 'dois_pontos' ou 'dia'."""
    hi = card.limites()
    taxa_troca = taxa_troca if taxa_troca is not None else 1.0 / card.n_genes
    from .nsga2 import torneio_rank

    def gerar(pop, rank, crowd, g, rng):
        n = len(pop)
        pai, mae = pop[torneio_rank(rank, crowd, n, rng)], pop[torneio_rank(rank, crowd, n, rng)]
        if cruzamento == "um_ponto":
            filhos = ag.cruzamento_um_ponto(pai, mae, rng)
        elif cruzamento == "dois_pontos":
            filhos = ag.cruzamento_dois_pontos(pai, mae, rng)
        else:
            filhos = ag.cruzamento_blocos(pai, mae, rng, card.tamanho_bloco)
        # troca de refeição dentro do mesmo tipo (reset do gene para outra opção da vaga)
        trocar = rng.random(filhos.shape) < taxa_troca
        filhos = np.where(trocar, rng.integers(0, hi + 1, size=filhos.shape), filhos)
        # swap da mesma vaga entre dois dias
        b = card.tamanho_bloco
        for i in np.flatnonzero(rng.random(n) < taxa_swap):
            v = rng.integers(b)
            d1, d2 = rng.choice(len(C.FUTURO), size=2, replace=False)
            filhos[i, [d1 * b + v, d2 * b + v]] = filhos[i, [d2 * b + v, d1 * b + v]]
        if not card.fitbit_livre:
            filhos[:, b - 1::b] = 1
        return filhos

    return gerar
