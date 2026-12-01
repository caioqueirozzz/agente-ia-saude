"""Caminho completo da demonstração no app (precisa do modelo treinado e do CSV de exemplo)."""
from pathlib import Path

import pytest

from cgm import config as C

RAIZ = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(
    not (C.PASTA_MODELOS / "modelo_producao.joblib").is_file()
    or not (C.PASTA_ENTRADAS / "CGMacros-018_d1_d6.csv").is_file(),
    reason="precisa de models/ e data/entradas/ (fora do Git)")


def _app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("modo", ["quantidades", "cardapio"])
def test_demonstracao_completa(modo):
    at = _app()
    assert "CGMacros-018" in at.caption[0].value
    at.radio(key="modo").set_value(modo).run()
    at.button(key="otimizar").click().run()
    assert not at.exception, at.exception
    assert any("Concluído" in s.value for s in at.success)
    metricas = [m.label for m in at.metric]
    assert metricas.count("Redução prevista pelo modelo") >= 3       # 3 planos (+ simulador)
    textos = " ".join(m.value for m in at.markdown)
    assert "Redução prevista pelo modelo" in textos                   # frases do "Por quê?"
    at.radio(key="plano_porque").set_value("Intenso").run()
    legenda = next(c.value for c in at.caption if "Contribuições por Shapley exato" in c.value)
    assert "A soma das contribuições é a diferença na glicose de D9 prevista: plano − manter." in legenda
    assert "A redução exibida usa o sinal oposto: manter − plano." in legenda
    sliders = [s for s in at.slider if s.key and s.key.startswith("sim_")]
    assert sliders
    antes = at.metric[-3].value
    sliders[0].set_value(-20 if sliders[0].value != -20 else -10).run()
    assert not at.exception, at.exception
    assert at.metric[-3].value != antes or sliders[0].label.endswith("sem efeito no modelo")


def test_liberar_limite_mostra_aviso():
    at = _app()
    at.radio(key="modo").set_value("cardapio").run()
    at.checkbox(key="liberar").check().run()
    assert any("extrapola" in w.value for w in at.warning)
