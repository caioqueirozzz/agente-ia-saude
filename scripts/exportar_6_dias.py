"""Gera um CSV só com D1–D6 de um participante, no formato de entrada do recomendador.

Uso: python scripts/exportar_6_dias.py CGMacros-001 [CGMacros-002 ...]   (ou --todos)
Saída: data/entradas/<participante>_d1_d6.csv (fora do Git).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cgm import config as C  # noqa: E402
from cgm.coorte import preparar_coorte, serie_d1_d6  # noqa: E402

COLUNAS = ["timestamp", "libre_gl", "dexcom_gl", "hr", "calories_activity", "mets", "meal_type",
           "calories", "carbs", "protein", "fat", "fiber", "amount_consumed", "image_path"]


def exportar(coorte, subject):
    s = serie_d1_d6(coorte, subject)
    s = s[[c for c in COLUNAS if c in s]]
    destino = C.PASTA_ENTRADAS / f"{subject}_d1_d6.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(destino, index=False)
    return destino, s["timestamp"].dt.date.nunique()


def main(args):
    if not args:
        print(__doc__)
        return 1
    coorte = preparar_coorte()
    ids = (coorte.janelas.loc[coorte.janelas.elegivel_inferencia, "subject"].tolist()
           if args == ["--todos"] else args)
    for subject in ids:
        destino, n = exportar(coorte, subject)
        print(f"{subject}: {n} dias → {destino.relative_to(C.RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
