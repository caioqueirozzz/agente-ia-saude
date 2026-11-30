"""Abre o app, percorre a demonstração e salva um print de cada aba em figuras/app_*.png (plano B).

Usa o Chrome instalado no sistema via Playwright (sem baixar navegador).
Uso: python scripts/capturar_app.py [--modo cardapio]
"""
import argparse
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

RAIZ = Path(__file__).resolve().parent.parent
FIG = RAIZ / "figuras"
PORTA = 8599
ABAS = [("Paciente", "paciente"), ("Preferências", "preferencias"), ("Evolução ao vivo", "evolucao"),
        ("Planos", "planos"), ("Por quê?", "porque"), ("Simulador \"e se…\"", "simulador"),
        ("Bastidores", "bastidores")]


def esperar_servidor(url, limite=60):
    t0 = time.time()
    while time.time() - t0 < limite:
        try:
            urllib.request.urlopen(url + "/_stcore/health", timeout=2)
            return time.time() - t0
        except OSError:
            time.sleep(0.3)
    raise RuntimeError("Streamlit não respondeu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", default="quantidades", choices=["quantidades", "cardapio"])
    args = ap.parse_args()
    url = f"http://localhost:{PORTA}"
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(RAIZ / "app.py"),
                             "--server.port", str(PORTA), "--server.headless", "true",
                             "--browser.gatherUsageStats", "false", "--theme.base", "light"],
                            cwd=RAIZ, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t_servidor = esperar_servidor(url)
        with sync_playwright() as p:
            nav = p.chromium.launch(channel="chrome", headless=True)
            pagina = nav.new_page(viewport={"width": 1440, "height": 1900}, device_scale_factor=1)
            t0 = time.time()
            pagina.goto(url)
            pagina.get_by_text("Totais diários registrados").wait_for(timeout=60_000)
            t_carga = time.time() - t0
            sufixo = "" if args.modo == "quantidades" else "_cardapio"

            def aba(rotulo):
                pagina.get_by_role("tab", name=rotulo).click()
                time.sleep(1.0)

            def foto(nome):
                pagina.screenshot(path=str(FIG / f"app_{nome}{sufixo}.png"))

            if args.modo == "cardapio":
                aba("Preferências")
                pagina.get_by_text("Cardápio: repetir refeições").click()
                time.sleep(1.5)
            for rotulo, nome in ABAS:
                aba(rotulo)
                if nome == "evolucao":
                    t0 = time.time()
                    pagina.get_by_role("button", name="Otimizar").click()
                    pagina.get_by_text("Concluído em").wait_for(timeout=60_000)
                    t_otim = time.time() - t0
                    time.sleep(1.0)
                if nome == "simulador":
                    pagina.get_by_role("tabpanel").get_by_text("Equilibrado", exact=True).click()
                    time.sleep(1.5)
                if args.modo == "cardapio" and nome not in {"planos", "porque"}:
                    continue
                foto(nome)
            nav.close()
        print(f"Servidor pronto em {t_servidor:.1f} s; página carregada em {t_carga:.1f} s; "
              f"otimização (clique até 'Concluído') em {t_otim:.1f} s.")
    finally:
        proc.terminate()
        proc.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
