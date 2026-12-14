"""Teste de fumaça para o executável empacotado (Windows, Linux e macOS).

Uso:
    python desktop/verificar_executavel.py dist/SSD-Reservatorios/SSD-Reservatorios.exe
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def _requisicao(opener, metodo, url, corpo=None, timeout=60):
    dados = json.dumps(corpo).encode("utf-8") if corpo is not None else None
    cabecalhos = {"Content-Type": "application/json"} if dados is not None else {}
    req = urllib.request.Request(url, data=dados, headers=cabecalhos, method=metodo)
    with opener.open(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Informe o caminho do executável como primeiro argumento.")

    exe = Path(sys.argv[1]).resolve()
    if not exe.is_file():
        raise SystemExit(f"Executável não encontrado: {exe}")

    porta = 18765
    base = f"http://127.0.0.1:{porta}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    print(f"1. Iniciando executável: {exe}", flush=True)
    proc = subprocess.Popen([str(exe), "--servidor", f"--porta={porta}"], cwd=str(exe.parent))
    try:
        pronto = False
        for tentativa in range(90):
            codigo = proc.poll()
            if codigo is not None:
                raise RuntimeError(f"Executável encerrou prematuramente com código {codigo}")
            try:
                status, _ = _requisicao(opener, "GET", f"{base}/api/reservatorios", timeout=2)
                if status == 200:
                    print(f"   Servidor pronto na tentativa {tentativa} (HTTP 200)", flush=True)
                    pronto = True
                    break
            except Exception:
                time.sleep(0.5)
        if not pronto:
            raise RuntimeError("O servidor interno não respondeu dentro do limite de 45 s.")

        print("2. Verificando interface HTML, 155 reservatórios e mapa...", flush=True)
        status, html = _requisicao(opener, "GET", f"{base}/", timeout=10)
        assert status == 200 and b"<html" in html.lower(), "HTML inválido"

        status, res_bytes = _requisicao(opener, "GET", f"{base}/api/reservatorios", timeout=10)
        reservatorios = json.loads(res_bytes.decode("utf-8"))
        assert status == 200 and len(reservatorios) == 155, f"Esperados 155 reservatórios, obtidos {len(reservatorios)}"

        status, mapa_bytes = _requisicao(opener, "GET", f"{base}/api/mapa/acudes", timeout=10)
        mapa = json.loads(mapa_bytes.decode("utf-8"))
        assert status == 200 and len(mapa) == 155, f"Esperados 155 açudes no mapa, obtidos {len(mapa)}"

        print("3. Verificando simulação de referência (Flor do Campo, 1911-2021)...", flush=True)
        fc = next(x for x in reservatorios if x["CORPO"] == "Flor do Campo")
        cap = float(fc["capacidade_hm3"])
        status, sim_bytes = _requisicao(
            opener,
            "POST",
            f"{base}/api/simular",
            {
                "reservatorios": [{
                    "nome": fc["CORPO"],
                    "cod": str(fc["COD"]),
                    "capacidade": cap,
                    "est_evap": str(fc["Est. Evap."]),
                    "vol_inicial": cap * 0.5,
                    "demanda": 0.06,
                    "gatilho": 0.0,
                }],
                "modo": "Individual",
                "vazao_conjunta": 0.0,
                "mes_inicial": "JAN",
                "ano_inicial": 1911,
                "mes_final": "DEZ",
                "ano_final": 2021,
            },
            timeout=90,
        )
        sim_out = json.loads(sim_bytes.decode("utf-8"))
        falhas_fc = sim_out["resultados"][0]["indicadores"]["meses_falha"]
        assert status == 200 and falhas_fc == 188, f"Flor do Campo: esperado 188 falhas, obtido {falhas_fc}"
        print(f"   Flor do Campo OK: {falhas_fc} meses com falha", flush=True)

        print("4. Verificando relatório PDF...", flush=True)
        status, pdf_bytes = _requisicao(
            opener,
            "POST",
            f"{base}/api/relatorio/pdf",
            {
                "meta": {"titulo": "Flor do Campo", "modo": "Individual", "periodo": "JAN/1911-DEZ/2021"},
                "resultados": sim_out["resultados"],
                "indicadores_sistema": sim_out["indicadores_sistema"],
            },
            timeout=30,
        )
        assert status == 200 and pdf_bytes.startswith(b"%PDF-"), "PDF inválido"
        print(f"   PDF OK: {len(pdf_bytes)} bytes", flush=True)

        print("5. Verificando previsão k-NN calibrada...", flush=True)
        status, knn_bytes = _requisicao(
            opener,
            "POST",
            f"{base}/api/previsao-knn/cenarios",
            {
                "reservatorio": "Carnaubal",
                "mes_emissao": 12,
                "conjunto": "ambos",
                "incluir_cenarios": False,
                "calibrar": True,
            },
            timeout=60,
        )
        knn_out = json.loads(knn_bytes.decode("utf-8"))
        assert status == 200 and knn_out["calibracao"]["ativa"], "k-NN calibrado falhou"
        print(f"   k-NN OK: CRPSS={knn_out['desempenho']['crpss']:.4f}", flush=True)

        print("6. Verificando otimizador Pareto (NSGA-II)...", flush=True)
        status, par_bytes = _requisicao(
            opener,
            "POST",
            f"{base}/api/otimizador/pareto",
            {
                "reservatorio": "Acarape do Meio",
                "durb_m3s": 0.1,
                "dsupl_m3s": 0.0,
                "prob": 0.25,
                "ninicio": 7,
                "mes_inicio": 1,
                "ano_inicio": 1911,
                "mes_fim": 12,
                "ano_fim": 2021,
                "frac_durb": [1.0, 0.9, 0.7, 0.5],
                "frac_dsup": [1.0, 0.9, 0.7, 0.5],
                "quantidade_faixas": 4,
                "populacao": 20,
                "geracoes": 5,
                "seed": 1,
            },
            timeout=90,
        )
        assert status == 200 and b"sucesso" in par_bytes, "Otimizador Pareto falhou"
        print("   Pareto OK!", flush=True)
        print("VERIFICAÇÃO DO EXECUTÁVEL CONCLUÍDA COM SUCESSO!", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
