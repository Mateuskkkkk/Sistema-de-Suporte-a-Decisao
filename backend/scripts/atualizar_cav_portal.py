"""Atualiza as curvas Cota-Área-Volume (CAV) e capacidades no banco a partir do Portal Hidrológico do Ceará.

Uso (na pasta backend):
    python scripts/atualizar_cav_portal.py [--banco banco_site.db] [--seco] [--so-cav]

O script consulta os endpoints públicos do Portal Hidrológico do Ceará (COGERH/FUNCEME):
- https://www.hidro.ce.gov.br/reservatorio-cav?reservatorio_id=<COD>
  Retorna cota (m), volume (m³) e área (km²).
- https://www.hidro.ce.gov.br/reservatorio-nivel?data=AAAA-MM-DD
  Retorna capacidade (hm³) e cota de sangria (m) dos açudes monitorados.

Os resultados são gravados em uma única transação nas tabelas `cav`, `acudes`
(colunas `CAPAC (m³)` e `CSANGR`, exceto com `--so-cav`) e `cav_fonte`.
O backend só lê o SQLite: nada é baixado durante as requisições da API.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sqlite3
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
DB_PADRAO = BACKEND / "banco_site.db"
URL_CAV = "https://www.hidro.ce.gov.br/reservatorio-cav?reservatorio_id={cod}"
URL_NIVEL = "https://www.hidro.ce.gov.br/reservatorio-nivel?data={data}"
FONTE = "Portal Hidrológico do Ceará (COGERH/FUNCEME)"
USER_AGENT = "SSD-Reservatorios-CE/2.0"


def _baixar_json(url: str, tentativas: int = 3, timeout: int = 25) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for tentativa in range(tentativas):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if tentativa == tentativas - 1:
                raise
            time.sleep(1.0 * (tentativa + 1))
    raise RuntimeError(f"Falha ao consultar {url}")


def buscar_metadados_portal(data_base: dt.date | None = None) -> tuple[str, dict[str, dict]]:
    """Busca capacidade e cota de sangria em /reservatorio-nivel tentando até 7 dias para trás."""
    inicio = data_base or dt.date.today()
    for dias in range(7):
        data_str = (inicio - dt.timedelta(days=dias)).isoformat()
        try:
            payload = _baixar_json(URL_NIVEL.format(data=data_str))
        except Exception:
            continue
        lista = (payload.get("data") or {}).get("list") or []
        if lista:
            mapa: dict[str, dict] = {}
            for item in lista:
                res = item.get("reservatorio") or {}
                if res.get("id") is not None:
                    mapa[str(res["id"])] = res
            return data_str, mapa
    raise RuntimeError("Não foi possível obter a lista de reservatórios em /reservatorio-nivel.")


def validar_e_ordenar_cav(cod: str, lista: list[dict]) -> list[tuple[str, float, float, float]]:
    if len(lista) < 2:
        raise ValueError(f"COD {cod}: curva CAV com menos de 2 pontos ({len(lista)}).")

    pontos: list[tuple[float, float, float]] = []
    for item in lista:
        cota = float(item["cota"])
        volume = float(item["volume"])
        area = float(item["area"])
        if not (math.isfinite(cota) and math.isfinite(volume) and math.isfinite(area)):
            raise ValueError(f"COD {cod}: valor não finito na curva CAV.")
        if volume < -1e-6 or area < -1e-6:
            raise ValueError(f"COD {cod}: volume ou área negativos ({volume}, {area}).")
        pontos.append((cota, max(volume, 0.0), max(area, 0.0)))

    pontos.sort(key=lambda t: (t[0], t[1]))

    # Remove duplicatas exatas de (cota, volume, area) preservando ordem crescente.
    limpos: list[tuple[str, float, float, float]] = []
    for cota, volume, area in pontos:
        if limpos and abs(limpos[-1][1] - cota) < 1e-9 and abs(limpos[-1][2] - volume) < 1e-6:
            continue
        limpos.append((cod, cota, volume, area))

    if len(limpos) < 2:
        raise ValueError(f"COD {cod}: menos de 2 pontos distintos na curva CAV.")
    return limpos


def buscar_todas_cavs(codigos: list[str], workers: int = 8) -> dict[str, list[tuple[str, float, float, float]]]:
    def _um(cod: str) -> tuple[str, list[tuple[str, float, float, float]]]:
        payload = _baixar_json(URL_CAV.format(cod=cod))
        lista = (payload.get("data") or {}).get("list") or []
        return cod, validar_e_ordenar_cav(cod, lista)

    resultado: dict[str, list[tuple[str, float, float, float]]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futuros = [pool.submit(_um, cod) for cod in codigos]
        for fut in as_completed(futuros):
            cod, linhas = fut.result()
            resultado[cod] = linhas
    return resultado


def cav_igual(antiga: list[tuple[float, float, float]], nova: list[tuple[str, float, float, float]]) -> bool:
    if len(antiga) != len(nova):
        return False
    for (c0, v0, a0), (_, c1, v1, a1) in zip(antiga, nova):
        if abs(float(c0) - c1) > 1e-6 or abs(float(v0) - v1) > 1e-3 or abs(float(a0) - a1) > 1e-6:
            return False
    return True


def atualizar_banco(caminho_db: Path, seco: bool = False, so_cav: bool = False, workers: int = 8) -> dict:
    con = sqlite3.connect(caminho_db)
    try:
        cur = con.cursor()
        acudes = cur.execute(
            'SELECT COD, CORPO, "CAPAC (m³)", CSANGR FROM acudes ORDER BY CAST(COD AS INTEGER)'
        ).fetchall()
        codigos = [str(row[0]) for row in acudes]

        data_consulta, metadados = buscar_metadados_portal()
        cavs_novas = buscar_todas_cavs(codigos, workers=workers)

        cav_mudaram = 0
        acudes_mudaram = 0
        total_linhas_novas = 0
        avisos: list[str] = []

        alteracoes_acudes: list[tuple[int, float | None, str]] = []
        for cod, corpo, cap_atual, csangr_atual in acudes:
            cod = str(cod)
            nova = cavs_novas[cod]
            total_linhas_novas += len(nova)

            antiga = cur.execute(
                'SELECT COTA, "VOLUME (m³)", "AREA (km²)" FROM cav WHERE COD = ? ORDER BY COTA ASC, "VOLUME (m³)" ASC',
                (cod,),
            ).fetchall()
            if not cav_igual(antiga, nova):
                cav_mudaram += 1

            vmax_cav = max(r[2] for r in nova)
            novo_cap = cap_atual
            novo_csangr = csangr_atual

            if not so_cav and cod in metadados:
                info = metadados[cod]
                cap_hm3 = info.get("capacidade")
                csangr_portal = info.get("cota_sangria")
                if cap_hm3 is not None and float(cap_hm3) > 0:
                    cap_m3 = int(round(float(cap_hm3) * 1_000_000))
                    if cap_m3 > vmax_cav * 1.005:
                        avisos.append(
                            f"COD {cod} ({corpo}): capacidade do Portal ({cap_m3/1e6:.2f} hm³) "
                            f"excede o máximo da CAV ({vmax_cav/1e6:.2f} hm³); mantendo valor anterior."
                        )
                    else:
                        novo_cap = cap_m3
                if csangr_portal is not None and math.isfinite(float(csangr_portal)):
                    novo_csangr = float(csangr_portal)

                mudou_cap = novo_cap != cap_atual
                mudou_csangr = (novo_csangr is not None) and (
                    csangr_atual is None or abs(float(novo_csangr) - float(csangr_atual)) > 1e-6
                )
                if mudou_cap or mudou_csangr:
                    acudes_mudaram += 1
                    alteracoes_acudes.append((novo_cap, novo_csangr, cod))
            else:
                if cap_atual and float(cap_atual) > vmax_cav * 1.005:
                    avisos.append(
                        f"COD {cod} ({corpo}): CAPAC (m³) atual ({cap_atual/1e6:.2f} hm³) "
                        f"excede o máximo da nova CAV ({vmax_cav/1e6:.2f} hm³)."
                    )

        if not seco:
            agora_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            with con:
                for cod in codigos:
                    con.execute("DELETE FROM cav WHERE COD = ?", (cod,))
                    con.executemany(
                        'INSERT INTO cav ("COD", "COTA", "VOLUME (m³)", "AREA (km²)") VALUES (?, ?, ?, ?)',
                        cavs_novas[cod],
                    )
                if alteracoes_acudes:
                    con.executemany(
                        'UPDATE acudes SET "CAPAC (m³)" = ?, CSANGR = ? WHERE COD = ?',
                        alteracoes_acudes,
                    )
                con.execute("CREATE INDEX IF NOT EXISTS idx_vazoes_nome ON vazoes(nome_reservatorio)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_cav_cod ON cav(COD)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_plano_secas_cod ON plano_secas(COD)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_acudes_cod ON acudes(COD)")
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS cav_fonte (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        fonte TEXT NOT NULL,
                        url_cav TEXT NOT NULL,
                        url_nivel TEXT NOT NULL,
                        data_consulta TEXT NOT NULL,
                        total_acudes INTEGER NOT NULL,
                        cav_atualizados INTEGER NOT NULL,
                        acudes_atualizados INTEGER NOT NULL,
                        atualizado_em TEXT NOT NULL
                    )
                    """
                )
                con.execute(
                    """
                    INSERT OR REPLACE INTO cav_fonte
                        (id, fonte, url_cav, url_nivel, data_consulta, total_acudes,
                         cav_atualizados, acudes_atualizados, atualizado_em)
                    VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        FONTE,
                        URL_CAV,
                        URL_NIVEL.format(data=data_consulta),
                        data_consulta,
                        len(codigos),
                        cav_mudaram,
                        acudes_mudaram,
                        agora_utc,
                    ),
                )

        return {
            "data_consulta": data_consulta,
            "total_acudes": len(codigos),
            "monitorados_portal": sum(1 for c in codigos if c in metadados),
            "cav_mudaram": cav_mudaram,
            "acudes_mudaram": acudes_mudaram,
            "total_linhas_cav_acudes": total_linhas_novas,
            "avisos": avisos,
            "seco": seco,
            "so_cav": so_cav,
        }
    finally:
        con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banco", type=Path, default=DB_PADRAO, help="Caminho para o banco SQLite.")
    parser.add_argument("--seco", action="store_true", help="Apenas consulta e mostra o resumo sem gravar no banco.")
    parser.add_argument("--so-cav", action="store_true", help="Atualiza apenas a tabela cav, sem alterar CAPAC/CSANGR em acudes.")
    parser.add_argument("--workers", type=int, default=8, help="Número de conexões paralelas.")
    args = parser.parse_args()

    resumo = atualizar_banco(args.banco, seco=args.seco, so_cav=args.so_cav, workers=args.workers)
    modo = "SIMULAÇÃO (--seco)" if resumo["seco"] else "GRAVADO"
    print(f"[{modo}] Banco: {args.banco}")
    print(f"Fonte: {FONTE} (data nível: {resumo['data_consulta']})")
    print(f"Açudes processados: {resumo['total_acudes']} ({resumo['monitorados_portal']} com metadados em /reservatorio-nivel)")
    print(f"Curvas CAV alteradas: {resumo['cav_mudaram']} (total de pontos dos 155 açudes: {resumo['total_linhas_cav_acudes']})")
    print(f"Registros de acudes atualizados (CAPAC/CSANGR): {resumo['acudes_mudaram']}")
    for aviso in resumo["avisos"]:
        print("AVISO:", aviso)


if __name__ == "__main__":
    main()
