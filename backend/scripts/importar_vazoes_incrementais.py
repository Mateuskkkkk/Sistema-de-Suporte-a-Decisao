"""Importa séries mensais de vazões incrementais (Anexo 15) para `banco_site.db`.

Cria a tabela `vazoes_incrementais` (mesmo esquema de `vazoes`), com índice em
`nome_reservatorio`, preservando integralmente a tabela `vazoes` (vazões totais).

Uso:
    python scripts/importar_vazoes_incrementais.py caminho/para/ANEXO-15.xlsx
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import openpyxl

MESES = [
    "JAN", "FEV", "MAR", "ABR", "MAI", "JUN",
    "JUL", "AGO", "SET", "OUT", "NOV", "DEZ",
]


def importar_planilha(xlsx_path: Path, db_path: Path, seco: bool = False) -> dict:
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Planilha não encontrada: {xlsx_path}")
    if not db_path.exists():
        raise FileNotFoundError(f"Banco SQLite não encontrado: {db_path}")

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    registros: list[tuple[str, int, str, float]] = []
    acudes_importados: list[str] = []

    try:
        for nome in wb.sheetnames:
            ws = wb[nome]
            qtd_acude = 0
            for row in ws.iter_rows(min_row=2, values_only=True):
                if not row or row[0] is None:
                    continue
                ano_txt = str(row[0]).strip()
                if not ano_txt.isdigit():
                    continue
                ano = int(ano_txt)
                for idx, mes in enumerate(MESES):
                    val = row[idx + 1] if idx + 1 < len(row) else None
                    if val is None or str(val).strip() == "":
                        continue
                    registros.append((nome, ano, mes, float(val)))
                    qtd_acude += 1
            if qtd_acude > 0:
                acudes_importados.append(nome)
    finally:
        wb.close()

    resumo = {
        "total_abas": len(acudes_importados),
        "total_registros": len(registros),
        "ano_min": min(r[1] for r in registros) if registros else None,
        "ano_max": max(r[1] for r in registros) if registros else None,
    }

    if seco:
        return resumo

    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        cur.execute("DROP TABLE IF EXISTS vazoes_incrementais")
        cur.execute(
            """
            CREATE TABLE "vazoes_incrementais" (
                "nome_reservatorio" TEXT,
                "Ano" INTEGER,
                "Mês" TEXT,
                "Vazão (m³/s)" REAL
            )
            """
        )
        cur.executemany(
            'INSERT INTO vazoes_incrementais ("nome_reservatorio", "Ano", "Mês", "Vazão (m³/s)") '
            "VALUES (?, ?, ?, ?)",
            registros,
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_vazoes_inc_nome "
            "ON vazoes_incrementais(nome_reservatorio)"
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS vazoes_incrementais_fonte (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                fonte TEXT NOT NULL,
                arquivo TEXT NOT NULL,
                total_acudes INTEGER NOT NULL,
                total_registros INTEGER NOT NULL,
                periodo TEXT NOT NULL,
                atualizado_em TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            INSERT INTO vazoes_incrementais_fonte (
                id, fonte, arquivo, total_acudes, total_registros, periodo, atualizado_em
            ) VALUES (1, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                fonte = excluded.fonte,
                arquivo = excluded.arquivo,
                total_acudes = excluded.total_acudes,
                total_registros = excluded.total_registros,
                periodo = excluded.periodo,
                atualizado_em = excluded.atualizado_em
            """,
            (
                "Anexo 15 — Séries de Vazões Incrementais Oficiais (m³/s)",
                xlsx_path.name,
                resumo["total_abas"],
                resumo["total_registros"],
                f"{resumo['ano_min']}-{resumo['ano_max']}",
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ),
        )
        cur.execute("ANALYZE")
        con.commit()
    finally:
        con.close()

    return resumo


def main() -> None:
    parser = argparse.ArgumentParser(description="Importa vazões incrementais para banco_site.db")
    parser.add_argument("xlsx", type=Path, help="Caminho para a planilha XLSX do Anexo 15")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(os.environ.get("BANCO_SITE_DB") or Path(__file__).resolve().parents[1] / "banco_site.db"),
        help="Caminho para banco_site.db",
    )
    parser.add_argument("--seco", action="store_true", help="Apenas lê e exibe resumo sem gravar")
    args = parser.parse_args()

    resumo = importar_planilha(args.xlsx, args.db, seco=args.seco)
    print(
        f"OK ({'modo seco' if args.seco else 'gravado'}): "
        f"{resumo['total_abas']} açudes, {resumo['total_registros']} registros "
        f"({resumo['ano_min']}-{resumo['ano_max']})"
    )


if __name__ == "__main__":
    main()
