"""Importação de série mensal, curva CAV e evaporação de reservatório próprio (CSV ou XLSX).

Aceita arquivos CSV (separados por vírgula ou ponto e vírgula, com ponto ou
vírgula decimal) e planilhas Excel (.xlsx). Numa planilha Excel:
- a primeira aba (ou aba chamada 'Vazoes'/'Serie') fornece Ano, Mês e Vazão (m³/s);
- uma aba opcional 'CAV' fornece Volume (hm³ ou m³) e Área (km²);
- uma aba opcional 'Evaporacao' fornece os 12 valores mensais em mm (JAN a DEZ).
"""
from __future__ import annotations

import base64
import csv
import io
import math
import unicodedata
from pathlib import Path

import openpyxl

from simulador import MESES, ORDEM_MESES

MESES_EXTENSO = {
    "JANEIRO": 1, "FEVEREIRO": 2, "MARCO": 3, "ABRIL": 4, "MAIO": 5, "JUNHO": 6,
    "JULHO": 7, "AGOSTO": 8, "SETEMBRO": 9, "OUTUBRO": 10, "NOVEMBRO": 11, "DEZEMBRO": 12,
}


def _norm(texto) -> str:
    s = unicodedata.normalize("NFKD", str(texto or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.lower().strip().split())


def _parse_float(valor) -> float:
    if isinstance(valor, (int, float)):
        num = float(valor)
        if not math.isfinite(num):
            raise ValueError("Valor numérico inválido.")
        return num
    texto = str(valor or "").strip()
    if not texto:
        raise ValueError("Campo numérico vazio.")
    # Trata formatos '1.234,56' e '12,34' sem quebrar '12.34'
    if "," in texto and "." in texto:
        if texto.rfind(",") > texto.rfind("."):
            texto = texto.replace(".", "").replace(",", ".")
        else:
            texto = texto.replace(",", "")
    elif "," in texto:
        texto = texto.replace(",", ".")
    num = float(texto)
    if not math.isfinite(num):
        raise ValueError("Valor numérico inválido.")
    return num


def _parse_mes(valor) -> int:
    if isinstance(valor, (int, float)) and math.isfinite(valor):
        m = int(round(float(valor)))
        if 1 <= m <= 12:
            return m
    texto = _norm(valor).upper()
    if texto.isdigit():
        m = int(texto)
        if 1 <= m <= 12:
            return m
    if texto[:3] in ORDEM_MESES:
        return ORDEM_MESES[texto[:3]]
    if texto in MESES_EXTENSO:
        return MESES_EXTENSO[texto]
    raise ValueError(f"Mês inválido: {valor!r}.")


def _achar_coluna(cabecalho: list[str], candidatos: tuple[str, ...]) -> int | None:
    norm_cols = [_norm(c) for c in cabecalho]
    for cand in candidatos:
        for idx, col in enumerate(norm_cols):
            if col == cand or cand in col:
                return idx
    return None


def _ler_linhas_csv(dados: bytes) -> list[list]:
    texto = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            texto = dados.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if texto is None:
        raise ValueError("Não foi possível decodificar o arquivo CSV.")
    amostra = texto[:4096]
    delimitador = ";" if amostra.count(";") >= amostra.count(",") else ","
    leitor = csv.reader(io.StringIO(texto), delimiter=delimitador)
    return [linha for linha in leitor if any(str(c).strip() for c in linha)]


def _detectar_colunas_matriz(cabecalho: list[str]) -> tuple[int, dict[int, int]] | None:
    """Detecta formato matriz (Ano × JAN..DEZ). Retorna (idx_ano, {mes_num: idx_col})."""
    mes_cols: dict[int, int] = {}
    for idx, col in enumerate(cabecalho):
        txt = _norm(col).upper()
        if not txt:
            continue
        if txt in ORDEM_MESES:
            mes_cols[ORDEM_MESES[txt]] = idx
        elif txt in MESES_EXTENSO:
            mes_cols[MESES_EXTENSO[txt]] = idx
    if len(mes_cols) < 12:
        return None
    idx_ano = _achar_coluna(cabecalho, ("ano", "year"))
    if idx_ano is None:
        usados = set(mes_cols.values())
        for idx in range(len(cabecalho)):
            if idx not in usados:
                idx_ano = idx
                break
    if idx_ano is None:
        return None
    return idx_ano, mes_cols


def _parse_serie(linhas: list[list]) -> list[dict]:
    if len(linhas) < 2:
        raise ValueError("A planilha de vazões precisa de cabeçalho e ao menos uma linha de dados.")
    cab = [str(c or "") for c in linhas[0]]

    # Formato matriz: primeira coluna = Ano (mesmo sem título) e 12 colunas JAN..DEZ
    matriz = _detectar_colunas_matriz(cab)
    if matriz is not None:
        idx_ano, mes_cols = matriz
        por_data: dict[tuple[int, int], float] = {}
        for num_linha, row in enumerate(linhas[1:], start=2):
            if len(row) <= idx_ano or row[idx_ano] is None or str(row[idx_ano]).strip() == "":
                continue
            try:
                ano = int(round(_parse_float(row[idx_ano])))
            except Exception as exc:
                raise ValueError(f"Linha {num_linha}: ano inválido ({row[idx_ano]!r}).") from exc
            for mes_num, idx_col in mes_cols.items():
                if len(row) <= idx_col or row[idx_col] is None or str(row[idx_col]).strip() == "":
                    continue
                try:
                    vazao = _parse_float(row[idx_col])
                except Exception as exc:
                    raise ValueError(f"Linha {num_linha} ({MESES[mes_num - 1]}): {exc}") from exc
                if vazao < 0:
                    raise ValueError(f"Linha {num_linha} ({MESES[mes_num - 1]}): a vazão não pode ser negativa.")
                por_data[(ano, mes_num)] = vazao
        if not por_data:
            raise ValueError("Nenhuma linha válida de vazão encontrada no arquivo.")
        return [
            {"ano": ano, "mes": MESES[mes - 1], "mes_num": mes, "vazao_m3s": por_data[(ano, mes)]}
            for ano, mes in sorted(por_data)
        ]

    idx_ano = _achar_coluna(cab, ("ano", "year"))
    idx_mes = _achar_coluna(cab, ("mes", "month"))
    idx_vazao = _achar_coluna(cab, ("vazao", "afluencia", "flow", "q"))
    idx_data = _achar_coluna(cab, ("data", "date"))

    if idx_vazao is None:
        raise ValueError("Coluna de vazão não encontrada (use cabeçalho como 'Vazão (m³/s)' ou 'vazao').")
    if (idx_ano is None or idx_mes is None) and idx_data is None:
        raise ValueError("Informe as colunas 'Ano' e 'Mês' (ou uma coluna 'Data' no formato AAAA-MM).")

    por_data: dict[tuple[int, int], float] = {}
    for num_linha, row in enumerate(linhas[1:], start=2):
        if len(row) <= idx_vazao or row[idx_vazao] is None or str(row[idx_vazao]).strip() == "":
            continue
        try:
            if idx_ano is not None and idx_mes is not None:
                ano = int(round(_parse_float(row[idx_ano])))
                mes = _parse_mes(row[idx_mes])
            else:
                partes = str(row[idx_data]).strip().replace("/", "-").split("-")
                if len(partes) >= 2 and len(partes[0]) == 4:
                    ano, mes = int(partes[0]), _parse_mes(partes[1])
                elif len(partes) >= 2:
                    mes, ano = _parse_mes(partes[0]), int(partes[-1])
                else:
                    raise ValueError(f"Data inválida: {row[idx_data]!r}")
            vazao = _parse_float(row[idx_vazao])
        except Exception as exc:
            raise ValueError(f"Linha {num_linha}: {exc}") from exc
        if vazao < 0:
            raise ValueError(f"Linha {num_linha}: a vazão não pode ser negativa.")
        por_data[(ano, mes)] = vazao

    if not por_data:
        raise ValueError("Nenhuma linha válida de vazão encontrada no arquivo.")

    return [
        {"ano": ano, "mes": MESES[mes - 1], "mes_num": mes, "vazao_m3s": por_data[(ano, mes)]}
        for ano, mes in sorted(por_data)
    ]


def _parse_cav(linhas: list[list]) -> list[dict]:
    if len(linhas) < 3:
        raise ValueError("A curva CAV precisa de cabeçalho e ao menos 2 pontos.")
    cab = [str(c or "") for c in linhas[0]]
    idx_vol = _achar_coluna(cab, ("volume", "vol"))
    idx_area = _achar_coluna(cab, ("area",))
    if idx_vol is None or idx_area is None:
        raise ValueError("A aba CAV precisa das colunas 'Volume' e 'Área'.")
    vol_em_m3 = "m3" in _norm(cab[idx_vol]).replace("³", "3") and "hm3" not in _norm(cab[idx_vol]).replace("³", "3")
    area_em_ha = "(ha" in _norm(cab[idx_area]) or _norm(cab[idx_area]).endswith(" ha")

    pontos = []
    for num_linha, row in enumerate(linhas[1:], start=2):
        if len(row) <= max(idx_vol, idx_area):
            continue
        if row[idx_vol] is None or row[idx_area] is None or str(row[idx_vol]).strip() == "" or str(row[idx_area]).strip() == "":
            continue
        v = _parse_float(row[idx_vol])
        a = _parse_float(row[idx_area])
        if v < 0 or a < 0:
            raise ValueError(f"CAV linha {num_linha}: volume e área não podem ser negativos.")
        vol_hm3 = v / 1e6 if vol_em_m3 else v
        area_km2 = a / 100.0 if area_em_ha else a
        pontos.append((vol_hm3, area_km2))
    pontos.sort(key=lambda t: t[0])
    if len(pontos) < 2:
        raise ValueError("A curva CAV precisa de ao menos 2 pontos válidos.")
    return [{"volume_hm3": v, "area_km2": a} for v, a in pontos]


def _parse_evaporacao(linhas: list[list]) -> list[float]:
    if len(linhas) < 2:
        raise ValueError("A aba de evaporação está vazia.")
    cab = [_norm(c).upper() for c in linhas[0]]
    # Formato horizontal: colunas JAN..DEZ
    if all(m in cab for m in MESES):
        row = linhas[1]
        return [max(0.0, _parse_float(row[cab.index(m)])) for m in MESES]
    # Formato vertical: coluna Mês e coluna Evaporação (mm)
    idx_mes = _achar_coluna(linhas[0], ("mes", "month"))
    idx_evap = _achar_coluna(linhas[0], ("evap", "mm", "valor"))
    if idx_mes is not None and idx_evap is not None:
        mapa = {}
        for row in linhas[1:]:
            if len(row) <= max(idx_mes, idx_evap):
                continue
            if row[idx_evap] is None or str(row[idx_evap]).strip() == "":
                continue
            mapa[_parse_mes(row[idx_mes])] = max(0.0, _parse_float(row[idx_evap]))
        if len(mapa) == 12:
            return [mapa[m] for m in range(1, 13)]
    raise ValueError("A aba de evaporação deve conter os 12 meses (JAN a DEZ) em mm.")


def analisar_arquivo_personalizado(nome_arquivo: str, conteudo_base64: str) -> dict:
    try:
        dados = base64.b64decode(conteudo_base64)
    except Exception as exc:
        raise ValueError("Conteúdo base64 inválido.") from exc
    if not dados:
        raise ValueError("Arquivo vazio.")

    ext = Path(nome_arquivo or "serie.csv").suffix.lower()
    nome_sugerido = Path(nome_arquivo or "Reservatório próprio").stem.replace("_", " ").strip() or "Reservatório próprio"
    cav = None
    evap = None

    if ext in {".xlsx", ".xlsm"}:
        wb = openpyxl.load_workbook(io.BytesIO(dados), data_only=True, read_only=True)
        try:
            nomes_abas = wb.sheetnames
            aba_vazoes = nomes_abas[0]
            for nm in nomes_abas:
                if _norm(nm) in {"vazoes", "vazao", "serie", "afluencias", "afluencia"}:
                    aba_vazoes = nm
                    break
            linhas_v = [list(r) for r in wb[aba_vazoes].iter_rows(values_only=True) if any(c is not None and str(c).strip() for c in r)]
            serie = _parse_serie(linhas_v)

            for nm in nomes_abas:
                n = _norm(nm)
                if n == "cav" or "cota" in n:
                    linhas_c = [list(r) for r in wb[nm].iter_rows(values_only=True) if any(c is not None and str(c).strip() for c in r)]
                    cav = _parse_cav(linhas_c)
                elif "evap" in n:
                    linhas_e = [list(r) for r in wb[nm].iter_rows(values_only=True) if any(c is not None and str(c).strip() for c in r)]
                    evap = _parse_evaporacao(linhas_e)
        finally:
            wb.close()
    elif ext in {".csv", ".txt"}:
        linhas = _ler_linhas_csv(dados)
        serie = _parse_serie(linhas)
    else:
        raise ValueError("Formato não suportado. Envie um arquivo .csv ou .xlsx.")

    capacidade_sugerida = round(max((p["volume_hm3"] for p in cav), default=10.0), 3) if cav else None
    return {
        "nome": nome_sugerido,
        "ano_inicial": serie[0]["ano"],
        "mes_inicial": serie[0]["mes"],
        "ano_final": serie[-1]["ano"],
        "mes_final": serie[-1]["mes"],
        "total_meses": len(serie),
        "capacidade_sugerida_hm3": capacidade_sugerida,
        "serie": serie,
        "cav": cav,
        "evaporacao_mm": evap,
    }
