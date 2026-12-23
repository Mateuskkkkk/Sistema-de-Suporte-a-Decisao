import os
import sys
import json
import sqlite3
import numpy as np
import pandas as pd
import pyswarms as ps
from numba import njit, prange
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional

CACHE_NUMBA = not getattr(sys, "frozen", False)
_CACHE_FISICOS = {"assinatura": None, "itens": {}}

router = APIRouter(prefix="/api/otimizador", tags=["otimizador"])

class LimitesPayload(BaseModel):
    reservatorio: str

class SimularPayload(BaseModel):
    cenario_id: str = 'padrao'
    reservatorio: str
    durb_m3s: float
    dsupl_m3s: float
    prob: float = 0.25
    iters: int = 50
    ninicio: int = 1
    mes_inicio: int = 1
    ano_inicio: int = 1911
    mes_fim: int = 12
    ano_fim: int = 2021
    frac_durb: List[float]
    frac_dsup: List[float]
    garantia_req: List[float]
    quantidade_faixas: int = 4
    faixas_nomes: Optional[List[str]] = None
    largura_minima: float = 0.0
    nivel_min: float = 0.10
    nivel_max: float = 0.90
    seed: Optional[int] = None
    limite_colapso_deficit_percent: Optional[float] = None
    volume_minimo_hm3: float = 0.0
    volume_minimo_percent: Optional[float] = None
    calendario_meses: str = "padrao_30"


def nomes_faixas(
    quantidade_faixas: int,
    nomes_personalizados: Optional[List[str]] = None,
) -> list[str]:
    nomes_padrao = ["Normal", "Alerta", "Seca", "Seca Severa"]
    if nomes_personalizados is None:
        return nomes_padrao[:quantidade_faixas]

    nomes = [str(nome).strip() for nome in nomes_personalizados]
    if len(nomes) != quantidade_faixas:
        raise ValueError(f"Informe exatamente {quantidade_faixas} nomes de faixas.")
    if any(not nome for nome in nomes):
        raise ValueError("Os nomes das faixas não podem ficar vazios.")
    if len({nome.casefold() for nome in nomes}) != len(nomes):
        raise ValueError("Os nomes das faixas devem ser diferentes entre si.")
    return nomes


def validar_faixas_payload(payload: SimularPayload) -> None:
    quantidade = int(payload.quantidade_faixas)
    if not 2 <= quantidade <= 4:
        raise ValueError("A quantidade de faixas deve estar entre 2 e 4.")
    tamanhos = {
        "atendimento da demanda": len(payload.frac_durb),
        "atendimento suplementar": len(payload.frac_dsup),
        "garantias requeridas": len(payload.garantia_req),
    }
    invalidos = [nome for nome, tamanho in tamanhos.items() if tamanho != quantidade]
    if invalidos:
        raise ValueError(
            "Cada vetor de faixas deve possuir "
            f"{quantidade} valores: " + ", ".join(invalidos) + "."
        )
    nomes_faixas(quantidade, payload.faixas_nomes)


def get_db_path():
    # o banco fica na mesma pasta deste arquivo, independentemente da pasta de execução
    caminho = os.environ.get(
        "BANCO_SITE_DB",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "banco_site.db"),
    )
    if os.path.exists(caminho):
        return caminho
    raise Exception("Arquivo banco_site.db não foi encontrado na pasta do backend.")


def normalizar_colunas_db(df: pd.DataFrame) -> pd.DataFrame:
    renomear = {}
    for col in df.columns:
        if col.startswith("CAPAC"):
            renomear[col] = "CAPAC (m³)"
        elif col.startswith("VOLUME"):
            renomear[col] = "VOLUME (m³)"
        elif col.startswith("AREA"):
            renomear[col] = "AREA (km²)"
        elif col.startswith("Vaz"):
            renomear[col] = "Vazão (m³/s)"
        elif col.startswith("M"):
            renomear[col] = "Mês"
    return df.rename(columns=renomear)


def corrigir_texto_db(valor):
    if not isinstance(valor, str):
        return valor
    if not any(marca in valor for marca in ("Ã", "Â", "â")):
        return valor
    try:
        return valor.encode("latin1").decode("utf-8")
    except UnicodeError:
        return valor


def texto_para_legado(valor: str) -> str:
    try:
        return valor.encode("utf-8").decode("latin1")
    except UnicodeError:
        return valor


def normalizar_textos_db(df: pd.DataFrame) -> pd.DataFrame:
    for coluna in df.select_dtypes(include=["object"]).columns:
        df[coluna] = df[coluna].map(corrigir_texto_db)
    return df

@router.get("/reservatorios")
def listar_reservatorios():
    try:
        db_path = get_db_path()
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT DISTINCT CORPO FROM acudes WHERE CORPO IS NOT NULL ORDER BY CORPO')
        rows = cursor.fetchall()
        conn.close()
        lista_acudes = [corrigir_texto_db(str(r[0]).strip()) for r in rows if str(r[0]).strip()]
        return {"status": "reservatorios", "lista": lista_acudes}
    except Exception as e:
        return {"status": "erro", "mensagem": f"Erro ao listar açudes: {str(e)}"}

@router.post("/limites")
def buscar_limites_bd(payload: LimitesPayload):
    try:
        reservatorio = payload.reservatorio
        meses_map = {"JAN":1, "FEV":2, "MAR":3, "ABR":4, "MAI":5, "JUN":6, "JUL":7, "AGO":8, "SET":9, "OUT":10, "NOV":11, "DEZ":12}
        db_path = get_db_path()
        conn = sqlite3.connect(db_path)
        df = normalizar_colunas_db(pd.read_sql_query(
            'SELECT * FROM vazoes WHERE nome_reservatorio LIKE ? OR nome_reservatorio LIKE ?',
            conn,
            params=(f"%{reservatorio}%", f"%{texto_para_legado(reservatorio)}%")
        ))
        conn.close()

        if df.empty:
            return {"status": "limites", "ano_min": 1911, "mes_min": 1, "ano_max": 2021, "mes_max": 12}

        df['mes_num'] = df['Mês'].map(lambda m: meses_map.get(str(m).upper()[:3], 1))
        df = df.sort_values(['Ano', 'mes_num'])
        row_min = df.iloc[0]
        row_max = df.iloc[-1]
        return {"status": "limites", "ano_min": int(row_min['Ano']), "mes_min": int(row_min['mes_num']), "ano_max": int(row_max['Ano']), "mes_max": int(row_max['mes_num'])}
    except Exception as e:
        return {"status": "erro", "mensagem": str(e)}

def carregar_dados_fisicos(reservatorio, mes_ini, ano_ini, mes_fim, ano_fim):
    meses_map = {"JAN": 1, "FEV": 2, "MAR": 3, "ABR": 4, "MAI": 5, "JUN": 6,
                 "JUL": 7, "AGO": 8, "SET": 9, "OUT": 10, "NOV": 11, "DEZ": 12}
    db_path = get_db_path()
    try:
        st = os.stat(db_path)
        assinatura = (os.path.abspath(db_path), st.st_mtime_ns, st.st_size)
    except OSError:
        assinatura = None
    if assinatura != _CACHE_FISICOS["assinatura"]:
        _CACHE_FISICOS["assinatura"] = assinatura
        _CACHE_FISICOS["itens"] = {}

    chave = str(reservatorio)
    base = _CACHE_FISICOS["itens"].get(chave)
    if base is None:
        conn = sqlite3.connect(db_path)
        try:
            cur = conn.cursor()
            legado = texto_para_legado(reservatorio)
            row = cur.execute(
                'SELECT CORPO, COD, "CAPAC (m³)", "Est. Evap." FROM acudes '
                'WHERE CORPO = ? OR CORPO = ? LIMIT 1',
                (reservatorio, legado),
            ).fetchone()
            if row is None:
                row = cur.execute(
                    'SELECT CORPO, COD, "CAPAC (m³)", "Est. Evap." FROM acudes '
                    'WHERE CORPO LIKE ? OR CORPO LIKE ? LIMIT 1',
                    (f"%{reservatorio}%", f"%{legado}%"),
                ).fetchone()
            if row is None:
                raise Exception(f"Açude '{reservatorio}' não encontrado na tabela 'acudes'.")

            nome_exato, cod_acude, capac_m3, est_evap = row
            cap_hm3 = float(capac_m3) / 1e6

            linhas_cav = cur.execute(
                'SELECT "VOLUME (m³)", "AREA (km²)" FROM cav WHERE COD = ?',
                (str(cod_acude),),
            ).fetchall()
            if not linhas_cav:
                linhas_cav = cur.execute(
                    'SELECT "VOLUME (m³)", "AREA (km²)" FROM cav WHERE CAST(COD AS REAL) = ?',
                    (cod_acude,),
                ).fetchall()
            if not linhas_cav:
                raise Exception(f"CAV não encontrada para o açude COD {cod_acude}.")
            linhas_cav.sort(key=lambda item: float(item[0]))
            cav_vol = np.array([float(v) / 1e6 for v, _ in linhas_cav], dtype=float)
            cav_area = np.array([float(a) for _, a in linhas_cav], dtype=float)

            est_evap_str = str(int(float(est_evap))) if est_evap else ""
            row_evap = cur.execute(
                'SELECT JAN, FEV, MAR, ABR, MAI, JUN, JUL, AGO, "SET", OUT, NOV, DEZ '
                'FROM evaporacao WHERE COD = ? OR COD = ? LIMIT 1',
                (est_evap_str, str(est_evap)),
            ).fetchone()
            if row_evap is None:
                evap_mensal = np.ones(12, dtype=float) * 150.0
            else:
                evap_mensal = np.array([0.0 if v is None else float(v) for v in row_evap], dtype=float)

            linhas_vazoes = cur.execute(
                'SELECT Ano, "Mês", "Vazão (m³/s)" FROM vazoes WHERE nome_reservatorio = ?',
                (nome_exato,),
            ).fetchall()
            if not linhas_vazoes:
                linhas_vazoes = cur.execute(
                    'SELECT Ano, "Mês", "Vazão (m³/s)" FROM vazoes WHERE nome_reservatorio LIKE ? OR nome_reservatorio LIKE ?',
                    (f"%{reservatorio}%", f"%{legado}%"),
                ).fetchall()
        finally:
            conn.close()

        registros = []
        for ano, mes, vaz in linhas_vazoes:
            if ano is None or vaz is None:
                continue
            a = int(ano)
            m = meses_map.get(str(mes).upper()[:3], 1)
            registros.append((a * 12 + m, m, float(vaz)))
        registros.sort(key=lambda t: t[0])
        base = {
            "datas_int": np.array([r[0] for r in registros], dtype=np.int32),
            "meses_num": np.array([r[1] for r in registros], dtype=np.int16),
            "vazoes": np.array([r[2] for r in registros], dtype=float),
            "evap_mensal": evap_mensal,
            "cap_hm3": cap_hm3,
            "cav_vol": cav_vol,
            "cav_area": cav_area,
        }
        _CACHE_FISICOS["itens"][chave] = base

    data_inicio = int(ano_ini) * 12 + int(mes_ini)
    data_fim = int(ano_fim) * 12 + int(mes_fim)
    i0 = int(np.searchsorted(base["datas_int"], data_inicio, side="left"))
    i1 = int(np.searchsorted(base["datas_int"], data_fim, side="right"))
    aflu_serie = base["vazoes"][i0:i1].copy()
    evap_serie = base["evap_mensal"][base["meses_num"][i0:i1] - 1].copy()
    return aflu_serie, evap_serie, base["cap_hm3"], base["cav_vol"], base["cav_area"]


def carregar_dados_fisicos_com_datas(reservatorio, mes_ini, ano_ini, mes_fim, ano_fim):
    meses_map = {"JAN": 1, "FEV": 2, "MAR": 3, "ABR": 4, "MAI": 5, "JUN": 6,
                 "JUL": 7, "AGO": 8, "SET": 9, "OUT": 10, "NOV": 11, "DEZ": 12}
    carregar_dados_fisicos(reservatorio, mes_ini, ano_ini, mes_fim, ano_fim)
    base = _CACHE_FISICOS["itens"][str(reservatorio)]
    data_inicio = int(ano_ini) * 12 + int(mes_ini)
    data_fim = int(ano_fim) * 12 + int(mes_fim)
    i0 = int(np.searchsorted(base["datas_int"], data_inicio, side="left"))
    i1 = int(np.searchsorted(base["datas_int"], data_fim, side="right"))
    datas_slice = base["datas_int"][i0:i1]
    meses_slice = base["meses_num"][i0:i1].astype(np.int32)
    anos_slice = ((datas_slice - meses_slice) // 12).astype(np.int32)
    aflu_serie = base["vazoes"][i0:i1].copy()
    evap_serie = base["evap_mensal"][meses_slice - 1].copy()
    return aflu_serie, evap_serie, base["cap_hm3"], base["cav_vol"], base["cav_area"], anos_slice, meses_slice


@njit(cache=CACHE_NUMBA)
def calculo_volume_meta_cal_fast(niveis_metas, aflu_prob, evap_ano, dem_12_hm3, cap_hm3, cav_vol, cav_area, ninicio, vol_min=0.0):
    """Versão com demanda mensal de referência de 12 posições (para calendário civil)."""
    vmeta = np.empty((len(niveis_metas), 12))
    vol_util = cap_hm3
    v2_fim = np.empty(12)
    v3_fim = np.empty(12)
    vmeta_aux = np.empty(12)

    for vm in range(len(niveis_metas)):
        vol_ini = niveis_metas[vm] * vol_util
        v = vol_ini
        for i in range(12):
            v, _, _, _ = dinamica_mensal_fast(v, 0.0, -evap_ano[i], -dem_12_hm3[i], 0.0, cap_hm3, cav_vol, cav_area)
            v2_fim[i] = v

        v = vol_ini
        for i in range(12):
            v, _, _, _ = dinamica_mensal_fast(v, aflu_prob[i], evap_ano[i], dem_12_hm3[i], vol_min, cap_hm3, cav_vol, cav_area)
            v3_fim[i] = v

        for i in range(12):
            v3_s = vol_ini if i == 0 else v3_fim[i - 1]
            v2_r = v2_fim[11 - i]
            vmeta_aux[i] = (v2_r if v2_r < v3_s else v3_s) / vol_util

        if ninicio != 1:
            idx_split = 13 - ninicio
            for i in range(13 - ninicio):
                vmeta[vm, (ninicio - 1) + i] = vmeta_aux[i]
            for i in range(ninicio - 1):
                vmeta[vm, i] = vmeta_aux[idx_split + i]
        else:
            for i in range(12):
                vmeta[vm, i] = vmeta_aux[i]
    return vmeta


@njit(cache=CACHE_NUMBA)
def engine_simulacao_temporal_cal(nmetas, aflu_hm3, evap_serie_m, ret_vec_m3s, cap_hm3, cav_vol, cav_area, mes_inicio, fatores_t, vol_min=0.0):
    num_meses = len(aflu_hm3)
    num_estados = len(ret_vec_m3s)
    falhas = np.zeros(num_estados)
    vol = cap_hm3 * 0.5
    inv_cap = 1.0 / cap_hm3

    for i in range(num_meses):
        fator_i = fatores_t[i]
        idx_mes = (mes_inicio - 1 + i) % 12
        idx_alvo = _indice_estado(nmetas, idx_mes, vol * inv_cap, num_estados)
        vol, ret_efetiva, _, _ = dinamica_mensal_fast(
            vol, aflu_hm3[i], evap_serie_m[i], ret_vec_m3s[idx_alvo] * fator_i, vol_min, cap_hm3, cav_vol, cav_area
        )
        for k in range(num_estados):
            alvo_hm3 = ret_vec_m3s[k] * fator_i
            if alvo_hm3 > 1e-12 and ret_efetiva + 1e-9 < alvo_hm3:
                falhas[k] += 1

    garantias = np.empty(num_estados)
    for k in range(num_estados):
        garantias[k] = 1.0 - (falhas[k] / num_meses)
    return garantias


@njit(cache=CACHE_NUMBA)
def simular_serie_historica_detalhada_cal(nmetas, aflu_hm3, evap_serie_m, ret_vec_m3s, cap_hm3, cav_vol, cav_area, mes_inicio, fatores_t, vol_min=0.0):
    num_meses = len(aflu_hm3)
    num_estados = len(ret_vec_m3s)
    vol = cap_hm3 * 0.5
    inv_cap = 1.0 / cap_hm3
    dados = np.empty((num_meses, 8))

    for i in range(num_meses):
        fator_i = fatores_t[i]
        idx_mes = (mes_inicio - 1 + i) % 12
        vol_ini = vol
        idx_alvo = _indice_estado(nmetas, idx_mes, vol * inv_cap, num_estados)
        ret_solicitada = ret_vec_m3s[idx_alvo] * fator_i
        vol, ret_efetiva, vertimento, evap_hm3 = dinamica_mensal_fast(
            vol, aflu_hm3[i], evap_serie_m[i], ret_solicitada, vol_min, cap_hm3, cav_vol, cav_area
        )
        dados[i, 0] = vol_ini
        dados[i, 1] = aflu_hm3[i]
        dados[i, 2] = evap_hm3
        dados[i, 3] = ret_solicitada
        dados[i, 4] = ret_efetiva
        dados[i, 5] = vertimento
        dados[i, 6] = vol
        dados[i, 7] = idx_alvo

    return dados


@njit(parallel=True, cache=CACHE_NUMBA)
def _avaliar_lote_pso_cal(
    x_matrix, aflu_hm3, evap_serie_m, dem_12_hm3, ret_vec_m3s,
    cap_hm3, cav_vol, cav_area, garantia_req, aflu_prob, evap_ano, ninicio, mes_inicio,
    fatores_t, largura_minima=0.0, vol_min=0.0
):
    n_particles = x_matrix.shape[0]
    n_dim = x_matrix.shape[1]
    n_est = len(garantia_req)
    resultados = np.empty(n_particles)
    for i in prange(n_particles):
        niveis_metas = np.empty(n_dim)
        for j in range(n_dim):
            niveis_metas[j] = x_matrix[i, j] / 10.0
        folga_ok = True
        for j in range(n_dim - 1):
            if niveis_metas[j + 1] - niveis_metas[j] < 0.02:
                folga_ok = False
                break
        if not folga_ok:
            resultados[i] = 1e7
            continue
        nmetas = calculo_volume_meta_cal_fast(
            niveis_metas, aflu_prob, evap_ano, dem_12_hm3, cap_hm3, cav_vol, cav_area, ninicio, vol_min
        )
        min_meta = nmetas[0, 0]
        for r in range(nmetas.shape[0]):
            for c in range(12):
                if nmetas[r, c] < min_meta:
                    min_meta = nmetas[r, c]
        if min_meta <= 0.05:
            resultados[i] = 1e6
            continue
        if largura_minima > 0.0 and n_dim >= 2:
            larg = 1e9
            for c in range(12):
                col = np.sort(nmetas[:, c])
                for r in range(n_dim - 1):
                    dc = col[r + 1] - col[r]
                    if dc < larg:
                        larg = dc
            if larg < largura_minima:
                resultados[i] = 1e6 + (largura_minima - larg) * 1e5
                continue
        garantias = engine_simulacao_temporal_cal(
            nmetas, aflu_hm3, evap_serie_m, ret_vec_m3s, cap_hm3, cav_vol, cav_area, mes_inicio, fatores_t, vol_min
        )
        erro = 0.0
        for k in range(n_est):
            denom = abs(garantia_req[k])
            if denom < 1e-9:
                denom = 1e-9
            d = (garantias[k] - garantia_req[k]) / denom
            erro += d * d
        resultados[i] = erro
    return resultados


@njit(cache=CACHE_NUMBA)
def interpola(x_vals, y_vals, x):
    n = len(x_vals)
    if x <= x_vals[0]:
        return y_vals[0]
    if x >= x_vals[n - 1]:
        return y_vals[n - 1]
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if x_vals[mid] <= x:
            lo = mid
        else:
            hi = mid
    dx = x_vals[hi] - x_vals[lo]
    if dx == 0.0:
        return y_vals[lo]
    return y_vals[lo] + (x - x_vals[lo]) * (y_vals[hi] - y_vals[lo]) / dx


@njit(cache=CACHE_NUMBA)
def _indice_estado(nmetas, idx_mes, vol_perc, num_estados):
    n_curvas = nmetas.shape[0]
    est_hidr = 0
    for k in range(n_curvas):
        if nmetas[k, idx_mes] < vol_perc:
            est_hidr += 1
        else:
            break
    idx_alvo = (num_estados - 1) - est_hidr
    if idx_alvo < 0:
        idx_alvo = 0
    if idx_alvo >= num_estados:
        idx_alvo = num_estados - 1
    return idx_alvo


@njit(cache=CACHE_NUMBA)
def dinamica_mensal_fast(vol_ini, aflu_hm3, evap_m, ret_hm3, vol_min, vol_max, cav_vol, cav_area):
    area_ini = interpola(cav_vol, cav_area, vol_ini)
    vol = vol_ini + aflu_hm3 - ret_hm3 - (evap_m * area_ini)
    area_fin = interpola(cav_vol, cav_area, vol)
    area_med = (area_ini + area_fin) / 2.0
    evap_hm3 = evap_m * area_med
    vol = vol_ini + aflu_hm3 - ret_hm3 - evap_hm3

    retirada_efetiva = ret_hm3
    if ret_hm3 >= 0.0 and vol < vol_min:
        retirada_orig = retirada_efetiva
        retirada_efetiva = retirada_efetiva - (vol_min - vol)
        if retirada_efetiva >= 0:
            vol = vol_min
        else:
            vol = vol + retirada_orig
            retirada_efetiva = 0.0
    if vol < 0.0:
        # Evaporação limitada ao volume disponível no mês:
        # o excesso calculado não é registrado como perda,
        # o que mantém nulo o resíduo de conservação de massa.
        evap_hm3 = evap_hm3 + vol
        vol = 0.0

    vertimento = 0.0
    if vol > vol_max:
        vertimento = vol - vol_max
        vol = vol_max

    return vol, retirada_efetiva, vertimento, evap_hm3

@njit(cache=CACHE_NUMBA)
def calculo_volume_meta_fast(niveis_metas, aflu_prob, evap_ano, dem_total_hm3, cap_hm3, cav_vol, cav_area, ninicio, vol_min=0.0):
    vmeta = np.empty((len(niveis_metas), 12))
    vol_util = cap_hm3
    v2_fim = np.empty(12)
    v3_fim = np.empty(12)
    vmeta_aux = np.empty(12)

    for vm in range(len(niveis_metas)):
        vol_ini = niveis_metas[vm] * vol_util
        v = vol_ini
        for i in range(12):
            v, _, _, _ = dinamica_mensal_fast(v, 0.0, -evap_ano[i], -dem_total_hm3, 0.0, cap_hm3, cav_vol, cav_area)
            v2_fim[i] = v

        v = vol_ini
        for i in range(12):
            v, _, _, _ = dinamica_mensal_fast(v, aflu_prob[i], evap_ano[i], dem_total_hm3, vol_min, cap_hm3, cav_vol, cav_area)
            v3_fim[i] = v

        for i in range(12):
            v3_s = vol_ini if i == 0 else v3_fim[i - 1]
            v2_r = v2_fim[11 - i]
            vmeta_aux[i] = (v2_r if v2_r < v3_s else v3_s) / vol_util

        if ninicio != 1:
            idx_split = 13 - ninicio
            for i in range(13 - ninicio):
                vmeta[vm, (ninicio - 1) + i] = vmeta_aux[i]
            for i in range(ninicio - 1):
                vmeta[vm, i] = vmeta_aux[idx_split + i]
        else:
            for i in range(12):
                vmeta[vm, i] = vmeta_aux[i]
    return vmeta

@njit(cache=CACHE_NUMBA)
def engine_simulacao_temporal(nmetas, aflu_hm3, evap_serie_m, ret_vec_hm3, cap_hm3, cav_vol, cav_area, mes_inicio, vol_min=0.0):
    num_meses = len(aflu_hm3)
    num_estados = len(ret_vec_hm3)
    falhas = np.zeros(num_estados)
    vol = cap_hm3 * 0.5
    inv_cap = 1.0 / cap_hm3

    for i in range(num_meses):
        idx_mes = (mes_inicio - 1 + i) % 12
        idx_alvo = _indice_estado(nmetas, idx_mes, vol * inv_cap, num_estados)
        vol, ret_efetiva, _, _ = dinamica_mensal_fast(vol, aflu_hm3[i], evap_serie_m[i], ret_vec_hm3[idx_alvo], vol_min, cap_hm3, cav_vol, cav_area)
        for k in range(num_estados):
            if ret_vec_hm3[k] > 1e-12 and ret_efetiva + 1e-9 < ret_vec_hm3[k]:
                falhas[k] += 1

    garantias = np.empty(num_estados)
    for k in range(num_estados):
        garantias[k] = 1.0 - (falhas[k] / num_meses)
    return garantias

@njit(cache=CACHE_NUMBA)
def simular_serie_historica_fast(nmetas, aflu_hm3, evap_serie_m, ret_vec_hm3, cap_hm3, cav_vol, cav_area, mes_inicio, vol_min=0.0):
    num_meses = len(aflu_hm3)
    num_estados = len(ret_vec_hm3)
    vol = cap_hm3 * 0.5
    inv_cap = 1.0 / cap_hm3
    historico_vol = np.empty(num_meses)

    for i in range(num_meses):
        idx_mes = (mes_inicio - 1 + i) % 12
        idx_alvo = _indice_estado(nmetas, idx_mes, vol * inv_cap, num_estados)
        vol, _, _, _ = dinamica_mensal_fast(vol, aflu_hm3[i], evap_serie_m[i], ret_vec_hm3[idx_alvo], vol_min, cap_hm3, cav_vol, cav_area)
        historico_vol[i] = vol
    return historico_vol


@njit(cache=CACHE_NUMBA)
def simular_serie_historica_detalhada_fast(nmetas, aflu_hm3, evap_serie_m, ret_vec_hm3, cap_hm3, cav_vol, cav_area, mes_inicio, vol_min=0.0):
    num_meses = len(aflu_hm3)
    num_estados = len(ret_vec_hm3)
    vol = cap_hm3 * 0.5
    inv_cap = 1.0 / cap_hm3
    dados = np.empty((num_meses, 8))

    for i in range(num_meses):
        idx_mes = (mes_inicio - 1 + i) % 12
        vol_ini = vol
        idx_alvo = _indice_estado(nmetas, idx_mes, vol * inv_cap, num_estados)
        ret_solicitada = ret_vec_hm3[idx_alvo]
        vol, ret_efetiva, vertimento, evap_hm3 = dinamica_mensal_fast(vol, aflu_hm3[i], evap_serie_m[i], ret_solicitada, vol_min, cap_hm3, cav_vol, cav_area)
        dados[i, 0] = vol_ini
        dados[i, 1] = aflu_hm3[i]
        dados[i, 2] = evap_hm3
        dados[i, 3] = ret_solicitada
        dados[i, 4] = ret_efetiva
        dados[i, 5] = vertimento
        dados[i, 6] = vol
        dados[i, 7] = idx_alvo

    return dados

def gerar_resultado_final(niveis_metas, aflu_hm3, evap_serie_m, dem_total_hm3, ret_vec_hm3, cap_hm3, cav_vol, cav_area, aflu_prob, evap_ano, ninicio, mes_inicio, vol_min=0.0):
    nmetas = calculo_volume_meta_fast(niveis_metas, aflu_prob, evap_ano, dem_total_hm3, cap_hm3, cav_vol, cav_area, ninicio, vol_min)
    garantias = engine_simulacao_temporal(nmetas, aflu_hm3, evap_serie_m, ret_vec_hm3, cap_hm3, cav_vol, cav_area, mes_inicio, vol_min)
    return garantias, nmetas


def diferenciar_retiradas_equivalentes(ret_vec_hm3, diferenca_relativa=0.0001):
    retiradas = np.asarray(ret_vec_hm3, dtype=float).copy()
    if retiradas.size < 2:
        return retiradas

    escala = max(1.0, float(np.max(np.abs(retiradas))))
    inicio = 0
    while inicio < retiradas.size:
        fim = inicio
        while fim + 1 < retiradas.size and np.isclose(
            ret_vec_hm3[inicio],
            ret_vec_hm3[fim + 1],
            rtol=1e-10,
            atol=1e-12 * escala,
        ):
            fim += 1

        quantidade = fim - inicio + 1
        valor = float(ret_vec_hm3[inicio])
        if quantidade > 1 and valor > 0:
            proximo = float(ret_vec_hm3[fim + 1]) if fim + 1 < retiradas.size else 0.0
            espaco = max(0.0, valor - proximo)
            passo = min(valor * diferenca_relativa, espaco / quantidade)
            for deslocamento in range(1, quantidade):
                retiradas[inicio + deslocamento] = valor - (passo * deslocamento)
        inicio = fim + 1

    return retiradas


def calcular_erro_garantias(garantias, garantia_req):
    obtidas = np.asarray(garantias, dtype=float)
    requeridas = np.asarray(garantia_req, dtype=float)
    if obtidas.size != requeridas.size:
        raise ValueError("Garantias obtidas e requeridas devem possuir o mesmo tamanho.")
    denominadores = np.maximum(np.abs(requeridas), 1e-9)
    return float(np.sum(((obtidas - requeridas) / denominadores) ** 2))

@njit(parallel=True, cache=CACHE_NUMBA)
def _avaliar_lote_pso(
    x_matrix, aflu_hm3, evap_serie_m, dem_total_hm3, ret_vec_hm3,
    cap_hm3, cav_vol, cav_area, garantia_req, aflu_prob, evap_ano, ninicio, mes_inicio,
    largura_minima=0.0, vol_min=0.0
):
    n_particles = x_matrix.shape[0]
    n_dim = x_matrix.shape[1]
    n_est = len(garantia_req)
    resultados = np.empty(n_particles)
    for i in prange(n_particles):
        niveis_metas = np.empty(n_dim)
        for j in range(n_dim):
            niveis_metas[j] = x_matrix[i, j] / 10.0
        folga_ok = True
        for j in range(n_dim - 1):
            if niveis_metas[j + 1] - niveis_metas[j] < 0.02:
                folga_ok = False
                break
        if not folga_ok:
            resultados[i] = 1e7
            continue
        nmetas = calculo_volume_meta_fast(
            niveis_metas, aflu_prob, evap_ano, dem_total_hm3, cap_hm3, cav_vol, cav_area, ninicio, vol_min
        )
        min_meta = nmetas[0, 0]
        for r in range(nmetas.shape[0]):
            for c in range(12):
                if nmetas[r, c] < min_meta:
                    min_meta = nmetas[r, c]
        if min_meta <= 0.05:
            resultados[i] = 1e6
            continue
        if largura_minima > 0.0 and n_dim >= 2:
            larg = 1e9
            for c in range(12):
                col = np.sort(nmetas[:, c])
                for r in range(n_dim - 1):
                    dc = col[r + 1] - col[r]
                    if dc < larg:
                        larg = dc
            if larg < largura_minima:
                resultados[i] = 1e6 + (largura_minima - larg) * 1e5
                continue
        garantias = engine_simulacao_temporal(
            nmetas, aflu_hm3, evap_serie_m, ret_vec_hm3, cap_hm3, cav_vol, cav_area, mes_inicio, vol_min
        )
        erro = 0.0
        for k in range(n_est):
            denom = abs(garantia_req[k])
            if denom < 1e-9:
                denom = 1e-9
            d = (garantias[k] - garantia_req[k]) / denom
            erro += d * d
        resultados[i] = erro
    return resultados


def funcao_objetivo_pso(x_matrix, aflu_hm3, evap_serie_m, dem_total_hm3, ret_vec_hm3, cap_hm3, cav_vol, cav_area, garantia_req, aflu_prob, evap_ano, ninicio, mes_inicio, largura_minima=0.0, vol_min=0.0):
    return _avaliar_lote_pso(
        np.ascontiguousarray(x_matrix, dtype=np.float64),
        aflu_hm3, evap_serie_m, float(dem_total_hm3), ret_vec_hm3,
        float(cap_hm3), cav_vol, cav_area,
        np.asarray(garantia_req, dtype=np.float64),
        aflu_prob, evap_ano, int(ninicio), int(mes_inicio),
        float(largura_minima), float(vol_min),
    )



def simular_generator(payload: SimularPayload):
    try:
        validar_faixas_payload(payload)
        if payload.limite_colapso_deficit_percent is not None and not (0.0 <= float(payload.limite_colapso_deficit_percent) <= 100.0):
            raise ValueError("O limite de colapso operacional deve estar entre 0 e 100%.")
        faixas_nomes = nomes_faixas(payload.quantidade_faixas, payload.faixas_nomes)
        from simulador import (
            DIAS_MES_CIVIL_REFERENCIA,
            SEGUNDOS_DIA,
            TOLERANCIA_DEMANDA_HM3,
            TOLERANCIA_FALHA_HM3,
            calcular_metricas_demanda,
            fatores_hm3_por_m3s,
            indicadores_desempenho,
            normalizar_calendario_meses,
        )
        calendario_norm = normalizar_calendario_meses(payload.calendario_meses)
        aflu, evap, cap_hm3, cav_vol, cav_area, anos_serie, meses_serie = carregar_dados_fisicos_com_datas(
            payload.reservatorio, payload.mes_inicio, payload.ano_inicio, payload.mes_fim, payload.ano_fim
        )
        if payload.volume_minimo_percent is not None:
            pct_vm = float(payload.volume_minimo_percent)
            if not (0.0 <= pct_vm <= 100.0):
                raise ValueError("O volume mínimo operacional (%) deve estar entre 0 e 100%.")
            vol_min = float(cap_hm3) * pct_vm / 100.0
        else:
            vol_min = float(payload.volume_minimo_hm3 or 0.0)
        if not (0.0 <= vol_min <= cap_hm3 * (1.0 + 1e-9) + 1e-12):
            raise ValueError("O volume mínimo operacional deve estar entre 0 e a capacidade do reservatório.")
        if vol_min > float(np.max(cav_vol)) * (1.0 + 1e-6) + 1e-12:
            raise ValueError("O volume mínimo operacional excede o limite superior da curva CAV.")

        dias_arr, fatores_t = fatores_hm3_por_m3s(anos_serie, meses_serie, calendario_norm)
        aflu_hm3 = aflu * fatores_t
        dem_nom_total_m3s = float(payload.durb_m3s + payload.dsupl_m3s)
        ret_vec_m3s = (payload.durb_m3s * np.array(payload.frac_durb, dtype=float)) + (payload.dsupl_m3s * np.array(payload.frac_dsup, dtype=float))
        ret_vec_otimizacao_m3s = diferenciar_retiradas_equivalentes(ret_vec_m3s)
        evap_serie_m = evap / 1000.0

        fator_conv = 2.592
        dem_total_hm3 = dem_nom_total_m3s * fator_conv
        ret_vec_hm3 = ret_vec_m3s * fator_conv
        ret_vec_otimizacao_hm3 = ret_vec_otimizacao_m3s * fator_conv

        dias_perfil_12 = np.full(12, 30.0, dtype=float) if calendario_norm == "padrao_30" else DIAS_MES_CIVIL_REFERENCIA.copy()
        fatores_12 = dias_perfil_12 * (SEGUNDOS_DIA / 1e6)
        dem_12_base = dem_nom_total_m3s * fatores_12

        aflu_prob_12 = np.zeros(12)
        evap_ano_12 = np.zeros(12)
        for m in range(1, 13):
            idx = (meses_serie == m)
            aflu_prob_12[m-1] = np.quantile(aflu_hm3[idx], payload.prob) if np.any(idx) else 0.0
            evap_ano_12[m-1] = evap_serie_m[idx][0] if np.any(idx) else 0.0
            
        if payload.ninicio != 1:
            idx_start = payload.ninicio - 1
            aflu_prob = np.concatenate([aflu_prob_12[idx_start:], aflu_prob_12[:idx_start]])
            evap_ano = np.concatenate([evap_ano_12[idx_start:], evap_ano_12[:idx_start]])
            dem_12_hm3 = np.concatenate([dem_12_base[idx_start:], dem_12_base[:idx_start]])
        else:
            aflu_prob, evap_ano, dem_12_hm3 = aflu_prob_12, evap_ano_12, dem_12_base

        n_vars = len(payload.frac_durb) - 1
        n_min = max(0.05, min(0.85, float(payload.nivel_min)))
        n_max = max(n_min + 0.05, min(0.98, float(payload.nivel_max)))
        larg_min = max(0.0, min(0.25, float(payload.largura_minima)))
        bounds = (np.ones(n_vars) * (n_min * 10.0), np.ones(n_vars) * (n_max * 10.0))
        if payload.seed is not None:
            np.random.seed(payload.seed)
        optimizer = ps.single.GlobalBestPSO(n_particles=200, dimensions=n_vars, options={'c1': 0.5, 'c2': 0.3, 'w': 0.9}, bounds=bounds)

        if calendario_norm == "padrao_30":
            def _obj_fn(x_matrix):
                return funcao_objetivo_pso(
                    x_matrix, aflu_hm3=aflu_hm3, evap_serie_m=evap_serie_m, dem_total_hm3=dem_total_hm3,
                    ret_vec_hm3=ret_vec_otimizacao_hm3, cap_hm3=cap_hm3, cav_vol=cav_vol, cav_area=cav_area,
                    garantia_req=payload.garantia_req, aflu_prob=aflu_prob, evap_ano=evap_ano,
                    ninicio=payload.ninicio, mes_inicio=payload.mes_inicio, largura_minima=larg_min, vol_min=vol_min,
                )
        else:
            gar_req_arr = np.asarray(payload.garantia_req, dtype=np.float64)
            def _obj_fn(x_matrix):
                return _avaliar_lote_pso_cal(
                    np.ascontiguousarray(x_matrix, dtype=np.float64),
                    aflu_hm3, evap_serie_m, dem_12_hm3, ret_vec_otimizacao_m3s,
                    float(cap_hm3), cav_vol, cav_area, gar_req_arr,
                    aflu_prob, evap_ano, int(payload.ninicio), int(payload.mes_inicio),
                    fatores_t, float(larg_min), float(vol_min),
                )

        passos_por_bloco = 5
        total_blocos = max(1, payload.iters // passos_por_bloco)
        resto = payload.iters % passos_por_bloco
        best_cost, best_pos = float('inf'), None

        # Gerador: envia blocos de progresso aos poucos
        for bloco in range(1, total_blocos + 1):
            cost, pos = optimizer.optimize(_obj_fn, iters=passos_por_bloco, verbose=False)
            best_cost, best_pos = cost, pos
            progresso_data = {
                "status": "progresso", "cenario_id": payload.cenario_id,
                "iteracao": bloco * passos_por_bloco, "total_iteracoes": payload.iters
            }
            yield f"data: {json.dumps(progresso_data)}\n\n"

        if resto > 0:
            cost, pos = optimizer.optimize(_obj_fn, iters=resto, verbose=False)
            best_cost, best_pos = cost, pos
            progresso_data = {"status": "progresso", "cenario_id": payload.cenario_id, "iteracao": payload.iters, "total_iteracoes": payload.iters}
            yield f"data: {json.dumps(progresso_data)}\n\n"

        melhores_metas = np.sort(best_pos / 10.0)
        if calendario_norm == "padrao_30":
            garantias_finais, curvas_finais = gerar_resultado_final(melhores_metas, aflu_hm3, evap_serie_m, dem_total_hm3, ret_vec_otimizacao_hm3, cap_hm3, cav_vol, cav_area, aflu_prob, evap_ano, payload.ninicio, payload.mes_inicio, vol_min)
            sim_detalhada = simular_serie_historica_detalhada_fast(curvas_finais, aflu_hm3, evap_serie_m, ret_vec_hm3, cap_hm3, cav_vol, cav_area, payload.mes_inicio, vol_min)
        else:
            curvas_finais = calculo_volume_meta_cal_fast(melhores_metas, aflu_prob, evap_ano, dem_12_hm3, cap_hm3, cav_vol, cav_area, payload.ninicio, vol_min)
            garantias_finais = engine_simulacao_temporal_cal(curvas_finais, aflu_hm3, evap_serie_m, ret_vec_otimizacao_m3s, cap_hm3, cav_vol, cav_area, payload.mes_inicio, fatores_t, vol_min)
            sim_detalhada = simular_serie_historica_detalhada_cal(curvas_finais, aflu_hm3, evap_serie_m, ret_vec_m3s, cap_hm3, cav_vol, cav_area, payload.mes_inicio, fatores_t, vol_min)
        sim_detalhada = np.where(np.isfinite(sim_detalhada), sim_detalhada, 0.0)
        volumes_hist = sim_detalhada[:, 6]
        meses_rotulo = ["JAN", "FEV", "MAR", "ABR", "MAI", "JUN", "JUL", "AGO", "SET", "OUT", "NOV", "DEZ"]
        n_sim = len(sim_detalhada)
        dem_nom_arr = np.full(n_sim, dem_nom_total_m3s, dtype=float)
        dem_ap_arr = sim_detalhada[:, 3] / fatores_t
        dem_at_arr = sim_detalhada[:, 4] / fatores_t
        fatores_arr = fatores_t
        est_arr = sim_detalhada[:, 7].astype(int)
        falha_arr = np.where((sim_detalhada[:, 3] > TOLERANCIA_DEMANDA_HM3) & (sim_detalhada[:, 4] + TOLERANCIA_FALHA_HM3 < sim_detalhada[:, 3]), "Sim", "Não").astype(object)
        rac_arr = np.where(dem_nom_arr > 0, np.maximum(0.0, (1.0 - dem_ap_arr / np.where(dem_nom_arr > 0, dem_nom_arr, 1.0)) * 100.0), 0.0)
        indicadores = indicadores_desempenho({
            "falha": falha_arr,
            "demanda_solicitada": dem_nom_arr,
            "demanda_aplicada": dem_ap_arr,
            "demanda_atendida": dem_at_arr,
            "racionamento": rac_arr,
            "fator_hm3_m3s": fatores_arr,
            "escopo_demanda": "agregada",
        }, limite_colapso_deficit_percent=payload.limite_colapso_deficit_percent)
        indicadores_por_uso = {}
        if payload.durb_m3s > 0.0 or payload.dsupl_m3s > 0.0:
            frac_at_arr = np.where(dem_ap_arr > 0, np.minimum(1.0, dem_at_arr / np.where(dem_ap_arr > 0, dem_ap_arr, 1.0)), 1.0)
            frac_durb_arr = np.asarray(payload.frac_durb, dtype=float)
            frac_dsup_arr = np.asarray(payload.frac_dsup, dtype=float)
            for uso_nome, d_uso, f_uso in [
                ("demanda_urbana", float(payload.durb_m3s), frac_durb_arr),
                ("demanda_suplementar", float(payload.dsupl_m3s), frac_dsup_arr),
            ]:
                if d_uso > 0.0:
                    nom_u = np.full(n_sim, d_uso, dtype=float)
                    ap_u = d_uso * f_uso[est_arr]
                    at_u = ap_u * frac_at_arr
                    m_u = calcular_metricas_demanda(
                        nom_u, ap_u, at_u, fatores_arr,
                        escopo_demanda=uso_nome,
                        limite_colapso_deficit_percent=payload.limite_colapso_deficit_percent,
                    )
                    m_u["rateio_escassez"] = "proporcional_a_demanda_autorizada_do_estado"
                    indicadores_por_uso[uso_nome] = m_u

        simulacao_historica = []
        for i in range(n_sim):
            mes_idx = int(meses_serie[i]) - 1
            ano_atual = int(anos_serie[i])
            fator_i = float(fatores_t[i])
            ret_sol_m3s = float(dem_ap_arr[i])
            ret_ef_m3s = float(dem_at_arr[i])
            dem_nom_m3s = float(dem_nom_arr[i])
            rac = 0.0 if ret_sol_m3s <= 0 else max(0.0, (1.0 - (ret_ef_m3s / ret_sol_m3s)) * 100.0)
            estado_idx = int(est_arr[i])
            modo_operacao = faixas_nomes[estado_idx]
            simulacao_historica.append({
                "Data": f"{meses_rotulo[mes_idx]}/{ano_atual}",
                "Dias no Mês": int(round(float(dias_arr[i]))),
                "Armazenamento Inicial": float(sim_detalhada[i, 0]),
                "Afluências (hm³/mês)": float(aflu_hm3[i]),
                "Evaporação (hm³)": float(sim_detalhada[i, 2]),
                "Demanda Nominal (m³/s)": dem_nom_m3s,
                "Demanda Solicitada (m³/s)": ret_sol_m3s,
                "Demanda Aplicada (m³/s)": ret_sol_m3s,
                "Demanda Atendida (m³/s)": ret_ef_m3s,
                "Déficit Planejado (m³/s)": dem_nom_m3s - ret_sol_m3s,
                "Déficit Não Planejado (m³/s)": ret_sol_m3s - ret_ef_m3s,
                "Déficit Total (m³/s)": dem_nom_m3s - ret_ef_m3s,
                "Déficit Planejado (hm³)": (dem_nom_m3s - ret_sol_m3s) * fator_i,
                "Déficit Não Planejado (hm³)": (ret_sol_m3s - ret_ef_m3s) * fator_i,
                "Déficit Total (hm³)": (dem_nom_m3s - ret_ef_m3s) * fator_i,
                "Racionamento (%)": float(rac),
                "Vertimento (hm³)": float(sim_detalhada[i, 5]),
                "Armazenamento Final": float(sim_detalhada[i, 6]),
                "Falha": str(falha_arr[i]),
                "Modo Operação": modo_operacao,
            })
        
        resultado_final = {
            "status": "sucesso", "cenario_id": payload.cenario_id, "custo_final": float(best_cost),
            "quantidade_faixas": int(payload.quantidade_faixas),
            "faixas_nomes": faixas_nomes,
            "niveis_meta": melhores_metas[::-1].tolist(), "garantias_obtidas": garantias_finais.tolist(),
            "matriz_curvas": curvas_finais[::-1].tolist(), "volumes_historicos": volumes_hist.tolist(),
            "indicadores": indicadores,
            "indicadores_por_uso": indicadores_por_uso,
            "simulacao_historica": simulacao_historica,
            "mes_inicio": payload.mes_inicio, "ano_inicio": payload.ano_inicio, "capacidade_hm3": cap_hm3,
            "calendario_meses": calendario_norm,
            "perfil_curva_dias_mes": [int(v) for v in dias_perfil_12.tolist()],
            "volume_minimo_hm3": round(vol_min, 6),
            "volume_minimo_percent_capacidade": round(100.0 * vol_min / cap_hm3, 4) if cap_hm3 > 0 else 0.0,
        }
        yield f"data: {json.dumps(resultado_final)}\n\n"

    except Exception as e:
        erro_data = {"status": "erro", "cenario_id": payload.cenario_id, "mensagem": str(e)}
        yield f"data: {json.dumps(erro_data)}\n\n"

@router.post("/simular")
def simular_endpoint(payload: SimularPayload):
    # StreamingResponse mantém a ligação aberta enquanto o PSO calcula
    return StreamingResponse(simular_generator(payload), media_type="text/event-stream")
