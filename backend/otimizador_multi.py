"""Otimização multi-reservatório de curvas-guia (PSO e NSGA-II).

Otimiza simultaneamente os níveis meta de 2 a 4 reservatórios acoplados em
operação em Série (transferência de montante para jusante controlada por
gatilho no receptor) ou em Paralelo (demanda conjunta compartilhada com
gatilho de transferência e divisão parcial opcional).

A dinâmica mensal reproduz as mesmas regras de ``simulador.py``, garantindo
aderência direta ao enviar as curvas otimizadas para o Simulador.
"""
import json
import os
import sqlite3
from typing import List, Literal, Optional

import numpy as np
import pyswarms as ps
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from numba import njit, prange
from pydantic import BaseModel, Field
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.termination import get_termination

from optimizer_engine import (
    CACHE_NUMBA,
    _indice_estado,
    calculo_volume_meta_cal_fast,
    corrigir_texto_db,
    diferenciar_retiradas_equivalentes,
    dinamica_mensal_fast,
    get_db_path,
    nomes_faixas,
    texto_para_legado,
)
from otimizador_pareto import (
    FOLGA_ENTRE_NIVEIS,
    HM3_POR_M3S,
    NIVEL_MAX,
    NIVEL_MIN,
    VOLUME_META_MIN,
    escolher_destaques,
)
from simulador import (
    DIAS_MES_CIVIL_REFERENCIA,
    SEGUNDOS_DIA,
    TOLERANCIA_DEMANDA_HM3,
    TOLERANCIA_FALHA_HM3,
    fatores_hm3_por_m3s,
    indicadores_desempenho,
    indicadores_sistema,
    normalizar_calendario_meses,
    normalizar_modo_simulacao,
)

router = APIRouter(prefix="/api/otimizador/multi", tags=["otimizador-multi"])

MESES_MAP = {
    "JAN": 1, "FEV": 2, "MAR": 3, "ABR": 4, "MAI": 5, "JUN": 6,
    "JUL": 7, "AGO": 8, "SET": 9, "OUT": 10, "NOV": 11, "DEZ": 12,
}
MESES_ROTULO = ["JAN", "FEV", "MAR", "ABR", "MAI", "JUN", "JUL", "AGO", "SET", "OUT", "NOV", "DEZ"]


class ReservatorioMultiItem(BaseModel):
    nome: str
    demanda_m3s: float = Field(0.0, ge=0.0)
    vol_inicial_percent: float = Field(50.0, ge=0.0, le=100.0)
    gatilho_percent: float = Field(0.0, ge=0.0, le=100.0)
    frac_durb: Optional[List[float]] = None
    garantia_req: Optional[List[float]] = None
    limite_colapso_deficit_percent: Optional[float] = Field(None, ge=0.0, le=100.0)
    volume_minimo_hm3: float = Field(0.0, ge=0.0)
    volume_minimo_percent: Optional[float] = Field(None, ge=0.0, le=100.0)


class LimitesMultiPayload(BaseModel):
    reservatorios: List[str]


class BaseMultiPayload(BaseModel):
    cenario_id: str = "padrao"
    reservatorios: List[ReservatorioMultiItem]
    modo: str = "Série"
    vazao_conjunta_m3s: float = Field(0.0, ge=0.0)
    atendimento_transferencia: float = Field(100.0, ge=0.0, le=100.0)
    divisao_parcial_paralelo: bool = False
    prob: float = Field(0.25, gt=0.0, lt=1.0)
    ninicio: int = Field(1, ge=1, le=12)
    mes_inicio: int = Field(1, ge=1, le=12)
    ano_inicio: int = 1911
    mes_fim: int = Field(12, ge=1, le=12)
    ano_fim: int = 2021
    frac_durb: List[float]
    frac_dsup: Optional[List[float]] = None
    quantidade_faixas: int = Field(4, ge=2, le=4)
    faixas_nomes: Optional[List[str]] = None
    nivel_min: float = Field(NIVEL_MIN, ge=0.05, le=0.85)
    nivel_max: float = Field(NIVEL_MAX, ge=0.15, le=0.98)
    seed: Optional[int] = 1
    limite_colapso_deficit_percent: Optional[float] = Field(None, ge=0.0, le=100.0)
    calendario_meses: str = "padrao_30"


class SimularMultiPayload(BaseMultiPayload):
    iters: int = Field(50, ge=5, le=500)
    garantia_req: List[float]
    largura_minima: float = Field(0.0, ge=0.0, le=0.25)


class ParetoMultiPayload(BaseMultiPayload):
    largura_minima: float = Field(0.05, ge=0.0, le=0.25)
    criterio_entrega: Literal["gradual", "total"] = "gradual"
    populacao: int = Field(80, ge=20, le=400)
    geracoes: int = Field(60, ge=5, le=500)


def _carregar_reservatorio_completo(nome: str):
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        legado = texto_para_legado(nome)
        row = cur.execute(
            'SELECT CORPO, COD, "CAPAC (m³)", "Est. Evap." FROM acudes '
            'WHERE CORPO = ? OR CORPO = ? LIMIT 1',
            (nome, legado),
        ).fetchone()
        if row is None:
            row = cur.execute(
                'SELECT CORPO, COD, "CAPAC (m³)", "Est. Evap." FROM acudes '
                'WHERE CORPO LIKE ? OR CORPO LIKE ? LIMIT 1',
                (f"%{nome}%", f"%{legado}%"),
            ).fetchone()
        if row is None:
            raise ValueError(f"Açude '{nome}' não encontrado na tabela 'acudes'.")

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
            raise ValueError(f"CAV não encontrada para o açude '{corrigir_texto_db(str(nome_exato))}'.")
        linhas_cav.sort(key=lambda item: float(item[0]))
        cav_vol = np.array([float(v) / 1e6 for v, _ in linhas_cav], dtype=np.float64)
        cav_area = np.array([float(a) for _, a in linhas_cav], dtype=np.float64)

        est_evap_str = str(int(float(est_evap))) if est_evap else ""
        row_evap = cur.execute(
            'SELECT JAN, FEV, MAR, ABR, MAI, JUN, JUL, AGO, "SET", OUT, NOV, DEZ '
            'FROM evaporacao WHERE COD = ? OR COD = ? LIMIT 1',
            (est_evap_str, str(est_evap)),
        ).fetchone()
        if row_evap is None:
            evap_mensal = np.ones(12, dtype=np.float64) * 150.0
        else:
            evap_mensal = np.array([0.0 if v is None else float(v) for v in row_evap], dtype=np.float64)

        linhas_vazoes = cur.execute(
            'SELECT Ano, "Mês", "Vazão (m³/s)" FROM vazoes WHERE nome_reservatorio = ?',
            (nome_exato,),
        ).fetchall()
        if not linhas_vazoes:
            linhas_vazoes = cur.execute(
                'SELECT Ano, "Mês", "Vazão (m³/s)" FROM vazoes WHERE nome_reservatorio LIKE ? OR nome_reservatorio LIKE ?',
                (f"%{nome}%", f"%{legado}%"),
            ).fetchall()
    finally:
        conn.close()

    serie_map = {}
    for ano, mes, vaz in linhas_vazoes:
        if ano is None or vaz is None:
            continue
        a = int(ano)
        m = MESES_MAP.get(str(mes).upper()[:3], 1)
        serie_map[(a, m)] = float(vaz)

    return {
        "nome": corrigir_texto_db(str(nome_exato).strip()),
        "cod": str(cod_acude),
        "est_evap": est_evap_str or str(est_evap or ""),
        "cap_hm3": cap_hm3,
        "cav_vol": cav_vol,
        "cav_area": cav_area,
        "evap_mensal": evap_mensal,
        "serie_map": serie_map,
    }


@router.post("/limites")
def limites_multi(payload: LimitesMultiPayload):
    nomes = [str(n).strip() for n in payload.reservatorios if str(n).strip()]
    if not nomes:
        return {"status": "limites", "ano_min": 1911, "mes_min": 1, "ano_max": 2021, "mes_max": 12}
    try:
        comuns = None
        for nome in nomes:
            chaves = set(_carregar_reservatorio_completo(nome)["serie_map"].keys())
            comuns = chaves if comuns is None else (comuns & chaves)
        if not comuns:
            raise ValueError("Os reservatórios selecionados não possuem meses em comum na base.")
        datas = sorted(comuns)
        return {
            "status": "limites",
            "ano_min": int(datas[0][0]),
            "mes_min": int(datas[0][1]),
            "ano_max": int(datas[-1][0]),
            "mes_max": int(datas[-1][1]),
            "meses_comuns": len(datas),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def preparar_dados_multi(payload: BaseMultiPayload):
    n_res = len(payload.reservatorios)
    if not 2 <= n_res <= 4:
        raise ValueError("A otimização multi-reservatório aceita de 2 a 4 reservatórios.")

    modo_id = normalizar_modo_simulacao(payload.modo)
    if modo_id not in ("serie", "paralelo"):
        raise ValueError("Escolha o modo de operação Série ou Paralelo para múltiplos reservatórios.")

    quantidade = int(payload.quantidade_faixas)
    if not 2 <= quantidade <= 4:
        raise ValueError("A quantidade de níveis deve estar entre 2 e 4.")
    if len(payload.frac_durb) != quantidade:
        raise ValueError(f"Informe exatamente {quantidade} frações de atendimento da demanda.")
    frac_padrao = np.asarray(payload.frac_durb, dtype=np.float64)
    if np.any(frac_padrao < 0.0) or np.any(frac_padrao > 1.0):
        raise ValueError("As frações de atendimento devem estar entre 0 e 1.")

    frac_ret = np.zeros((n_res, quantidade), dtype=np.float64)
    frac_ret_otim = np.zeros((n_res, quantidade), dtype=np.float64)
    for r, item in enumerate(payload.reservatorios):
        fr = frac_padrao if item.frac_durb is None else np.asarray(item.frac_durb, dtype=np.float64)
        if len(fr) != quantidade:
            raise ValueError(f"O reservatório '{item.nome}' deve informar {quantidade} frações de atendimento.")
        if np.any(fr < 0.0) or np.any(fr > 1.0):
            raise ValueError(f"As frações de atendimento de '{item.nome}' devem estar entre 0 e 1.")
        frac_ret[r] = fr
        frac_ret_otim[r] = diferenciar_retiradas_equivalentes(fr)

    nivel_min = float(payload.nivel_min)
    nivel_max = float(payload.nivel_max)
    if nivel_max <= nivel_min + 0.05:
        raise ValueError("O limite superior das faixas deve ser pelo menos 5 p.p. maior que o limite inferior.")

    nomes_niveis = nomes_faixas(quantidade, payload.faixas_nomes)
    modo_int = 1 if modo_id == "serie" else 2
    modo_rotulo = "Série" if modo_id == "serie" else "Paralelo"

    fisicos = [_carregar_reservatorio_completo(r.nome) for r in payload.reservatorios]
    comuns = None
    for f in fisicos:
        chaves = set(f["serie_map"].keys())
        comuns = chaves if comuns is None else (comuns & chaves)

    dt_ini = (int(payload.ano_inicio), int(payload.mes_inicio))
    dt_fim = (int(payload.ano_fim), int(payload.mes_fim))
    datas = sorted(d for d in (comuns or set()) if dt_ini <= d <= dt_fim)
    if len(datas) < 24:
        raise ValueError("O período selecionado precisa ter pelo menos 24 meses em comum entre os reservatórios.")

    calendario_norm = normalizar_calendario_meses(payload.calendario_meses)
    n_meses = len(datas)
    meses_arr = np.array([m for _, m in datas], dtype=np.int32)
    anos_arr = np.array([a for a, _ in datas], dtype=np.int32)
    dias_arr, fatores_t = fatores_hm3_por_m3s(anos_arr, meses_arr, calendario_norm)
    dias_perfil_12 = np.full(12, 30.0, dtype=np.float64) if calendario_norm == "padrao_30" else DIAS_MES_CIVIL_REFERENCIA.copy()
    fatores_12 = dias_perfil_12 * (SEGUNDOS_DIA / 1e6)

    max_cav = max(len(f["cav_vol"]) for f in fisicos)
    cav_vol = np.zeros((n_res, max_cav), dtype=np.float64)
    cav_area = np.zeros((n_res, max_cav), dtype=np.float64)
    cav_lens = np.zeros(n_res, dtype=np.int32)

    aflu_hm3 = np.zeros((n_res, n_meses), dtype=np.float64)
    evap_m = np.zeros((n_res, n_meses), dtype=np.float64)
    cap_hm3 = np.zeros(n_res, dtype=np.float64)
    vol_ini_hm3 = np.zeros(n_res, dtype=np.float64)
    vol_min_hm3 = np.zeros(n_res, dtype=np.float64)
    dem_nom_m3s = np.zeros(n_res, dtype=np.float64)
    dem_curva_12_hm3 = np.zeros((n_res, 12), dtype=np.float64)
    gatilho_pct = np.zeros(n_res, dtype=np.float64)
    aflu_prob = np.zeros((n_res, 12), dtype=np.float64)
    evap_ano = np.zeros((n_res, 12), dtype=np.float64)

    vazao_conj_m3s = float(payload.vazao_conjunta_m3s)
    k_shift = int(payload.ninicio) - 1

    for r, (item, fis) in enumerate(zip(payload.reservatorios, fisicos)):
        L = len(fis["cav_vol"])
        cav_vol[r, :L] = fis["cav_vol"]
        cav_area[r, :L] = fis["cav_area"]
        cav_lens[r] = L
        cap_hm3[r] = fis["cap_hm3"]
        vol_ini_hm3[r] = fis["cap_hm3"] * (float(item.vol_inicial_percent) / 100.0)
        if item.volume_minimo_percent is not None:
            vm_r = float(fis["cap_hm3"]) * float(item.volume_minimo_percent) / 100.0
        else:
            vm_r = float(item.volume_minimo_hm3 or 0.0)
        if not (0.0 <= vm_r <= fis["cap_hm3"] * (1.0 + 1e-9) + 1e-12):
            raise ValueError(f"O volume mínimo operacional de '{fis['nome']}' deve estar entre 0 e a capacidade.")
        if vm_r > float(np.max(fis["cav_vol"])) * (1.0 + 1e-6) + 1e-12:
            raise ValueError(f"O volume mínimo operacional de '{fis['nome']}' excede o limite superior da curva CAV.")
        vol_min_hm3[r] = vm_r
        dem_nom_m3s[r] = float(item.demanda_m3s)
        gatilho_pct[r] = float(item.gatilho_percent)

        # Demanda de referência usada apenas para dar formato sazonal às curvas-guia
        # do reservatório (a simulação acoplada usa sempre a demanda nominal real).
        if modo_int == 1 and r < n_res - 1:
            dem_ref_m3s = max(0.0, dem_nom_m3s[r] - vazao_conj_m3s * (float(payload.atendimento_transferencia) / 100.0))
        elif modo_int == 1 and r > 0 and dem_nom_m3s[r] <= 0.0:
            dem_ref_m3s = vazao_conj_m3s
        elif modo_int == 2 and r == 0:
            dem_ref_m3s = dem_nom_m3s[r] + vazao_conj_m3s
        elif modo_int == 2 and dem_nom_m3s[r] <= 0.0:
            dem_ref_m3s = vazao_conj_m3s
        else:
            dem_ref_m3s = dem_nom_m3s[r]
        limite_formato = max(1e-4, 0.04 * fis["cap_hm3"])
        dem_12_base = np.clip(dem_ref_m3s * fatores_12, 1e-4, limite_formato)
        dem_curva_12_hm3[r] = np.concatenate([dem_12_base[k_shift:], dem_12_base[:k_shift]])

        for t, dt in enumerate(datas):
            aflu_hm3[r, t] = fis["serie_map"][dt] * fatores_t[t]
            evap_m[r, t] = fis["evap_mensal"][dt[1] - 1] / 1000.0

        aflu_p12 = np.zeros(12, dtype=np.float64)
        evap_12 = np.zeros(12, dtype=np.float64)
        for m in range(1, 13):
            sel = meses_arr == m
            aflu_p12[m - 1] = np.quantile(aflu_hm3[r, sel], payload.prob) if np.any(sel) else 0.0
            evap_12[m - 1] = fis["evap_mensal"][m - 1] / 1000.0
        aflu_prob[r] = np.concatenate([aflu_p12[k_shift:], aflu_p12[:k_shift]])
        evap_ano[r] = np.concatenate([evap_12[k_shift:], evap_12[:k_shift]])

    dem_norm_sys_m3s = float(np.sum(dem_nom_m3s)) + (vazao_conj_m3s if modo_int == 2 else 0.0)
    if dem_norm_sys_m3s <= 0.0:
        raise ValueError("Informe ao menos uma demanda ou vazão conjunta maior que zero.")
    dem_norm_sys_hm3 = dem_norm_sys_m3s * HM3_POR_M3S

    return {
        "n_res": n_res,
        "n_meses": n_meses,
        "n_estados": quantidade,
        "n_curvas": quantidade - 1,
        "nomes_niveis": nomes_niveis,
        "modo_int": modo_int,
        "modo_rotulo": modo_rotulo,
        "datas": datas,
        "anos_arr": anos_arr,
        "meses_arr": meses_arr,
        "dias_arr": dias_arr,
        "fatores_t": fatores_t,
        "calendario_meses": calendario_norm,
        "perfil_curva_dias_mes": [int(v) for v in dias_perfil_12.tolist()],
        "fisicos": fisicos,
        "itens": payload.reservatorios,
        "aflu_hm3": aflu_hm3,
        "evap_m": evap_m,
        "cap_hm3": cap_hm3,
        "vol_ini_hm3": vol_ini_hm3,
        "vol_min_hm3": vol_min_hm3,
        "dem_nom_m3s": dem_nom_m3s,
        "dem_curva_12_hm3": dem_curva_12_hm3,
        "gatilho_pct": gatilho_pct,
        "cav_vol": cav_vol,
        "cav_area": cav_area,
        "cav_lens": cav_lens,
        "aflu_prob": aflu_prob,
        "evap_ano": evap_ano,
        "frac_ret": frac_ret,
        "frac_ret_otim": frac_ret_otim,
        "frac_sys_alvo": diferenciar_retiradas_equivalentes(frac_padrao),
        "nivel_min": nivel_min,
        "nivel_max": nivel_max,
        "vazao_conj_m3s": vazao_conj_m3s,
        "atend_transf": float(payload.atendimento_transferencia) / 100.0,
        "atend_transf_pct": float(payload.atendimento_transferencia),
        "divisao_parcial": bool(payload.divisao_parcial_paralelo),
        "dem_norm_sys_m3s": dem_norm_sys_m3s,
        "dem_norm_sys_hm3": dem_norm_sys_hm3,
        "ninicio": int(payload.ninicio),
        "mes_inicio": int(datas[0][1]),
        "ano_inicio": int(datas[0][0]),
        "mes_fim": int(datas[-1][1]),
        "ano_fim": int(datas[-1][0]),
        "limite_colapso_deficit_percent": payload.limite_colapso_deficit_percent,
    }


@njit(cache=CACHE_NUMBA)
def _simular_multi_core(
    nmetas_all, aflu_hm3, evap_m, cap_hm3, vol_ini_hm3, vol_min_hm3, dem_nom_m3s, gatilho_pct,
    cav_vol, cav_area, cav_lens, frac_ret, frac_ret_alvo, frac_sys_alvo,
    modo_int, vazao_conj_m3s, atend_transf, divisao_parcial, meses_arr, fatores_t,
    guardar_detalhes
):
    n_res = aflu_hm3.shape[0]
    n_meses = aflu_hm3.shape[1]
    n_est = frac_ret.shape[1]

    vols = vol_ini_hm3.copy()
    vol_pos_nat = np.empty(n_res)
    fator = np.empty(n_res)
    idx_est = np.empty(n_res, dtype=np.int32)
    dem_nom_t = np.empty(n_res)
    dem_final = np.empty(n_res)
    aloc_conj = np.zeros(n_res)
    transf_rec = np.empty(n_res)
    transf_env = np.empty(n_res)

    falhas_res = np.zeros(n_res, dtype=np.int32)
    entregue_res = np.zeros(n_res)
    vol_min_res = vol_ini_hm3.copy()
    falhas_nivel_sys = np.zeros(n_est, dtype=np.int32)
    falhas_nivel_res = np.zeros((n_res, n_est), dtype=np.int32)

    falhas_sys = 0
    rac_sys = 0
    entregue_sys = 0.0
    deficit_sys = 0.0
    deficit_quad_sys = 0.0

    dem_norm_sys_m3s = 0.0
    for r in range(n_res):
        dem_norm_sys_m3s += dem_nom_m3s[r]
    if modo_int == 2:
        dem_norm_sys_m3s += vazao_conj_m3s

    if guardar_detalhes:
        vols_hist = np.empty((n_res, n_meses))
        # col: 0=v_ini, 1=aflu, 2=evap, 3=dem_final(ap), 4=ret_ef, 5=vert, 6=v_fin, 7=est,
        #      8=t_rec, 9=t_env, 10=dem_nom_local, 11=conj_bruta, 12=conj_aplicada, 13=conj_atendida, 14=fator_rac
        detalhes = np.empty((n_res, n_meses, 15))
    else:
        vols_hist = np.empty((1, 1))
        detalhes = np.empty((1, 1, 1))

    for t in range(n_meses):
        fator_mes = fatores_t[t]
        vazao_conj_hm3 = vazao_conj_m3s * fator_mes
        dem_norm_sys = dem_norm_sys_m3s * fator_mes
        inv_dem_norm = 1.0 / dem_norm_sys if dem_norm_sys > 0.0 else 0.0
        idx_mes = meses_arr[t] - 1
        for r in range(n_res):
            dem_nom_t[r] = dem_nom_m3s[r] * fator_mes
            inv_cap = 1.0 / cap_hm3[r] if cap_hm3[r] > 0.0 else 0.0
            est = _indice_estado(nmetas_all[r], idx_mes, vols[r] * inv_cap, n_est)
            idx_est[r] = est
            fator[r] = frac_ret[r, est]
            L = cav_lens[r]
            vpn, _, _, _ = dinamica_mensal_fast(
                vols[r], aflu_hm3[r, t], evap_m[r, t], 0.0, 0.0,
                cap_hm3[r], cav_vol[r, :L], cav_area[r, :L],
            )
            vol_pos_nat[r] = vpn
            transf_rec[r] = 0.0
            transf_env[r] = 0.0
            aloc_conj[r] = 0.0

        if modo_int == 2:
            aloc_conj[0] = vazao_conj_hm3

            for r in range(n_res - 1):
                vol_gat = cap_hm3[r] * (gatilho_pct[r] * 0.01)
                carga = aloc_conj[r]
                if carga > 0.0:
                    f_prox = fator[r + 1]
                    dem_esp_prox = dem_nom_t[r + 1] * f_prox
                    dem_tot_prox = dem_esp_prox + carga * f_prox
                    if vols[r] < vol_gat:
                        disp_prox_tot = vol_pos_nat[r + 1] - vol_min_hm3[r + 1]
                        if disp_prox_tot < 0.0:
                            disp_prox_tot = 0.0
                        if disp_prox_tot >= dem_tot_prox:
                            aloc_conj[r] = 0.0
                            aloc_conj[r + 1] += carga
                        elif divisao_parcial and f_prox > 0.0:
                            disp_prox = disp_prox_tot - dem_esp_prox
                            if disp_prox > 1e-12:
                                mov = disp_prox / f_prox
                                if mov > carga:
                                    mov = carga
                                aloc_conj[r] -= mov
                                aloc_conj[r + 1] += mov
                    elif divisao_parcial and f_prox > 0.0:
                        f_cur = fator[r]
                        dem_esp_cur = dem_nom_t[r] * f_cur
                        disp_cur = vol_pos_nat[r] - vol_min_hm3[r] - dem_esp_cur
                        if disp_cur < 0.0:
                            disp_cur = 0.0
                        req_cur = carga * f_cur
                        if req_cur > disp_cur + 1e-12 and f_cur > 0.0:
                            def_bruto = (req_cur - disp_cur) / f_cur
                            disp_prox = vol_pos_nat[r + 1] - vol_min_hm3[r + 1] - dem_esp_prox
                            if disp_prox > 1e-12:
                                mov = disp_prox / f_prox
                                if mov > def_bruto:
                                    mov = def_bruto
                                aloc_conj[r] -= mov
                                aloc_conj[r + 1] += mov

            for r in range(n_res):
                dem_final[r] = (dem_nom_t[r] + aloc_conj[r]) * fator[r]
        else:
            for r in range(n_res):
                dem_final[r] = dem_nom_t[r] * fator[r]
            for r in range(1, n_res):
                sender = r
                receiver = r - 1
                vol_gat = cap_hm3[receiver] * (gatilho_pct[receiver] * 0.01)
                if vol_pos_nat[receiver] < vol_gat:
                    vol_dem_t = vazao_conj_hm3 * atend_transf
                    disp = vol_pos_nat[sender] - vol_min_hm3[sender]
                    if disp < 0.0:
                        disp = 0.0
                    qtd = vol_dem_t if vol_dem_t < disp else disp
                    vol_pos_nat[receiver] += qtd
                    vol_pos_nat[sender] -= qtd
                    transf_rec[receiver] += qtd
                    transf_env[sender] += qtd

        falhou_mes = False
        rac_mes = False
        ret_mes_sys = 0.0
        for r in range(n_res):
            v_ini = vols[r]
            L = cav_lens[r]
            delta_t = (transf_rec[r] - transf_env[r]) if modo_int == 1 else 0.0
            v_fin, ret_ef, vert, evap = dinamica_mensal_fast(
                v_ini, aflu_hm3[r, t] + delta_t, evap_m[r, t], dem_final[r],
                vol_min_hm3[r], cap_hm3[r], cav_vol[r, :L], cav_area[r, :L],
            )
            vols[r] = v_fin
            entregue_res[r] += ret_ef
            ret_mes_sys += ret_ef
            if v_fin < vol_min_res[r]:
                vol_min_res[r] = v_fin
            if fator[r] < frac_ret[r, 0] - 1e-12:
                rac_mes = True
            if dem_final[r] > 1e-12 and ret_ef + 1e-9 < dem_final[r]:
                falhas_res[r] += 1
                deficit_sys += dem_final[r] - ret_ef
                falhou_mes = True

            dem_base_r = dem_nom_t[r] + (aloc_conj[r] if modo_int == 2 else 0.0)
            for k in range(n_est):
                if dem_base_r > 1e-12:
                    if ret_ef + 1e-9 < dem_base_r * frac_ret_alvo[r, k]:
                        falhas_nivel_res[r, k] += 1
                elif idx_est[r] > k:
                    falhas_nivel_res[r, k] += 1

            if guardar_detalhes:
                vols_hist[r, t] = v_fin
                detalhes[r, t, 0] = v_ini
                detalhes[r, t, 1] = aflu_hm3[r, t]
                detalhes[r, t, 2] = evap
                detalhes[r, t, 3] = dem_final[r]
                detalhes[r, t, 4] = ret_ef
                detalhes[r, t, 5] = vert
                detalhes[r, t, 6] = v_fin
                detalhes[r, t, 7] = idx_est[r]
                detalhes[r, t, 8] = transf_rec[r]
                detalhes[r, t, 9] = transf_env[r]
                detalhes[r, t, 10] = dem_nom_t[r]
                detalhes[r, t, 11] = aloc_conj[r] if modo_int == 2 else 0.0
                conj_ap_r = aloc_conj[r] * fator[r] if modo_int == 2 else 0.0
                detalhes[r, t, 12] = conj_ap_r
                frac_at = (ret_ef / dem_final[r]) if dem_final[r] > 0.0 else 1.0
                if frac_at > 1.0:
                    frac_at = 1.0
                detalhes[r, t, 13] = conj_ap_r * frac_at
                detalhes[r, t, 14] = fator[r]

        if falhou_mes:
            falhas_sys += 1
        if rac_mes:
            rac_sys += 1
        entregue_sys += ret_mes_sys
        if dem_norm_sys > 0.0:
            dif = dem_norm_sys - ret_mes_sys
            if dif > 0.0:
                rel = dif * inv_dem_norm
                deficit_quad_sys += rel * rel
        for k in range(n_est):
            alvo_k = dem_norm_sys * frac_sys_alvo[k]
            if ret_mes_sys + 1e-9 < alvo_k:
                falhas_nivel_sys[k] += 1

    garantias_sys = np.empty(n_est)
    for k in range(n_est):
        garantias_sys[k] = 1.0 - (falhas_nivel_sys[k] / n_meses)
    garantias_res = np.empty((n_res, n_est))
    for r in range(n_res):
        for k in range(n_est):
            garantias_res[r, k] = 1.0 - (falhas_nivel_res[r, k] / n_meses)

    return (
        falhas_sys, entregue_sys, deficit_sys, rac_sys, deficit_quad_sys,
        garantias_sys, garantias_res, falhas_res, entregue_res, vol_min_res, vols_hist, detalhes,
    )


@njit(cache=CACHE_NUMBA)
def _construir_curvas_multi(
    x_vec, escala, ordenar_por_res, n_res, n_curvas,
    aflu_prob, evap_ano, dem_curva_12_hm3, cap_hm3, vol_min_hm3, cav_vol, cav_area, cav_lens, ninicio
):
    nmetas_all = np.empty((n_res, n_curvas, 12))
    min_folga = 1.0
    min_meta = 1e9
    min_larg = 1.0
    if n_curvas >= 2:
        min_larg = 1e9

    for r in range(n_res):
        niveis = np.empty(n_curvas)
        base = r * n_curvas
        for j in range(n_curvas):
            niveis[j] = x_vec[base + j] * escala
        if ordenar_por_res:
            niveis = np.sort(niveis)

        if n_curvas > 1:
            for j in range(n_curvas - 1):
                df = niveis[j + 1] - niveis[j]
                if df < min_folga:
                    min_folga = df

        L = cav_lens[r]
        nm = calculo_volume_meta_cal_fast(
            niveis, aflu_prob[r], evap_ano[r], dem_curva_12_hm3[r],
            cap_hm3[r], cav_vol[r, :L], cav_area[r, :L], ninicio, vol_min_hm3[r],
        )
        for j in range(n_curvas):
            for c in range(12):
                val = nm[j, c]
                nmetas_all[r, j, c] = val
                if val < min_meta:
                    min_meta = val

        if n_curvas >= 2:
            for c in range(12):
                col = np.sort(nm[:, c])
                for j in range(n_curvas - 1):
                    dc = col[j + 1] - col[j]
                    if dc < min_larg:
                        min_larg = dc

    return nmetas_all, min_folga, min_meta, min_larg


@njit(parallel=True, cache=CACHE_NUMBA)
def _avaliar_lote_pso_multi(
    x_matrix, n_res, n_curvas,
    aflu_hm3, evap_m, cap_hm3, vol_ini_hm3, vol_min_hm3, dem_nom_m3s, dem_curva_12_hm3, gatilho_pct,
    cav_vol, cav_area, cav_lens, frac_ret_otim, frac_sys_alvo, garantia_req_res,
    aflu_prob, evap_ano, ninicio, modo_int, vazao_conj_m3s, atend_transf, divisao_parcial,
    meses_arr, fatores_t, largura_minima
):
    n_particles = x_matrix.shape[0]
    n_est = garantia_req_res.shape[1]
    resultados = np.empty(n_particles)
    for i in prange(n_particles):
        nmetas_all, min_folga, min_meta, min_larg = _construir_curvas_multi(
            x_matrix[i], 0.1, False, n_res, n_curvas,
            aflu_prob, evap_ano, dem_curva_12_hm3, cap_hm3, vol_min_hm3, cav_vol, cav_area, cav_lens, ninicio,
        )
        if n_curvas > 1 and min_folga < FOLGA_ENTRE_NIVEIS:
            resultados[i] = 1e7
            continue
        if min_meta <= VOLUME_META_MIN:
            resultados[i] = 1e6
            continue
        if largura_minima > 0.0 and n_curvas >= 2 and min_larg < largura_minima:
            resultados[i] = 1e6 + (largura_minima - min_larg) * 1e5
            continue
        _, _, _, _, _, _, garantias_res, _, _, _, _, _ = _simular_multi_core(
            nmetas_all, aflu_hm3, evap_m, cap_hm3, vol_ini_hm3, vol_min_hm3, dem_nom_m3s, gatilho_pct,
            cav_vol, cav_area, cav_lens, frac_ret_otim, frac_ret_otim, frac_sys_alvo,
            modo_int, vazao_conj_m3s, atend_transf, divisao_parcial, meses_arr, fatores_t, False,
        )
        erro = 0.0
        for r in range(n_res):
            for k in range(n_est):
                denom = abs(garantia_req_res[r, k])
                if denom < 1e-9:
                    denom = 1e-9
                d = (garantias_res[r, k] - garantia_req_res[r, k]) / denom
                erro += d * d
        resultados[i] = erro
    return resultados


@njit(parallel=True, cache=CACHE_NUMBA)
def _avaliar_populacao_pareto_multi(
    X, n_res, n_curvas,
    aflu_hm3, evap_m, cap_hm3, vol_ini_hm3, vol_min_hm3, dem_nom_m3s, dem_curva_12_hm3, gatilho_pct,
    cav_vol, cav_area, cav_lens, frac_ret, frac_sys_alvo,
    aflu_prob, evap_ano, ninicio, modo_int, vazao_conj_m3s, atend_transf, divisao_parcial,
    meses_arr, fatores_t, largura_minima, modo_gradual
):
    n_pop = X.shape[0]
    F = np.empty((n_pop, 2))
    G = np.empty((n_pop, 3))
    for i in prange(n_pop):
        nmetas_all, min_folga, min_meta, min_larg = _construir_curvas_multi(
            X[i], 1.0, True, n_res, n_curvas,
            aflu_prob, evap_ano, dem_curva_12_hm3, cap_hm3, vol_min_hm3, cav_vol, cav_area, cav_lens, ninicio,
        )
        G[i, 0] = FOLGA_ENTRE_NIVEIS - min_folga
        G[i, 1] = VOLUME_META_MIN - min_meta
        G[i, 2] = largura_minima - min_larg

        falhas_sys, entregue_sys, _, _, def_quad_sys, _, _, _, _, _, _, _ = _simular_multi_core(
            nmetas_all, aflu_hm3, evap_m, cap_hm3, vol_ini_hm3, vol_min_hm3, dem_nom_m3s, gatilho_pct,
            cav_vol, cav_area, cav_lens, frac_ret, frac_ret, frac_sys_alvo,
            modo_int, vazao_conj_m3s, atend_transf, divisao_parcial, meses_arr, fatores_t, False,
        )
        F[i, 0] = falhas_sys
        F[i, 1] = def_quad_sys if modo_gradual else -entregue_sys
    return F, G


def _saidas_de_detalhes_multi(d, detalhes):
    n_res = d["n_res"]
    n_meses = d["n_meses"]
    modo_int = d["modo_int"]
    fatores_t = d["fatores_t"]
    dias_arr = d["dias_arr"]
    saidas = []
    for r in range(n_res):
        dem_ap_hm3 = detalhes[r, :, 3]
        ret_ef_hm3 = detalhes[r, :, 4]
        dem_nom_total_hm3 = detalhes[r, :, 10] + (detalhes[r, :, 11] if modo_int == 2 else 0.0)
        fator_rac = detalhes[r, :, 14]
        falha_bool = (dem_ap_hm3 > TOLERANCIA_DEMANDA_HM3) & ((ret_ef_hm3 + TOLERANCIA_FALHA_HM3) < dem_ap_hm3)
        saidas.append({
            "armazenamento_inicial": detalhes[r, :, 0],
            "armazenamento_final": detalhes[r, :, 6],
            "demanda_solicitada": dem_nom_total_hm3 / fatores_t,
            "demanda_aplicada": dem_ap_hm3 / fatores_t,
            "demanda_atendida": ret_ef_hm3 / fatores_t,
            "retirada_total": (ret_ef_hm3 + detalhes[r, :, 9]) / fatores_t,
            "racionamento": np.clip((1.0 - fator_rac) * 100.0, 0.0, 100.0),
            "transferencia_recebida": detalhes[r, :, 8] / fatores_t,
            "transferencia_enviada": detalhes[r, :, 9] / fatores_t,
            "evaporacao_hm3": detalhes[r, :, 2],
            "vertimento_hm3": detalhes[r, :, 5],
            "falha": np.where(falha_bool, "Sim", "Não").astype(object),
            "responsavel_conjunta": (detalhes[r, :, 11] > TOLERANCIA_DEMANDA_HM3) if modo_int == 2 else np.zeros(n_meses, dtype=bool),
            "conjunta_solicitada": detalhes[r, :, 11] / fatores_t,
            "conjunta_aplicada": detalhes[r, :, 12] / fatores_t,
            "conjunta_atendida": detalhes[r, :, 13] / fatores_t,
            "fonte_complementar": np.zeros(n_meses, dtype=float),
            "dias_mes": dias_arr.copy(),
            "fator_hm3_m3s": fatores_t.copy(),
        })
    return saidas


def _montar_resumo_multi(d, x_vec, escala=1.0, ordenar_por_res=True, incluir_simulacao=False, criterio_entrega="gradual", garantia_req_res=None):
    n_res = d["n_res"]
    n_curvas = d["n_curvas"]
    n_meses = d["n_meses"]
    fatores_t = d["fatores_t"]
    dias_arr = d["dias_arr"]
    soma_fatores = float(np.sum(fatores_t))
    x_arr = np.asarray(x_vec, dtype=np.float64)

    nmetas_all, _, _, _ = _construir_curvas_multi(
        x_arr, escala, ordenar_por_res, n_res, n_curvas,
        d["aflu_prob"], d["evap_ano"], d["dem_curva_12_hm3"], d["cap_hm3"], d["vol_min_hm3"],
        d["cav_vol"], d["cav_area"], d["cav_lens"], d["ninicio"],
    )
    (
        falhas_sys, entregue_sys, deficit_sys, rac_sys, def_quad_sys,
        garantias_sys, garantias_res, falhas_res, entregue_res, vol_min_res, vols_hist, detalhes,
    ) = _simular_multi_core(
        nmetas_all, d["aflu_hm3"], d["evap_m"], d["cap_hm3"], d["vol_ini_hm3"], d["vol_min_hm3"],
        d["dem_nom_m3s"], d["gatilho_pct"], d["cav_vol"], d["cav_area"], d["cav_lens"],
        d["frac_ret"], d["frac_ret_otim"], d["frac_sys_alvo"], d["modo_int"], d["vazao_conj_m3s"],
        d["atend_transf"], d["divisao_parcial"], d["meses_arr"], fatores_t, True,
    )

    saidas_harmonizadas = _saidas_de_detalhes_multi(d, detalhes)
    lim_col_sys = d.get("limite_colapso_deficit_percent")
    ind_sistema = indicadores_sistema(saidas_harmonizadas, d["modo_rotulo"], limite_colapso_deficit_percent=lim_col_sys)

    demanda_normal_total = float(d["dem_norm_sys_m3s"] * soma_fatores)
    obj_entrega = float(def_quad_sys) if criterio_entrega == "gradual" else -float(entregue_sys)

    reservatorios_out = []
    for r in range(n_res):
        niveis_r = x_arr[r * n_curvas:(r + 1) * n_curvas] * escala
        if ordenar_por_res:
            niveis_r = np.sort(niveis_r)
        fis = d["fisicos"][r]
        item = d["itens"][r]
        vols_r = np.where(np.isfinite(vols_hist[r]), vols_hist[r], 0.0)
        lim_col_r = item.limite_colapso_deficit_percent if item.limite_colapso_deficit_percent is not None else lim_col_sys
        ind_r = indicadores_desempenho(saidas_harmonizadas[r], limite_colapso_deficit_percent=lim_col_r)
        entry = {
            "nome": fis["nome"],
            "cod": fis["cod"],
            "est_evap": fis["est_evap"],
            "capacidade_hm3": round(float(d["cap_hm3"][r]), 4),
            "volume_minimo_hm3": round(float(d["vol_min_hm3"][r]), 6),
            "volume_minimo_percent_capacidade": round(100.0 * float(d["vol_min_hm3"][r]) / float(d["cap_hm3"][r]), 4) if d["cap_hm3"][r] > 0 else 0.0,
            "demanda_m3s": float(item.demanda_m3s),
            "vol_inicial_percent": float(item.vol_inicial_percent),
            "gatilho_percent": float(item.gatilho_percent),
            "frac_durb": [float(v) for v in d["frac_ret"][r]],
            "garantias_obtidas": [float(g) for g in garantias_res[r]],
            **({"garantias_requeridas": [float(g) for g in garantia_req_res[r]]} if garantia_req_res is not None else {}),
            "niveis_meta": np.round(niveis_r[::-1], 6).tolist(),
            "matriz_curvas": np.round(nmetas_all[r][::-1], 6).tolist(),
            "meses_falha": int(falhas_res[r]),
            "garantia_percent": round(100.0 * (1.0 - falhas_res[r] / n_meses), 3),
            "entregue_hm3": round(float(entregue_res[r]), 4),
            "volume_minimo_percent": round(100.0 * float(vol_min_res[r]) / float(d["cap_hm3"][r]), 2) if d["cap_hm3"][r] > 0 else 0.0,
            "volumes_historicos": np.round(vols_r, 3).tolist(),
            "indicadores": ind_r,
        }
        if incluir_simulacao:
            sim_rows = []
            for t in range(n_meses):
                ano_t, mes_t = d["datas"][t]
                fator_t = float(fatores_t[t])
                dem_nom_t = float(saidas_harmonizadas[r]["demanda_solicitada"][t])
                ret_sol = float(detalhes[r, t, 3] / fator_t)
                ret_ef = float(detalhes[r, t, 4] / fator_t)
                rac_pct = 0.0 if dem_nom_t <= 0 else max(0.0, (1.0 - ret_sol / dem_nom_t) * 100.0)
                est_idx = int(detalhes[r, t, 7])
                sim_rows.append({
                    "Data": f"{MESES_ROTULO[mes_t - 1]}/{ano_t}",
                    "Dias no Mês": int(round(float(dias_arr[t]))),
                    "Armazenamento Inicial": round(float(detalhes[r, t, 0]), 4),
                    "Afluências (hm³/mês)": round(float(detalhes[r, t, 1]), 4),
                    "Evaporação (hm³)": round(float(detalhes[r, t, 2]), 4),
                    "Demanda Solicitada (m³/s)": dem_nom_t,
                    "Demanda Aplicada (m³/s)": ret_sol,
                    "Demanda Atendida (m³/s)": ret_ef,
                    "Déficit Planejado (m³/s)": dem_nom_t - ret_sol,
                    "Déficit Não Planejado (m³/s)": ret_sol - ret_ef,
                    "Déficit Total (m³/s)": dem_nom_t - ret_ef,
                    "Déficit Planejado (hm³)": (dem_nom_t - ret_sol) * fator_t,
                    "Déficit Não Planejado (hm³)": (ret_sol - ret_ef) * fator_t,
                    "Déficit Total (hm³)": (dem_nom_t - ret_ef) * fator_t,
                    "Racionamento (%)": round(rac_pct, 2),
                    "Vertimento (hm³)": round(float(detalhes[r, t, 5]), 4),
                    "Armazenamento Final": round(float(detalhes[r, t, 6]), 4),
                    "Transferência Recebida (m³/s)": round(float(detalhes[r, t, 8] / fator_t), 6),
                    "Transferência Enviada (m³/s)": round(float(detalhes[r, t, 9] / fator_t), 6),
                    "Falha": "Sim" if (detalhes[r, t, 3] > TOLERANCIA_DEMANDA_HM3 and detalhes[r, t, 4] + TOLERANCIA_FALHA_HM3 < detalhes[r, t, 3]) else "Não",
                    "Modo Operação": d["nomes_niveis"][est_idx],
                })
            entry["simulacao_historica"] = sim_rows
        reservatorios_out.append(entry)

    vol_min_sys = min(r["volume_minimo_percent"] for r in reservatorios_out) if reservatorios_out else 0.0
    def_plan_sys = round(sum(r["indicadores"]["deficit_planejado_hm3"] for r in reservatorios_out), 4)
    def_nplan_sys = round(sum(r["indicadores"]["deficit_nao_planejado_hm3"] for r in reservatorios_out), 4)
    def_tot_sys = round(sum(r["indicadores"]["deficit_total_hm3"] for r in reservatorios_out), 4)

    return {
        "meses_falha": int(falhas_sys),
        "meses_falha_qualquer_unidade": ind_sistema["meses_falha_qualquer_unidade"],
        "meses_falha_simultanea": ind_sistema["meses_falha_simultanea"],
        "falhas_sistemicas": ind_sistema["falhas_sistemicas"],
        "meses_avaliaveis_sistema": ind_sistema["meses_avaliaveis_sistema"],
        "garantia_qualquer_unidade_percent": ind_sistema["garantia_qualquer_unidade_percent"],
        "garantia_simultanea_percent": ind_sistema["garantia_simultanea_percent"],
        "indicador_falha_otimizado": "meses_falha_qualquer_unidade",
        "descricao_indicador_falha_otimizado": "Meses com falha no cumprimento da regra em pelo menos uma unidade com demanda aplicável",
        "indicadores_sistema": ind_sistema,
        "garantia_percent": round(100.0 * (1.0 - falhas_sys / n_meses), 3),
        "entregue_hm3": round(float(entregue_sys), 4),
        "entregue_percent": round(100.0 * entregue_sys / demanda_normal_total, 3) if demanda_normal_total > 0 else 0.0,
        "vazao_media_lps": round(1000.0 * entregue_sys / soma_fatores, 2) if soma_fatores > 0 else 0.0,
        "deficit_hm3": round(float(deficit_sys), 4),
        "deficit_planejado_hm3": def_plan_sys,
        "deficit_nao_planejado_hm3": def_nplan_sys,
        "deficit_total_hm3": def_tot_sys,
        "meses_racionamento": int(rac_sys),
        "volume_minimo_percent": round(float(vol_min_sys), 2),
        "deficit_quadratico_percent": round(100.0 * float(np.sqrt(def_quad_sys / n_meses)), 4),
        "objetivo_entrega": obj_entrega,
        "garantias_obtidas": [float(g) for g in garantias_sys],
        "faixas_nomes": d["nomes_niveis"],
        "reservatorios": reservatorios_out,
        # compatibilidade direta com gráficos/cards existentes (primeiro reservatório como padrão)
        "niveis_meta": reservatorios_out[0]["niveis_meta"],
        "matriz_curvas": reservatorios_out[0]["matriz_curvas"],
        "volumes_historicos": reservatorios_out[0]["volumes_historicos"],
    }


def _referencia_sem_curvas_multi(d, criterio_entrega="gradual"):
    sem_curvas = np.full((d["n_res"], d["n_curvas"], 12), -1.0)
    soma_fatores = float(np.sum(d["fatores_t"]))
    (
        falhas_sys, entregue_sys, deficit_sys, _, def_quad_sys,
        _, _, _, _, vol_min_res, _, detalhes,
    ) = _simular_multi_core(
        sem_curvas, d["aflu_hm3"], d["evap_m"], d["cap_hm3"], d["vol_ini_hm3"], d["vol_min_hm3"],
        d["dem_nom_m3s"], d["gatilho_pct"], d["cav_vol"], d["cav_area"], d["cav_lens"],
        d["frac_ret"], d["frac_ret"], d["frac_sys_alvo"], d["modo_int"], d["vazao_conj_m3s"],
        d["atend_transf"], d["divisao_parcial"], d["meses_arr"], d["fatores_t"], True,
    )
    ind_sistema = indicadores_sistema(_saidas_de_detalhes_multi(d, detalhes), d["modo_rotulo"])
    n_meses = d["n_meses"]
    demanda_normal_total = float(d["dem_norm_sys_m3s"] * soma_fatores)
    vmin_pct = min(
        100.0 * float(vol_min_res[r]) / float(d["cap_hm3"][r])
        for r in range(d["n_res"]) if d["cap_hm3"][r] > 0
    )
    return {
        "meses_falha": int(falhas_sys),
        "meses_falha_qualquer_unidade": ind_sistema["meses_falha_qualquer_unidade"],
        "meses_falha_simultanea": ind_sistema["meses_falha_simultanea"],
        "falhas_sistemicas": ind_sistema["falhas_sistemicas"],
        "meses_avaliaveis_sistema": ind_sistema["meses_avaliaveis_sistema"],
        "indicador_falha_otimizado": "meses_falha_qualquer_unidade",
        "garantia_percent": round(100.0 * (1.0 - falhas_sys / n_meses), 3),
        "entregue_hm3": round(float(entregue_sys), 4),
        "entregue_percent": round(100.0 * entregue_sys / demanda_normal_total, 3) if demanda_normal_total > 0 else 0.0,
        "vazao_media_lps": round(1000.0 * entregue_sys / soma_fatores, 2) if soma_fatores > 0 else 0.0,
        "deficit_hm3": round(float(deficit_sys), 4),
        "volume_minimo_percent": round(float(vmin_pct), 2),
        "deficit_quadratico_percent": round(100.0 * float(np.sqrt(def_quad_sys / n_meses)), 4),
        "objetivo_entrega": float(def_quad_sys) if criterio_entrega == "gradual" else -float(entregue_sys),
    }


def _simular_pso_multi_generator(payload: SimularMultiPayload):
    try:
        if len(payload.garantia_req) != payload.quantidade_faixas:
            raise ValueError(f"Informe exatamente {payload.quantidade_faixas} garantias requeridas.")
        d = preparar_dados_multi(payload)
        n_vars = d["n_res"] * d["n_curvas"]
        gar_padrao = np.asarray(payload.garantia_req, dtype=np.float64)
        gar_req_res = np.zeros((d["n_res"], d["n_estados"]), dtype=np.float64)
        for r, item in enumerate(payload.reservatorios):
            gr = gar_padrao if item.garantia_req is None else np.asarray(item.garantia_req, dtype=np.float64)
            if len(gr) != d["n_estados"]:
                raise ValueError(f"O reservatório '{item.nome}' deve informar {d['n_estados']} garantias requeridas.")
            gar_req_res[r] = gr

        bounds = (np.ones(n_vars) * (d["nivel_min"] * 10.0), np.ones(n_vars) * (d["nivel_max"] * 10.0))
        larg_min = float(payload.largura_minima)
        if payload.seed is not None:
            np.random.seed(payload.seed)
        optimizer = ps.single.GlobalBestPSO(
            n_particles=200,
            dimensions=n_vars,
            options={"c1": 0.5, "c2": 0.3, "w": 0.9},
            bounds=bounds,
        )

        def objetivo(x_matrix):
            return _avaliar_lote_pso_multi(
                np.ascontiguousarray(x_matrix, dtype=np.float64),
                d["n_res"], d["n_curvas"],
                d["aflu_hm3"], d["evap_m"], d["cap_hm3"], d["vol_ini_hm3"], d["vol_min_hm3"],
                d["dem_nom_m3s"], d["dem_curva_12_hm3"], d["gatilho_pct"],
                d["cav_vol"], d["cav_area"], d["cav_lens"],
                d["frac_ret_otim"], d["frac_sys_alvo"], gar_req_res,
                d["aflu_prob"], d["evap_ano"], d["ninicio"],
                d["modo_int"], d["vazao_conj_m3s"], d["atend_transf"], d["divisao_parcial"],
                d["meses_arr"], d["fatores_t"], larg_min,
            )

        passos_por_bloco = 5
        total_blocos = max(1, payload.iters // passos_por_bloco)
        resto = payload.iters % passos_por_bloco
        best_cost, best_pos = float("inf"), None

        for bloco in range(1, total_blocos + 1):
            cost, pos = optimizer.optimize(objetivo, iters=passos_por_bloco, verbose=False)
            best_cost, best_pos = cost, pos
            yield f"data: {json.dumps({'status': 'progresso', 'cenario_id': payload.cenario_id, 'iteracao': bloco * passos_por_bloco, 'total_iteracoes': payload.iters})}\n\n"

        if resto > 0:
            cost, pos = optimizer.optimize(objetivo, iters=resto, verbose=False)
            best_cost, best_pos = cost, pos
            yield f"data: {json.dumps({'status': 'progresso', 'cenario_id': payload.cenario_id, 'iteracao': payload.iters, 'total_iteracoes': payload.iters})}\n\n"

        resumo = _montar_resumo_multi(d, best_pos, escala=0.1, ordenar_por_res=True, incluir_simulacao=True, garantia_req_res=gar_req_res)
        referencia = _referencia_sem_curvas_multi(d)
        resultado = {
            "status": "sucesso",
            "multi": True,
            "metodo": "pso",
            "modo": d["modo_rotulo"],
            "vazao_conjunta_m3s": d["vazao_conj_m3s"],
            "atendimento_transferencia": d["atend_transf_pct"],
            "divisao_parcial_paralelo": d["divisao_parcial"],
            "cenario_id": payload.cenario_id,
            "custo_final": float(best_cost),
            "quantidade_faixas": d["n_estados"],
            "mes_inicio": d["mes_inicio"],
            "ano_inicio": d["ano_inicio"],
            "mes_fim": d["mes_fim"],
            "ano_fim": d["ano_fim"],
            "calendario_meses": d["calendario_meses"],
            "perfil_curva_dias_mes": d["perfil_curva_dias_mes"],
            "capacidade_hm3": float(d["cap_hm3"][0]),
            "referencia_sem_racionamento": referencia,
            **resumo,
        }
        yield f"data: {json.dumps(resultado)}\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'status': 'erro', 'cenario_id': payload.cenario_id, 'mensagem': str(e)})}\n\n"


class ProblemaMultiNiveisMeta(Problem):
    def __init__(self, dados, largura_minima, criterio_entrega):
        self.d = dados
        self.largura_minima = float(largura_minima)
        self.criterio_entrega = criterio_entrega
        n_var = dados["n_res"] * dados["n_curvas"]
        super().__init__(n_var=n_var, n_obj=2, n_ieq_constr=3, xl=dados["nivel_min"], xu=dados["nivel_max"])

    def _evaluate(self, X, out, *args, **kwargs):
        d = self.d
        F, G = _avaliar_populacao_pareto_multi(
            np.ascontiguousarray(X, dtype=np.float64),
            d["n_res"], d["n_curvas"],
            d["aflu_hm3"], d["evap_m"], d["cap_hm3"], d["vol_ini_hm3"], d["vol_min_hm3"],
            d["dem_nom_m3s"], d["dem_curva_12_hm3"], d["gatilho_pct"],
            d["cav_vol"], d["cav_area"], d["cav_lens"], d["frac_ret"], d["frac_sys_alvo"],
            d["aflu_prob"], d["evap_ano"], d["ninicio"],
            d["modo_int"], d["vazao_conj_m3s"], d["atend_transf"], d["divisao_parcial"],
            d["meses_arr"], d["fatores_t"], self.largura_minima, self.criterio_entrega == "gradual",
        )
        out["F"] = F
        out["G"] = G


def _pareto_multi_generator(payload: ParetoMultiPayload):
    try:
        d = preparar_dados_multi(payload)
        problema = ProblemaMultiNiveisMeta(d, payload.largura_minima, payload.criterio_entrega)
        algoritmo = NSGA2(
            pop_size=payload.populacao,
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(eta=20),
            eliminate_duplicates=True,
        )
        algoritmo.setup(problema, termination=get_termination("n_gen", payload.geracoes), seed=payload.seed, verbose=False)
        while algoritmo.has_next():
            algoritmo.next()
            gen = algoritmo.n_gen
            if gen % 5 == 0 or not algoritmo.has_next():
                yield f"data: {json.dumps({'status': 'progresso', 'cenario_id': payload.cenario_id, 'iteracao': min(gen, payload.geracoes), 'total_iteracoes': payload.geracoes})}\n\n"

        viaveis = [ind for ind in algoritmo.opt if ind.CV is None or float(np.max(ind.CV)) <= 0]
        vistos, solucoes = set(), []
        for ind in viaveis:
            s = _montar_resumo_multi(
                d, ind.X, escala=1.0, ordenar_por_res=True,
                incluir_simulacao=False, criterio_entrega=payload.criterio_entrega,
            )
            chave = (s["meses_falha"], round(s["objetivo_entrega"], 6))
            if chave in vistos:
                continue
            vistos.add(chave)
            solucoes.append(s)
        solucoes.sort(key=lambda s: (-s["objetivo_entrega"], s["meses_falha"]))
        referencia = _referencia_sem_curvas_multi(d, criterio_entrega=payload.criterio_entrega)

        resultado = {
            "status": "sucesso",
            "multi": True,
            "metodo": "nsga2",
            "modo": d["modo_rotulo"],
            "vazao_conjunta_m3s": d["vazao_conj_m3s"],
            "atendimento_transferencia": d["atend_transf_pct"],
            "divisao_parcial_paralelo": d["divisao_parcial"],
            "cenario_id": payload.cenario_id,
            "quantidade_faixas": d["n_estados"],
            "faixas_nomes": d["nomes_niveis"],
            "mes_inicio": d["mes_inicio"],
            "ano_inicio": d["ano_inicio"],
            "mes_fim": d["mes_fim"],
            "ano_fim": d["ano_fim"],
            "calendario_meses": d["calendario_meses"],
            "perfil_curva_dias_mes": d["perfil_curva_dias_mes"],
            "capacidade_hm3": float(d["cap_hm3"][0]),
            "parametros": {
                "populacao": payload.populacao,
                "geracoes": payload.geracoes,
                "seed": payload.seed,
                "largura_minima": payload.largura_minima,
                "criterio_entrega": payload.criterio_entrega,
                "calendario_meses": d["calendario_meses"],
                "perfil_curva_dias_mes": d["perfil_curva_dias_mes"],
            },
            "calendario_meses": d["calendario_meses"],
            "perfil_curva_dias_mes": d["perfil_curva_dias_mes"],
            "referencia_sem_racionamento": referencia,
            "destaques": escolher_destaques(solucoes),
            "solucoes": solucoes,
        }
        yield f"data: {json.dumps(resultado)}\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'status': 'erro', 'cenario_id': payload.cenario_id, 'mensagem': str(e)})}\n\n"


@router.post("/simular")
def simular_multi_endpoint(payload: SimularMultiPayload):
    return StreamingResponse(_simular_pso_multi_generator(payload), media_type="text/event-stream")


@router.post("/pareto")
def pareto_multi_endpoint(payload: ParetoMultiPayload):
    return StreamingResponse(_pareto_multi_generator(payload), media_type="text/event-stream")
