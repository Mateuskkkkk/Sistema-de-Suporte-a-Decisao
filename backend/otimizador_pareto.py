"""Otimização multiobjetivo dos níveis meta (NSGA-II).

Enquanto o otimizador por PSO procura curvas que atinjam garantias exigidas em
cada nível, este módulo explora o compromisso entre dois objetivos:

* segurança: minimizar o número de meses com falha, isto é, meses em que a
  retirada do nível vigente não pôde ser atendida integralmente;
* água entregue: maximizar o volume efetivamente retirado ao longo da série.
  Há dois critérios. No "gradual" (padrão) minimiza-se a soma dos quadrados dos
  déficits mensais em relação à demanda Normal: cortes pequenos e frequentes
  pesam menos que cortes raros e profundos, o que favorece o racionamento
  escalonado (hedging) e afasta as curvas umas das outras. No "total" maximiza-se
  o volume entregue; para esse critério a política ótima é manter o atendimento
  pleno até o limite e cortar de uma vez, e os níveis intermediários ficam estreitos.

Curvas altas antecipam o racionamento e reduzem as falhas, mas entregam menos
água; curvas baixas fazem o contrário. O resultado é a fronteira de Pareto: o
conjunto de curvas em que não é possível melhorar um objetivo sem piorar o
outro. As curvas usam a mesma parametrização do PSO (um nível meta por estado
restritivo, convertido em curvas mensais por ``calculo_volume_meta_fast``).
"""
import json
import sys
from typing import List, Literal, Optional

import numpy as np
from fastapi import APIRouter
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
    calculo_volume_meta_fast,
    carregar_dados_fisicos_com_datas,
    dinamica_mensal_fast,
    engine_simulacao_temporal,
    engine_simulacao_temporal_cal,
    nomes_faixas,
    simular_serie_historica_detalhada_cal,
    simular_serie_historica_detalhada_fast,
    simular_serie_historica_fast,
)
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

router = APIRouter(prefix="/api/otimizador", tags=["otimizador"])

HM3_POR_M3S = 2.592
NIVEL_MIN, NIVEL_MAX = 0.10, 0.90  # posição dos níveis meta, como no PSO
FOLGA_ENTRE_NIVEIS = 0.02
VOLUME_META_MIN = 0.05


class ParetoPayload(BaseModel):
    cenario_id: str = "padrao"
    reservatorio: str
    durb_m3s: float
    dsupl_m3s: float = 0.0
    prob: float = 0.25
    ninicio: int = 1
    mes_inicio: int = 1
    ano_inicio: int = 1911
    mes_fim: int = 12
    ano_fim: int = 2021
    frac_durb: List[float]
    frac_dsup: List[float]
    quantidade_faixas: int = 4
    faixas_nomes: Optional[List[str]] = None
    # distância mínima entre curvas vizinhas, em fração da capacidade, em todos os meses;
    # sem ela o NSGA-II tende a espremer os níveis intermediários (ir direto do Normal ao mais severo)
    largura_minima: float = Field(0.05, ge=0.0, le=0.25)
    nivel_min: float = Field(NIVEL_MIN, ge=0.05, le=0.85)
    nivel_max: float = Field(NIVEL_MAX, ge=0.15, le=0.98)
    criterio_entrega: Literal["gradual", "total"] = "gradual"
    populacao: int = Field(80, ge=20, le=400)
    geracoes: int = Field(60, ge=5, le=500)
    seed: Optional[int] = 1
    limite_colapso_deficit_percent: Optional[float] = Field(None, ge=0.0, le=100.0)
    volume_minimo_hm3: float = Field(0.0, ge=0.0)
    volume_minimo_percent: Optional[float] = Field(None, ge=0.0, le=100.0)
    calendario_meses: str = "padrao_30"


@njit(cache=CACHE_NUMBA)
def avaliar_operacao(nmetas, aflu_hm3, evap_serie_m, ret_vec_hm3, cap_hm3, cav_vol, cav_area, mes_inicio, vol_min=0.0):
    """Simula a série com as curvas e devolve os indicadores dos dois objetivos.

    Retorna (meses com falha, volume entregue, déficit, meses com racionamento,
    volume mínimo, soma dos quadrados dos déficits relativos à demanda Normal).
    A regra de estado é a mesma do PSO e da simulação detalhada.
    """
    num_meses = len(aflu_hm3)
    num_estados = len(ret_vec_hm3)
    vol = cap_hm3 * 0.5
    inv_cap = 1.0 / cap_hm3
    ret_normal = ret_vec_hm3[0]
    inv_ret_normal = 1.0 / ret_normal if ret_normal > 0.0 else 0.0
    falhas = 0
    entregue = 0.0
    deficit = 0.0
    racionamento = 0
    vol_min_obs = vol
    deficit_quad = 0.0
    for i in range(num_meses):
        idx_mes = (mes_inicio - 1 + i) % 12
        idx = _indice_estado(nmetas, idx_mes, vol * inv_cap, num_estados)
        solicitada = ret_vec_hm3[idx]
        if solicitada < ret_normal - 1e-12:
            racionamento += 1
        vol, efetiva, _, _ = dinamica_mensal_fast(vol, aflu_hm3[i], evap_serie_m[i], solicitada, vol_min, cap_hm3, cav_vol, cav_area)
        entregue += efetiva
        if ret_normal > 0.0:
            dif = ret_normal - efetiva
            if dif > 0.0:
                rel = dif * inv_ret_normal
                deficit_quad += rel * rel
        if solicitada > 1e-12 and efetiva + 1e-9 < solicitada:
            falhas += 1
            deficit += solicitada - efetiva
        if vol < vol_min_obs:
            vol_min_obs = vol
    return falhas, entregue, deficit, racionamento, vol_min_obs, deficit_quad


@njit(parallel=True, cache=CACHE_NUMBA)
def _avaliar_populacao_pareto(
    X, aflu_hm3, evap_m, ret_vec_hm3, cap_hm3, cav_vol, cav_area,
    aflu_prob, evap_ano, dem_total_hm3, ninicio, mes_inicio, largura_minima, modo_gradual, vol_min=0.0
):
    n_pop = X.shape[0]
    n_var = X.shape[1]
    F = np.empty((n_pop, 2))
    G = np.empty((n_pop, 3))
    for i in prange(n_pop):
        niveis = np.sort(X[i])
        nmetas = calculo_volume_meta_fast(
            niveis, aflu_prob, evap_ano, dem_total_hm3, cap_hm3, cav_vol, cav_area, ninicio, vol_min
        )
        folga = 1.0
        if n_var > 1:
            folga = niveis[1] - niveis[0]
            for j in range(1, n_var - 1):
                df = niveis[j + 1] - niveis[j]
                if df < folga:
                    folga = df
        min_meta = nmetas[0, 0]
        for r in range(n_var):
            for c in range(12):
                if nmetas[r, c] < min_meta:
                    min_meta = nmetas[r, c]
        larg = 1.0
        if n_var >= 2:
            larg = 1e9
            for c in range(12):
                # ordena os poucos valores da coluna (2 ou 3 curvas)
                col = np.sort(nmetas[:, c])
                for r in range(n_var - 1):
                    dc = col[r + 1] - col[r]
                    if dc < larg:
                        larg = dc
        G[i, 0] = FOLGA_ENTRE_NIVEIS - folga
        G[i, 1] = VOLUME_META_MIN - min_meta
        G[i, 2] = largura_minima - larg
        falhas, entregue, _, _, _, deficit_quad = avaliar_operacao(
            nmetas, aflu_hm3, evap_m, ret_vec_hm3, cap_hm3, cav_vol, cav_area, mes_inicio, vol_min
        )
        F[i, 0] = falhas
        F[i, 1] = deficit_quad if modo_gradual else -entregue
    return F, G


def largura_minima_curvas(nmetas):
    """Menor distância, em fração da capacidade, entre duas curvas vizinhas em qualquer mês."""
    if len(nmetas) < 2:
        return 1.0
    return float(np.min(np.diff(np.sort(nmetas, axis=0), axis=0)))


def objetivo_entrega(d, entregue, deficit_quad):
    """Valor do segundo objetivo (menor é melhor) conforme o critério escolhido."""
    return float(deficit_quad) if d["criterio_entrega"] == "gradual" else -float(entregue)


@njit(cache=CACHE_NUMBA)
def avaliar_operacao_cal(nmetas, aflu_hm3, evap_serie_m, ret_vec_m3s, cap_hm3, cav_vol, cav_area, mes_inicio, fatores_t, vol_min=0.0):
    """Versão com fatores mensais variáveis (hm³ por m³/s) para calendário civil."""
    num_meses = len(aflu_hm3)
    num_estados = len(ret_vec_m3s)
    vol = cap_hm3 * 0.5
    inv_cap = 1.0 / cap_hm3
    ret_normal_m3s = ret_vec_m3s[0]
    falhas = 0
    entregue = 0.0
    deficit = 0.0
    racionamento = 0
    vol_min_obs = vol
    deficit_quad = 0.0
    for i in range(num_meses):
        fator_i = fatores_t[i]
        idx_mes = (mes_inicio - 1 + i) % 12
        idx = _indice_estado(nmetas, idx_mes, vol * inv_cap, num_estados)
        solicitada = ret_vec_m3s[idx] * fator_i
        ret_normal_hm3 = ret_normal_m3s * fator_i
        if solicitada < ret_normal_hm3 - 1e-12:
            racionamento += 1
        vol, efetiva, _, _ = dinamica_mensal_fast(vol, aflu_hm3[i], evap_serie_m[i], solicitada, vol_min, cap_hm3, cav_vol, cav_area)
        entregue += efetiva
        if ret_normal_hm3 > 0.0:
            dif = ret_normal_hm3 - efetiva
            if dif > 0.0:
                rel = dif / ret_normal_hm3
                deficit_quad += rel * rel
        if solicitada > 1e-12 and efetiva + 1e-9 < solicitada:
            falhas += 1
            deficit += solicitada - efetiva
        if vol < vol_min_obs:
            vol_min_obs = vol
    return falhas, entregue, deficit, racionamento, vol_min_obs, deficit_quad


@njit(parallel=True, cache=CACHE_NUMBA)
def _avaliar_populacao_pareto_cal(
    X, aflu_hm3, evap_m, ret_vec_m3s, cap_hm3, cav_vol, cav_area,
    aflu_prob, evap_ano, dem_12_hm3, ninicio, mes_inicio, largura_minima, modo_gradual, fatores_t, vol_min=0.0
):
    n_pop = X.shape[0]
    n_var = X.shape[1]
    F = np.empty((n_pop, 2))
    G = np.empty((n_pop, 3))
    for i in prange(n_pop):
        niveis = np.sort(X[i])
        nmetas = calculo_volume_meta_cal_fast(
            niveis, aflu_prob, evap_ano, dem_12_hm3, cap_hm3, cav_vol, cav_area, ninicio, vol_min
        )
        folga = 1.0
        if n_var > 1:
            folga = niveis[1] - niveis[0]
            for j in range(1, n_var - 1):
                df = niveis[j + 1] - niveis[j]
                if df < folga:
                    folga = df
        min_meta = nmetas[0, 0]
        for r in range(n_var):
            for c in range(12):
                if nmetas[r, c] < min_meta:
                    min_meta = nmetas[r, c]
        larg = 1.0
        if n_var >= 2:
            larg = 1e9
            for c in range(12):
                col = np.sort(nmetas[:, c])
                for r in range(n_var - 1):
                    dc = col[r + 1] - col[r]
                    if dc < larg:
                        larg = dc
        G[i, 0] = FOLGA_ENTRE_NIVEIS - folga
        G[i, 1] = VOLUME_META_MIN - min_meta
        G[i, 2] = largura_minima - larg
        falhas, entregue, _, _, _, deficit_quad = avaliar_operacao_cal(
            nmetas, aflu_hm3, evap_m, ret_vec_m3s, cap_hm3, cav_vol, cav_area, mes_inicio, fatores_t, vol_min
        )
        F[i, 0] = falhas
        F[i, 1] = deficit_quad if modo_gradual else -entregue
    return F, G


class ProblemaNiveisMeta(Problem):
    """Variáveis: um nível meta por estado restritivo (ordenados dentro da avaliação)."""

    def __init__(self, dados):
        self.d = dados
        n_var = len(dados["ret_vec_hm3"]) - 1
        super().__init__(n_var=n_var, n_obj=2, n_ieq_constr=3, xl=dados["nivel_min"], xu=dados["nivel_max"])

    def curvas(self, x):
        d = self.d
        niveis = np.sort(np.asarray(x, dtype=float))
        if d["calendario_meses"] == "padrao_30":
            nmetas = calculo_volume_meta_fast(niveis, d["aflu_prob"], d["evap_ano"], d["dem_total_hm3"], d["cap_hm3"],
                                              d["cav_vol"], d["cav_area"], d["ninicio"], d.get("vol_min", 0.0))
        else:
            nmetas = calculo_volume_meta_cal_fast(niveis, d["aflu_prob"], d["evap_ano"], d["dem_12_hm3"], d["cap_hm3"],
                                                  d["cav_vol"], d["cav_area"], d["ninicio"], d.get("vol_min", 0.0))
        return niveis, nmetas

    def _evaluate(self, X, out, *args, **kwargs):
        d = self.d
        if d["calendario_meses"] == "padrao_30":
            F, G = _avaliar_populacao_pareto(
                np.ascontiguousarray(X, dtype=np.float64),
                d["aflu_hm3"], d["evap_m"], d["ret_vec_hm3"], d["cap_hm3"],
                d["cav_vol"], d["cav_area"], d["aflu_prob"], d["evap_ano"],
                d["dem_total_hm3"], d["ninicio"], d["mes_inicio"],
                d["largura_minima"], d["criterio_entrega"] == "gradual",
                d.get("vol_min", 0.0),
            )
        else:
            F, G = _avaliar_populacao_pareto_cal(
                np.ascontiguousarray(X, dtype=np.float64),
                d["aflu_hm3"], d["evap_m"], d["ret_vec_m3s"], d["cap_hm3"],
                d["cav_vol"], d["cav_area"], d["aflu_prob"], d["evap_ano"],
                d["dem_12_hm3"], d["ninicio"], d["mes_inicio"],
                d["largura_minima"], d["criterio_entrega"] == "gradual",
                d["fatores_t"], d.get("vol_min", 0.0),
            )
        out["F"] = F
        out["G"] = G


def preparar_dados(payload: ParetoPayload):
    calendario_norm = normalizar_calendario_meses(payload.calendario_meses)
    if not 2 <= int(payload.quantidade_faixas) <= 4:
        raise ValueError("A quantidade de níveis deve estar entre 2 e 4.")
    if len(payload.frac_durb) != payload.quantidade_faixas or len(payload.frac_dsup) != payload.quantidade_faixas:
        raise ValueError("Informe uma fração de retirada para cada nível.")
    if payload.durb_m3s + payload.dsupl_m3s <= 0:
        raise ValueError("Informe uma demanda maior que zero.")
    aflu, evap, cap_hm3, cav_vol, cav_area, anos_serie, meses = carregar_dados_fisicos_com_datas(
        payload.reservatorio, payload.mes_inicio, payload.ano_inicio, payload.mes_fim, payload.ano_fim)
    if payload.volume_minimo_percent is not None:
        vol_min = float(cap_hm3) * float(payload.volume_minimo_percent) / 100.0
    else:
        vol_min = float(payload.volume_minimo_hm3 or 0.0)
    if not (0.0 <= vol_min <= float(cap_hm3) * (1.0 + 1e-9) + 1e-12):
        raise ValueError("O volume mínimo operacional deve estar entre 0 e a capacidade do reservatório.")
    if vol_min > float(np.max(cav_vol)) * (1.0 + 1e-6) + 1e-12:
        raise ValueError("O volume mínimo operacional excede o limite superior da curva CAV.")
    if len(aflu) < 24:
        raise ValueError("O período escolhido precisa ter pelo menos 24 meses de vazões.")
    dias_arr, fatores_t = fatores_hm3_por_m3s(anos_serie, meses, calendario_norm)
    aflu_hm3 = aflu * fatores_t
    evap_m = evap / 1000.0
    ret_vec_m3s = (payload.durb_m3s * np.array(payload.frac_durb, dtype=float)
                   + payload.dsupl_m3s * np.array(payload.frac_dsup, dtype=float))
    ret_vec_hm3 = ret_vec_m3s * HM3_POR_M3S
    dem_nom_m3s = float(payload.durb_m3s + payload.dsupl_m3s)
    dias_perfil_12 = np.full(12, 30.0, dtype=float) if calendario_norm == "padrao_30" else DIAS_MES_CIVIL_REFERENCIA.copy()
    dem_12_base = dem_nom_m3s * (dias_perfil_12 * (SEGUNDOS_DIA / 1e6))
    aflu_prob_12, evap_ano_12 = np.zeros(12), np.zeros(12)
    for m in range(1, 13):
        sel = meses == m
        aflu_prob_12[m - 1] = np.quantile(aflu_hm3[sel], payload.prob) if np.any(sel) else 0.0
        evap_ano_12[m - 1] = evap_m[sel][0] if np.any(sel) else 0.0
    k = payload.ninicio - 1
    return {
        "aflu_hm3": aflu_hm3, "evap_m": evap_m, "cap_hm3": float(cap_hm3), "cav_vol": cav_vol, "cav_area": cav_area,
        "ret_vec_hm3": ret_vec_hm3, "ret_vec_m3s": ret_vec_m3s,
        "dem_total_hm3": dem_nom_m3s * HM3_POR_M3S,
        "dem_12_hm3": np.concatenate([dem_12_base[k:], dem_12_base[:k]]),
        "aflu_prob": np.concatenate([aflu_prob_12[k:], aflu_prob_12[:k]]),
        "evap_ano": np.concatenate([evap_ano_12[k:], evap_ano_12[:k]]),
        "ninicio": int(payload.ninicio), "mes_inicio": int(payload.mes_inicio),
        "largura_minima": float(payload.largura_minima),
        "nivel_min": float(payload.nivel_min),
        "nivel_max": float(payload.nivel_max),
        "durb_m3s": float(payload.durb_m3s),
        "dsupl_m3s": float(payload.dsupl_m3s),
        "frac_durb": np.asarray(payload.frac_durb, dtype=float),
        "frac_dsup": np.asarray(payload.frac_dsup, dtype=float),
        "criterio_entrega": payload.criterio_entrega,
        "limite_colapso_deficit_percent": payload.limite_colapso_deficit_percent,
        "vol_min": vol_min,
        "calendario_meses": calendario_norm,
        "fatores_t": fatores_t,
        "dias_arr": dias_arr,
        "perfil_curva_dias_mes": [int(v) for v in dias_perfil_12.tolist()],
    }


def descrever_solucao(problema, x, nomes):
    d = problema.d
    vol_min_cfg = float(d.get("vol_min", 0.0))
    niveis, nmetas = problema.curvas(x)
    if d["calendario_meses"] == "padrao_30":
        falhas, entregue, deficit, racionamento, vol_min, deficit_quad = avaliar_operacao(
            nmetas, d["aflu_hm3"], d["evap_m"], d["ret_vec_hm3"], d["cap_hm3"], d["cav_vol"], d["cav_area"], d["mes_inicio"], vol_min_cfg)
        garantias = engine_simulacao_temporal(nmetas, d["aflu_hm3"], d["evap_m"], d["ret_vec_hm3"], d["cap_hm3"],
                                              d["cav_vol"], d["cav_area"], d["mes_inicio"], vol_min_cfg)
        det = simular_serie_historica_detalhada_fast(
            nmetas, d["aflu_hm3"], d["evap_m"], d["ret_vec_hm3"], d["cap_hm3"], d["cav_vol"], d["cav_area"], d["mes_inicio"], vol_min_cfg
        )
    else:
        falhas, entregue, deficit, racionamento, vol_min, deficit_quad = avaliar_operacao_cal(
            nmetas, d["aflu_hm3"], d["evap_m"], d["ret_vec_m3s"], d["cap_hm3"], d["cav_vol"], d["cav_area"], d["mes_inicio"], d["fatores_t"], vol_min_cfg)
        garantias = engine_simulacao_temporal_cal(nmetas, d["aflu_hm3"], d["evap_m"], d["ret_vec_m3s"], d["cap_hm3"],
                                                  d["cav_vol"], d["cav_area"], d["mes_inicio"], d["fatores_t"], vol_min_cfg)
        det = simular_serie_historica_detalhada_cal(
            nmetas, d["aflu_hm3"], d["evap_m"], d["ret_vec_m3s"], d["cap_hm3"], d["cav_vol"], d["cav_area"], d["mes_inicio"], d["fatores_t"], vol_min_cfg
        )
    n = len(d["aflu_hm3"])
    fatores_arr = d["fatores_t"]
    dem_nom_m3s = float(d["durb_m3s"] + d["dsupl_m3s"])
    dem_nom_arr = np.full(n, dem_nom_m3s, dtype=float)
    dem_ap_arr = det[:, 3] / fatores_arr
    dem_at_arr = det[:, 4] / fatores_arr
    est_arr = det[:, 7].astype(int)
    falha_arr = np.where((det[:, 3] > TOLERANCIA_DEMANDA_HM3) & (det[:, 4] + TOLERANCIA_FALHA_HM3 < det[:, 3]), "Sim", "Não").astype(object)
    rac_arr = np.where(dem_nom_arr > 0, np.maximum(0.0, (1.0 - dem_ap_arr / np.where(dem_nom_arr > 0, dem_nom_arr, 1.0)) * 100.0), 0.0)
    ind = indicadores_desempenho({
        "falha": falha_arr,
        "demanda_solicitada": dem_nom_arr,
        "demanda_aplicada": dem_ap_arr,
        "demanda_atendida": dem_at_arr,
        "racionamento": rac_arr,
        "fator_hm3_m3s": fatores_arr,
        "escopo_demanda": "agregada",
    }, limite_colapso_deficit_percent=d.get("limite_colapso_deficit_percent"))
    ind_por_uso = {}
    frac_at_arr = np.where(dem_ap_arr > 0, np.minimum(1.0, dem_at_arr / np.where(dem_ap_arr > 0, dem_ap_arr, 1.0)), 1.0)
    for uso_nome, d_uso, f_uso in [
        ("demanda_urbana", float(d["durb_m3s"]), d["frac_durb"]),
        ("demanda_suplementar", float(d["dsupl_m3s"]), d["frac_dsup"]),
    ]:
        if d_uso > 0.0:
            m_u = calcular_metricas_demanda(
                np.full(n, d_uso, dtype=float), d_uso * f_uso[est_arr], d_uso * f_uso[est_arr] * frac_at_arr,
                fatores_arr, escopo_demanda=uso_nome,
                limite_colapso_deficit_percent=d.get("limite_colapso_deficit_percent"),
            )
            m_u["rateio_escassez"] = "proporcional_a_demanda_autorizada_do_estado"
            ind_por_uso[uso_nome] = m_u

    soma_fatores = float(np.sum(fatores_arr))
    demanda_normal = float(d["ret_vec_m3s"][0] * soma_fatores)
    return {
        "niveis_meta": niveis[::-1].tolist(),
        "matriz_curvas": nmetas[::-1].tolist(),
        "faixas_nomes": nomes,
        "meses_falha": int(falhas),
        "garantia_percent": round(100.0 * (1 - falhas / n), 3),
        "entregue_hm3": round(float(entregue), 4),
        "entregue_percent": round(100.0 * entregue / demanda_normal, 3) if demanda_normal > 0 else 0.0,
        "vazao_media_lps": round(1000.0 * entregue / soma_fatores, 2) if soma_fatores > 0 else 0.0,
        "deficit_hm3": round(float(deficit), 4),
        "deficit_planejado_hm3": ind["deficit_planejado_hm3"],
        "deficit_nao_planejado_hm3": ind["deficit_nao_planejado_hm3"],
        "deficit_total_hm3": ind["deficit_total_hm3"],
        "indicadores": ind,
        "indicadores_por_uso": ind_por_uso,
        "meses_racionamento": int(racionamento),
        "volume_minimo_percent": round(100.0 * vol_min / d["cap_hm3"], 2),
        # raiz da média dos déficits relativos ao quadrado: o critério "gradual" em % da demanda
        "deficit_quadratico_percent": round(100.0 * np.sqrt(deficit_quad / n), 4),
        "objetivo_entrega": objetivo_entrega(d, entregue, deficit_quad),
        "garantias_obtidas": [float(g) for g in garantias],
        # volume ao fim de cada mês, para o gráfico da série histórica da solução escolhida
        "volumes_historicos": np.round(det[:, 6], 3).tolist(),
    }


def escolher_destaques(solucoes):
    """Índices das soluções de segurança total, máxima entrega e equilíbrio (joelho)."""
    if not solucoes:
        return {}
    sem_falha = [i for i, s in enumerate(solucoes) if s["meses_falha"] == 0]
    seg = min(sem_falha, key=lambda i: solucoes[i]["objetivo_entrega"]) if sem_falha else None
    maxi = min(range(len(solucoes)), key=lambda i: (solucoes[i]["objetivo_entrega"], solucoes[i]["meses_falha"]))
    f = np.array([[s["meses_falha"], s["objetivo_entrega"]] for s in solucoes], dtype=float)
    faixa = np.where(np.ptp(f, axis=0) > 0, np.ptp(f, axis=0), 1.0)
    norm = (f - f.min(axis=0)) / faixa
    equilibrio = int(np.argmin(np.hypot(norm[:, 0], norm[:, 1])))
    return {"seguranca_total": seg, "maxima_entrega": maxi, "equilibrio": equilibrio}


def pareto_generator(payload: ParetoPayload):
    try:
        nomes = nomes_faixas(payload.quantidade_faixas, payload.faixas_nomes)
        problema = ProblemaNiveisMeta(preparar_dados(payload))
        algoritmo = NSGA2(pop_size=payload.populacao, crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20),
                          eliminate_duplicates=True)
        algoritmo.setup(problema, termination=get_termination("n_gen", payload.geracoes), seed=payload.seed, verbose=False)
        while algoritmo.has_next():
            algoritmo.next()
            gen = algoritmo.n_gen
            if gen % 5 == 0 or not algoritmo.has_next():
                yield f"data: {json.dumps({'status': 'progresso', 'cenario_id': payload.cenario_id, 'iteracao': min(gen, payload.geracoes), 'total_iteracoes': payload.geracoes})}\n\n"

        opt = algoritmo.opt
        viaveis = [ind for ind in opt if ind.CV is None or float(np.max(ind.CV)) <= 0]
        vistos, solucoes = set(), []
        for ind in viaveis:
            s = descrever_solucao(problema, ind.X, nomes)
            chave = (s["meses_falha"], round(s["objetivo_entrega"], 6))
            if chave in vistos:
                continue
            vistos.add(chave)
            solucoes.append(s)
        solucoes.sort(key=lambda s: (-s["objetivo_entrega"], s["meses_falha"]))
        # referência: operação sem curvas-guia (estado Normal o tempo todo)
        d = problema.d
        # curvas abaixo de zero: nem o reservatório vazio entra em racionamento
        sem_curvas = np.full((len(d["ret_vec_hm3"]) - 1, 12), -1.0)
        if d["calendario_meses"] == "padrao_30":
            f_ref, e_ref, def_ref, _, vmin_ref, dq_ref = avaliar_operacao(sem_curvas, d["aflu_hm3"], d["evap_m"], d["ret_vec_hm3"],
                                                                   d["cap_hm3"], d["cav_vol"], d["cav_area"], d["mes_inicio"], d.get("vol_min", 0.0))
        else:
            f_ref, e_ref, def_ref, _, vmin_ref, dq_ref = avaliar_operacao_cal(sem_curvas, d["aflu_hm3"], d["evap_m"], d["ret_vec_m3s"],
                                                                   d["cap_hm3"], d["cav_vol"], d["cav_area"], d["mes_inicio"], d["fatores_t"], d.get("vol_min", 0.0))
        n = len(d["aflu_hm3"])
        soma_fatores = float(np.sum(d["fatores_t"]))
        referencia = {
            "meses_falha": int(f_ref),
            "garantia_percent": round(100.0 * (1 - f_ref / n), 3),
            "entregue_hm3": round(float(e_ref), 4),
            "entregue_percent": round(100.0 * e_ref / (d["ret_vec_m3s"][0] * soma_fatores), 3),
            "vazao_media_lps": round(1000.0 * e_ref / soma_fatores, 2),
            "deficit_hm3": round(float(def_ref), 4),
            "volume_minimo_percent": round(100.0 * vmin_ref / d["cap_hm3"], 2),
            "deficit_quadratico_percent": round(100.0 * np.sqrt(dq_ref / n), 4),
        }
        for i, s in enumerate(solucoes):
            s["id"] = i
        resultado = {
            "status": "sucesso",
            "metodo": "nsga2",
            "cenario_id": payload.cenario_id,
            "reservatorio": payload.reservatorio,
            "quantidade_faixas": int(payload.quantidade_faixas),
            "faixas_nomes": nomes,
            "meses": int(len(problema.d["aflu_hm3"])),
            "mes_inicio": int(payload.mes_inicio),
            "ano_inicio": int(payload.ano_inicio),
            "capacidade_hm3": problema.d["cap_hm3"],
            "calendario_meses": d["calendario_meses"],
            "perfil_curva_dias_mes": d["perfil_curva_dias_mes"],
            "volume_minimo_hm3": round(float(problema.d.get("vol_min", 0.0)), 6),
            "volume_minimo_percent_capacidade": round(100.0 * float(problema.d.get("vol_min", 0.0)) / float(problema.d["cap_hm3"]), 4) if problema.d["cap_hm3"] > 0 else 0.0,
            "demanda_normal_lps": round(1000.0 * problema.d["ret_vec_hm3"][0] / HM3_POR_M3S, 3),
            "avaliacoes": int(algoritmo.evaluator.n_eval),
            "parametros": {"populacao": payload.populacao, "geracoes": payload.geracoes, "seed": payload.seed,
                           "largura_minima": payload.largura_minima, "criterio_entrega": payload.criterio_entrega},
            "solucoes": solucoes,
            "destaques": escolher_destaques(solucoes),
            "referencia_sem_racionamento": referencia,
        }
        yield f"data: {json.dumps(resultado)}\n\n"
    except Exception as erro:  # mensagem exibida na interface
        yield f"data: {json.dumps({'status': 'erro', 'cenario_id': payload.cenario_id, 'mensagem': str(erro)})}\n\n"


@router.post("/pareto")
def pareto_endpoint(payload: ParetoPayload):
    return StreamingResponse(pareto_generator(payload), media_type="text/event-stream")
