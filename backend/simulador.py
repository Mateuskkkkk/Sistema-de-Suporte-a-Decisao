"""Motor de simulação mensal do balanço hídrico.

Este módulo não acessa o banco de dados nem a API: recebe séries e parâmetros já
preparados e devolve, para cada reservatório, os registros mensais e os
indicadores de desempenho. A conversão de vazão para volume usa o mês
convencional de 30 dias (2,592 hm³ por m³/s).
"""
import calendar
import sys
import unicodedata

import numpy as np
from numba import njit

from optimizer_engine import dinamica_mensal_fast

# O cache do Numba grava arquivos ao lado do código-fonte, o que não existe no
# executável empacotado; nele a função é compilada a cada execução.
CACHE_NUMBA = not getattr(sys, "frozen", False)

SEGUNDOS_DIA = 86_400.0
SEGUNDOS_MES_PADRAO = 2_592_000.0
HM3_POR_M3S = SEGUNDOS_MES_PADRAO / 1e6
CALENDARIOS_MESES = {"padrao_30", "civil_real"}
DIAS_MES_CIVIL_REFERENCIA = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.float64)
TOLERANCIA_FALHA_HM3 = 1e-9
TOLERANCIA_DEMANDA_HM3 = 1e-12
TOLERANCIA_COLAPSO = 1e-9


def normalizar_calendario_meses(calendario: str = "padrao_30") -> str:
    chave = str(calendario or "padrao_30").strip().lower()
    if chave not in CALENDARIOS_MESES:
        raise ValueError(
            f"Calendário mensal desconhecido: '{calendario}'. Use 'padrao_30' ou 'civil_real'."
        )
    return chave


def dias_no_mes(ano: int, mes: int, calendario: str = "padrao_30") -> int:
    cal = normalizar_calendario_meses(calendario)
    if cal == "padrao_30":
        return 30
    return int(calendar.monthrange(int(ano), int(mes))[1])


def fatores_hm3_por_m3s(anos, meses_num, calendario: str = "padrao_30"):
    cal = normalizar_calendario_meses(calendario)
    n = len(meses_num)
    if cal == "padrao_30":
        dias = np.full(n, 30.0, dtype=np.float64)
        fatores = np.full(n, HM3_POR_M3S, dtype=np.float64)
    else:
        dias = np.fromiter(
            (calendar.monthrange(int(a), int(m))[1] for a, m in zip(anos, meses_num)),
            dtype=np.float64,
            count=n,
        )
        fatores = dias * (SEGUNDOS_DIA / 1e6)
    return dias, fatores


def extrair_anos_meses_serie(serie):
    datas = serie.get("datas", [])
    if "anos" in serie:
        anos = np.asarray(serie["anos"], dtype=np.int32)
    else:
        anos_list = []
        for d in datas:
            s = str(d).strip()
            if "-" in s:
                anos_list.append(int(s.split("-", 1)[0]))
            elif "/" in s:
                anos_list.append(int(s.split("/", 1)[1]))
            else:
                raise ValueError(f"Formato de data não reconhecido: '{d}'.")
        anos = np.asarray(anos_list, dtype=np.int32)

    if "meses_num" in serie:
        meses_num = np.asarray(serie["meses_num"], dtype=np.int32)
    else:
        meses_list = []
        for d in datas:
            s = str(d).strip()
            if "-" in s:
                meses_list.append(int(s.split("-", 1)[1][:2]))
            elif "/" in s:
                m_txt = s.split("/", 1)[0].strip().upper()
                meses_list.append(ORDEM_MESES[m_txt])
            else:
                raise ValueError(f"Formato de data não reconhecido: '{d}'.")
        meses_num = np.asarray(meses_list, dtype=np.int32)
    return anos, meses_num


def houve_falha_volumetrica(
    entregue_hm3: float,
    autorizada_hm3: float,
    tol_falha: float = TOLERANCIA_FALHA_HM3,
    tol_dem: float = TOLERANCIA_DEMANDA_HM3,
) -> bool:
    """Falha no cumprimento da regra em base volumétrica (hm³)."""
    if autorizada_hm3 <= tol_dem:
        return False
    return (entregue_hm3 + tol_falha) < autorizada_hm3

MESES = ("JAN", "FEV", "MAR", "ABR", "MAI", "JUN", "JUL", "AGO", "SET", "OUT", "NOV", "DEZ")
ORDEM_MESES = {mes: i + 1 for i, mes in enumerate(MESES)}

# ---------------------------------------------------------------------------
# Configuração específica do hidrossistema Fogareiro–Quixeramobim (PGPS, cenário 1)
# ---------------------------------------------------------------------------
FOGAREIRO_QUIXERAMOBIM_CENARIO_1_ID = "pgps_fogareiro_quixeramobim_cenario_1"
FOGAREIRO_QUIXERAMOBIM_CENARIO_1 = {
    "id": FOGAREIRO_QUIXERAMOBIM_CENARIO_1_ID,
    "controlador_cod": "119",
    "receptor_cod": "16",
    "gatilho_receptor_percent": 30.0,
    "limites_percent": {
        "Alerta": [49.152542, 46.610169, 45.762712, 50.000000, 67.796610, 66.101695, 64.406780, 62.711864, 60.169492, 57.627119, 54.237288, 51.694915],
        "Seca": [39.830508, 38.135593, 37.288136, 41.525424, 57.627119, 55.084746, 53.389831, 51.694915, 50.000000, 47.457627, 44.915254, 42.372881],
        "Seca Severa": [27.966102, 26.271186, 25.423729, 30.508475, 41.525424, 39.830508, 38.135593, 37.288136, 35.593220, 33.898305, 31.355932, 29.661017],
    },
    # Retiradas locais. A Tabela 5.3 do PGPS soma a retirada do Fogareiro com a
    # transferência: 272 + 500 = 772 L/s no estado Normal, por exemplo.
    "demandas_lps": {
        "119": {"Normal": 272.0, "Alerta": 220.0, "Seca": 139.6, "Seca Severa": 6.0},
        "16": {"Normal": 342.0, "Alerta": 301.8, "Seca": 213.3, "Seca Severa": 70.5},
    },
    "transferencias_lps": {
        "Normal": 500.0,
        "Alerta": 400.0,
        "Seca": 300.0,
        "Seca Severa": 85.0,
    },
}


def faixas_fogareiro_quixeramobim_percentuais():
    demandas = FOGAREIRO_QUIXERAMOBIM_CENARIO_1["demandas_lps"]["119"]
    normal = demandas["Normal"]
    faixas = []
    for nome in ("Seca Severa", "Seca", "Alerta"):
        linha = {
            "Faixa": nome,
            "Racionamento": round((1.0 - demandas[nome] / normal) * 100.0, 2),
        }
        linha.update({
            mes: round(valor, 2)
            for mes, valor in zip(MESES, FOGAREIRO_QUIXERAMOBIM_CENARIO_1["limites_percent"][nome])
        })
        faixas.append(linha)
    faixas.append({"Faixa": "Normal", "Racionamento": 0.0, **{mes: 100.0 for mes in MESES}})
    return faixas


def estado_fogareiro_quixeramobim(volume_hm3: float, capacidade_hm3: float, mes: int) -> str:
    limites = FOGAREIRO_QUIXERAMOBIM_CENARIO_1["limites_percent"]
    indice_mes = max(1, min(int(mes), 12)) - 1
    volume_percent = volume_hm3 / capacidade_hm3 * 100.0 if capacidade_hm3 > 0 else 0.0
    tolerancia_percent = 1e-6
    if volume_percent <= limites["Seca Severa"][indice_mes] + tolerancia_percent:
        return "Seca Severa"
    if volume_percent <= limites["Seca"][indice_mes] + tolerancia_percent:
        return "Seca"
    if volume_percent <= limites["Alerta"][indice_mes] + tolerancia_percent:
        return "Alerta"
    return "Normal"


def normalizar_modo_simulacao(modo: str) -> str:
    texto = unicodedata.normalize("NFKD", str(modo or "")).encode("ascii", "ignore").decode("ascii").lower()
    if "serie" in texto:
        return "serie"
    if "paral" in texto:
        return "paralelo"
    return "individual"


@njit(cache=CACHE_NUMBA)
def _simular_individual_sem_regras_fast(
    aflu_hm3, evap_m, vol_ini, demanda_m3s, cap_hm3, cav_vol, cav_area,
    fonte_cap_m3s, fonte_modo_id, vol_min, fatores_t
):
    """Caminho compilado para modo Individual sem regras de racionamento."""
    n = len(aflu_hm3)
    arm_ini = np.empty(n)
    arm_fin = np.empty(n)
    atend_hm3 = np.empty(n)
    ret_acude_hm3 = np.empty(n)
    fonte_hm3 = np.empty(n)
    evap_hm3_arr = np.empty(n)
    vert_hm3_arr = np.empty(n)
    falha_arr = np.zeros(n, dtype=np.int8)

    vol = vol_ini
    for t in range(n):
        fator_t = fatores_t[t]
        demanda_hm3 = demanda_m3s * fator_t
        fonte_cap_hm3 = fonte_cap_m3s * fator_t
        arm_ini[t] = vol
        alivio = 0.0
        if fonte_cap_hm3 > 0.0 and fonte_modo_id == 2:
            alivio = fonte_cap_hm3 if fonte_cap_hm3 < demanda_hm3 else demanda_hm3
        dem_acude = demanda_hm3 - alivio
        if dem_acude < 0.0:
            dem_acude = 0.0
        vol_fin, ret_acude, vert, evap = dinamica_mensal_fast(
            vol, aflu_hm3[t], evap_m[t], dem_acude, vol_min, cap_hm3, cav_vol, cav_area
        )
        extra = 0.0
        restante = fonte_cap_hm3 - alivio
        if restante > 0.0 and ret_acude < dem_acude:
            falta = dem_acude - ret_acude
            extra = restante if restante < falta else falta
        f_usada = alivio + extra
        atend = ret_acude + f_usada
        if demanda_hm3 > 1e-12 and (atend + 1e-9) < demanda_hm3:
            falha_arr[t] = 1
        arm_fin[t] = vol_fin
        atend_hm3[t] = atend
        ret_acude_hm3[t] = ret_acude
        fonte_hm3[t] = f_usada
        evap_hm3_arr[t] = evap
        vert_hm3_arr[t] = vert
        vol = vol_fin

    return arm_ini, arm_fin, atend_hm3, ret_acude_hm3, fonte_hm3, evap_hm3_arr, vert_hm3_arr, falha_arr


# ---------------------------------------------------------------------------
# Simulação
# ---------------------------------------------------------------------------
def simular_sistema_n(
    series,
    params,
    modo,
    vazao_conjunta,
    atendimento_transferencia=100.0,
    cenario_hidrossistema=None,
    divisao_parcial_paralelo=False,
    propagar_vertimento_serie=False,
    calendario_meses="padrao_30",
):
    """Simula mês a mês todos os reservatórios."""
    n_res = len(series)
    if n_res == 0:
        return []

    calendario_norm = normalizar_calendario_meses(calendario_meses)
    n_meses = len(series[0]["datas"])
    anos_ref, meses_num_ref = extrair_anos_meses_serie(series[0])
    dias_arr, fatores_t = fatores_hm3_por_m3s(anos_ref, meses_num_ref, calendario_norm)
    modo_id = normalizar_modo_simulacao(modo)
    vazao_conjunta = float(vazao_conjunta)
    atendimento_transferencia = max(0.0, min(float(atendimento_transferencia), 100.0)) / 100.0
    cenario_fq_ativo = cenario_hidrossistema == FOGAREIRO_QUIXERAMOBIM_CENARIO_1_ID and modo_id == "serie"
    indices_por_codigo = {str(param.get("cod", "")): indice for indice, param in enumerate(params)}
    indice_controlador_fq = indices_por_codigo.get(FOGAREIRO_QUIXERAMOBIM_CENARIO_1["controlador_cod"])
    indice_receptor_fq = indices_por_codigo.get(FOGAREIRO_QUIXERAMOBIM_CENARIO_1["receptor_cod"])
    if cenario_fq_ativo and (indice_controlador_fq is None or indice_receptor_fq is None):
        raise ValueError("O cenário PGPS requer os reservatórios Fogareiro e Quixeramobim.")

    for serie in series[1:]:
        if len(serie["datas"]) != n_meses or serie["datas"] != series[0]["datas"]:
            raise ValueError("As séries dos reservatórios precisam cobrir os mesmos meses.")

    saidas = []
    for _ in range(n_res):
        saidas.append({
            "armazenamento_inicial": np.zeros(n_meses, dtype=float),
            "armazenamento_final": np.zeros(n_meses, dtype=float),
            "demanda_solicitada": np.zeros(n_meses, dtype=float),
            "demanda_aplicada": np.zeros(n_meses, dtype=float),
            "demanda_atendida": np.zeros(n_meses, dtype=float),
            "retirada_total": np.zeros(n_meses, dtype=float),
            "racionamento": np.zeros(n_meses, dtype=float),
            "transferencia_recebida": np.zeros(n_meses, dtype=float),
            "transferencia_enviada": np.zeros(n_meses, dtype=float),
            "evaporacao_hm3": np.zeros(n_meses, dtype=float),
            "vertimento_hm3": np.zeros(n_meses, dtype=float),
            "vertimento_recebido_hm3": np.zeros(n_meses, dtype=float),
            "falha": np.full(n_meses, "Não", dtype=object),
            "modo_operacao": np.full(n_meses, "Normal", dtype=object),
            "responsavel_conjunta": np.zeros(n_meses, dtype=bool),
            "conjunta_solicitada": np.zeros(n_meses, dtype=float),
            "conjunta_aplicada": np.zeros(n_meses, dtype=float),
            "conjunta_atendida": np.zeros(n_meses, dtype=float),
            "fonte_complementar": np.zeros(n_meses, dtype=float),
            "dias_mes": dias_arr.copy(),
            "fator_hm3_m3s": fatores_t.copy(),
        })

    volumes_atuais = [float(p["vol_ini"]) for p in params]
    vol_mins = [float(p.get("vol_min", 0.0) or 0.0) for p in params]
    for idx_v, (p, vm) in enumerate(zip(params, vol_mins)):
        cap_v = float(p["capacidade"])
        if not (0.0 <= vm <= cap_v * (1.0 + 1e-9) + 1e-12):
            raise ValueError(f"Reservatório {idx_v + 1}: o volume mínimo operacional deve estar entre 0 e a capacidade.")
    afluencias_hm3 = [np.asarray(serie["vazoes_m3s"], dtype=float) * fatores_t for serie in series]
    evaporacoes_m = [np.asarray(serie["evaporacao_mm"], dtype=float) / 1000.0 for serie in series]

    # Caminho rápido em Numba para modo Individual quando nenhum reservatório tem regras de seca
    if modo_id == "individual" and all(not p.get("regras_secas") for p in params):
        inv_fatores = 1.0 / fatores_t
        for i in range(n_res):
            p = params[i]
            saida = saidas[i]
            dem_nom = float(p["demanda_nominal"])
            fonte_cap = max(0.0, float(p.get("fonte_complementar", 0.0) or 0.0))
            fonte_modo = str(p.get("fonte_complementar_modo", "falha") or "falha").lower()
            modo_int = 2 if fonte_modo == "sempre" else 0
            arm_ini, arm_fin, atend_hm3, ret_acude_hm3, fonte_hm3, evap_arr, vert_arr, falha_arr = (
                _simular_individual_sem_regras_fast(
                    afluencias_hm3[i], evaporacoes_m[i], float(p["vol_ini"]),
                    dem_nom, float(p["capacidade"]),
                    p["cav_vol"], p["cav_area"], fonte_cap, modo_int,
                    vol_mins[i], fatores_t,
                )
            )
            saida["armazenamento_inicial"] = arm_ini
            saida["armazenamento_final"] = arm_fin
            saida["demanda_solicitada"].fill(dem_nom)
            saida["demanda_aplicada"].fill(dem_nom)
            saida["demanda_atendida"] = atend_hm3 * inv_fatores
            saida["retirada_total"] = ret_acude_hm3 * inv_fatores
            saida["fonte_complementar"] = fonte_hm3 * inv_fatores
            saida["evaporacao_hm3"] = evap_arr
            saida["vertimento_hm3"] = vert_arr
            saida["falha"] = np.where(falha_arr == 1, "Sim", "Não").astype(object)
        return saidas

    precisa_pos_natureza = modo_id in {"paralelo", "serie"}
    propagar_ativo = bool(propagar_vertimento_serie and modo_id == "serie" and n_res > 1)
    if propagar_ativo:
        if cenario_fq_ativo:
            ordem_execucao = [indice_controlador_fq, indice_receptor_fq]
            receptor_vertimento = {indice_controlador_fq: indice_receptor_fq}
        else:
            ordem_execucao = list(range(n_res - 1, -1, -1))
            receptor_vertimento = {i: i - 1 for i in range(1, n_res)}
    else:
        ordem_execucao = list(range(n_res))
        receptor_vertimento = {}

    for t in range(n_meses):
        fator_t = float(fatores_t[t])
        inv_fator_t = 1.0 / fator_t
        estado_sistema_fq = None
        if cenario_fq_ativo:
            estado_sistema_fq = estado_fogareiro_quixeramobim(
                volumes_atuais[indice_controlador_fq],
                float(params[indice_controlador_fq]["capacidade"]),
                series[indice_controlador_fq]["meses_num"][t],
            )

        demandas_iniciais = []
        racionamentos = []
        nomes_faixas_atuais = []
        prev_volumes_pos_natureza = []

        for i in range(n_res):
            p = params[i]
            vol_ini = volumes_atuais[i]
            capacidade = float(p["capacidade"])
            pct_vol = (vol_ini / capacidade) * 100.0 if capacidade > 0 else 0.0
            mes_atual = series[i]["meses"][t]

            rac = 0.0
            nome_faixa = "Normal"
            codigo = str(p.get("cod", ""))
            demandas_cenario = FOGAREIRO_QUIXERAMOBIM_CENARIO_1["demandas_lps"].get(codigo)
            if cenario_fq_ativo and demandas_cenario:
                demanda_normal = demandas_cenario["Normal"] / 1000.0
                demanda_estado = demandas_cenario[estado_sistema_fq] / 1000.0
                rac = (1.0 - demanda_estado / demanda_normal) * 100.0
                nome_faixa = estado_sistema_fq
            else:
                demanda_normal = float(p["demanda_nominal"])

            regras = p["regras_secas"].get(mes_atual, []) if p["regras_secas"] else []
            if regras and not cenario_fq_ativo:
                nome_faixa = p.get("nome_faixa_normal", "Acima do Teto")
                for limite, rac_regra, faixa in regras:
                    if pct_vol <= limite:
                        rac = float(rac_regra)
                        nome_faixa = faixa
                        break

            demandas_iniciais.append(demanda_normal)
            racionamentos.append(rac)
            nomes_faixas_atuais.append(nome_faixa)

            if precisa_pos_natureza:
                vol_pos_natureza, _, _, _ = dinamica_mensal_fast(
                    float(vol_ini),
                    float(afluencias_hm3[i][t]),
                    float(evaporacoes_m[i][t]),
                    0.0,
                    0.0,
                    capacidade,
                    p["cav_vol"],
                    p["cav_area"],
                )
                prev_volumes_pos_natureza.append(vol_pos_natureza)
            else:
                prev_volumes_pos_natureza.append(0.0)

        demandas_finais = [0.0] * n_res
        transferencias_registradas = [0.0] * n_res
        transferencias_enviadas = [0.0] * n_res
        demandas_solicitadas_paralelo = [0.0] * n_res
        responsabilidade_especifica = [float(p["demanda_nominal"]) for p in params]
        conjunta_aplicada = [0.0] * n_res
        conjunta_bruta = [0.0] * n_res

        if modo_id == "paralelo":
            alocacao_conjunta_bruta = [0.0] * n_res
            alocacao_conjunta_bruta[0] = vazao_conjunta

            for i in range(n_res - 1):
                p = params[i]
                capacidade = float(p["capacidade"])
                vol_gatilho = capacidade * (float(p["gatilho"]) / 100.0)
                carga_para_mover_bruta = alocacao_conjunta_bruta[i]

                if carga_para_mover_bruta > 0:
                    fator_prox = 1.0 - racionamentos[i + 1] / 100.0
                    dem_esp_prox = responsabilidade_especifica[i + 1] * fator_prox
                    carga_conj_prox = carga_para_mover_bruta * fator_prox
                    demanda_total_prox_hm3 = (dem_esp_prox + carga_conj_prox) * fator_t

                    if volumes_atuais[i] < vol_gatilho:
                        disp_prox_total_hm3 = max(0.0, prev_volumes_pos_natureza[i + 1] - vol_mins[i + 1])
                        if disp_prox_total_hm3 >= demanda_total_prox_hm3:
                            alocacao_conjunta_bruta[i] = 0.0
                            alocacao_conjunta_bruta[i + 1] += carga_para_mover_bruta
                        elif divisao_parcial_paralelo and fator_prox > 0.0:
                            disp_prox_hm3 = max(0.0, disp_prox_total_hm3 - dem_esp_prox * fator_t)
                            if disp_prox_hm3 > 1e-12:
                                movida = min(carga_para_mover_bruta, (disp_prox_hm3 * inv_fator_t) / fator_prox)
                                alocacao_conjunta_bruta[i] -= movida
                                alocacao_conjunta_bruta[i + 1] += movida
                    elif divisao_parcial_paralelo and fator_prox > 0.0:
                        fator_atual = 1.0 - racionamentos[i] / 100.0
                        dem_esp_i = responsabilidade_especifica[i] * fator_atual
                        disp_i_hm3 = max(0.0, prev_volumes_pos_natureza[i] - vol_mins[i] - dem_esp_i * fator_t)
                        req_i_hm3 = carga_para_mover_bruta * fator_atual * fator_t
                        if req_i_hm3 > disp_i_hm3 + 1e-12 and fator_atual > 0.0:
                            deficit_bruto = (req_i_hm3 - disp_i_hm3) / (fator_t * fator_atual)
                            disp_prox_hm3 = max(0.0, prev_volumes_pos_natureza[i + 1] - vol_mins[i + 1] - dem_esp_prox * fator_t)
                            if disp_prox_hm3 > 1e-12:
                                movida = min(deficit_bruto, (disp_prox_hm3 * inv_fator_t) / fator_prox)
                                alocacao_conjunta_bruta[i] -= movida
                                alocacao_conjunta_bruta[i + 1] += movida

            for i in range(n_res):
                dem_esp = responsabilidade_especifica[i] * (1.0 - racionamentos[i] / 100.0)
                dem_conj = alocacao_conjunta_bruta[i] * (1.0 - racionamentos[i] / 100.0)
                demandas_finais[i] = dem_esp + dem_conj
                demandas_solicitadas_paralelo[i] = responsabilidade_especifica[i] + alocacao_conjunta_bruta[i]
                conjunta_aplicada[i] = dem_conj
                conjunta_bruta[i] = alocacao_conjunta_bruta[i]

            for i in range(1, n_res):
                if alocacao_conjunta_bruta[i] > 0:
                    transferencia = alocacao_conjunta_bruta[i] * (1.0 - racionamentos[i] / 100.0)
                    transferencias_registradas[i] = transferencia
                    transferencias_enviadas[i - 1] = transferencia

        elif modo_id == "serie":
            for i in range(n_res):
                demandas_finais[i] = demandas_iniciais[i] * (1.0 - racionamentos[i] / 100.0)

            if cenario_fq_ativo:
                idx_sender = indice_controlador_fq
                idx_receiver = indice_receptor_fq
                capacidade_receptor = float(params[idx_receiver]["capacidade"])
                gatilho_percent = FOGAREIRO_QUIXERAMOBIM_CENARIO_1["gatilho_receptor_percent"]
                vol_gatilho = capacidade_receptor * gatilho_percent / 100.0
                if prev_volumes_pos_natureza[idx_receiver] < vol_gatilho:
                    transferencia_normal = FOGAREIRO_QUIXERAMOBIM_CENARIO_1["transferencias_lps"]["Normal"]
                    fator_estado = (
                        FOGAREIRO_QUIXERAMOBIM_CENARIO_1["transferencias_lps"][estado_sistema_fq]
                        / transferencia_normal
                    )
                    fluxo_enviado_alvo = vazao_conjunta * fator_estado * atendimento_transferencia
                    volume_enviado_alvo = fluxo_enviado_alvo * fator_t
                    disp_sender_hm3 = max(prev_volumes_pos_natureza[idx_sender] - vol_mins[idx_sender], 0.0)
                    volume_enviado = min(volume_enviado_alvo, disp_sender_hm3)
                    volume_recebido = volume_enviado

                    prev_volumes_pos_natureza[idx_receiver] += volume_recebido
                    prev_volumes_pos_natureza[idx_sender] -= volume_enviado

                    transferencias_registradas[idx_receiver] = volume_recebido * inv_fator_t
                    transferencias_enviadas[idx_sender] = volume_enviado * inv_fator_t
            else:
                for i in range(1, n_res):
                    idx_sender = i
                    idx_receiver = i - 1
                    capacidade_receptor = float(params[idx_receiver]["capacidade"])
                    gatilho_percent = float(params[idx_receiver]["gatilho"])
                    vol_gatilho = capacidade_receptor * (gatilho_percent / 100.0)
                    if prev_volumes_pos_natureza[idx_receiver] < vol_gatilho:
                        fluxo_transferencia = vazao_conjunta * atendimento_transferencia
                        vol_demanda_hm3 = fluxo_transferencia * fator_t
                        disponivel_sender = max(prev_volumes_pos_natureza[idx_sender] - vol_mins[idx_sender], 0.0)
                        qtd_transferir_hm3 = min(vol_demanda_hm3, disponivel_sender)
                        prev_volumes_pos_natureza[idx_receiver] += qtd_transferir_hm3
                        prev_volumes_pos_natureza[idx_sender] -= qtd_transferir_hm3

                        fluxo_transferido = qtd_transferir_hm3 * inv_fator_t
                        transferencias_registradas[idx_receiver] += fluxo_transferido
                        transferencias_enviadas[idx_sender] += fluxo_transferido

        else:
            for i in range(n_res):
                demandas_finais[i] = demandas_iniciais[i] * (1.0 - racionamentos[i] / 100.0)

        falhas_do_mes = []
        demandas_aplicaveis_do_mes = []
        vertimento_recebido_hm3 = [0.0] * n_res
        for i in ordem_execucao:
            p = params[i]
            saida = saidas[i]
            vol_ini = volumes_atuais[i]
            demanda_hm3 = demandas_finais[i] * fator_t

            if modo_id == "paralelo":
                saida["demanda_solicitada"][t] = demandas_solicitadas_paralelo[i]
            else:
                saida["demanda_solicitada"][t] = demandas_iniciais[i]
                saida["transferencia_recebida"][t] = transferencias_registradas[i]
                saida["transferencia_enviada"][t] = transferencias_enviadas[i]

            saida["armazenamento_inicial"][t] = vol_ini
            saida["racionamento"][t] = racionamentos[i]
            saida["modo_operacao"][t] = nomes_faixas_atuais[i]
            saida["demanda_aplicada"][t] = demandas_finais[i]

            delta_transferencia_hm3 = 0.0
            if modo_id == "serie":
                delta_transferencia_hm3 = (transferencias_registradas[i] - transferencias_enviadas[i]) * fator_t

            vert_rec_hm3 = vertimento_recebido_hm3[i]
            saida["vertimento_recebido_hm3"][t] = vert_rec_hm3

            fonte_cap = max(0.0, float(p.get("fonte_complementar", 0.0) or 0.0))
            fonte_modo = str(p.get("fonte_complementar_modo", "falha") or "falha").lower()
            fonte_cap_hm3 = fonte_cap * fator_t
            alivio_fonte_hm3 = 0.0
            if fonte_cap_hm3 > 0.0:
                if fonte_modo == "sempre" or (fonte_modo == "racionamento" and racionamentos[i] > 0.0):
                    alivio_fonte_hm3 = min(fonte_cap_hm3, demanda_hm3)

            demanda_acude_hm3 = max(0.0, demanda_hm3 - alivio_fonte_hm3)
            vol_final, demanda_atendida_acude_hm3, vertimento, evap_hm3 = dinamica_mensal_fast(
                float(vol_ini),
                float(afluencias_hm3[i][t] + delta_transferencia_hm3 + vert_rec_hm3),
                float(evaporacoes_m[i][t]),
                float(demanda_acude_hm3),
                float(vol_mins[i]),
                float(p["capacidade"]),
                p["cav_vol"],
                p["cav_area"],
            )
            if propagar_ativo and i in receptor_vertimento and vertimento > 0.0:
                vertimento_recebido_hm3[receptor_vertimento[i]] += vertimento

            fonte_extra_hm3 = 0.0
            fonte_restante_hm3 = max(0.0, fonte_cap_hm3 - alivio_fonte_hm3)
            if fonte_restante_hm3 > 0.0 and demanda_atendida_acude_hm3 < demanda_acude_hm3:
                fonte_extra_hm3 = min(fonte_restante_hm3, demanda_acude_hm3 - demanda_atendida_acude_hm3)

            fonte_usada_hm3 = alivio_fonte_hm3 + fonte_extra_hm3
            demanda_atendida_hm3 = demanda_atendida_acude_hm3 + fonte_usada_hm3

            falhou = houve_falha_volumetrica(demanda_atendida_hm3, demanda_hm3)
            saida["falha"][t] = "Sim" if falhou else "Não"
            falhas_do_mes.append(falhou)
            demandas_aplicaveis_do_mes.append(demanda_hm3 > TOLERANCIA_DEMANDA_HM3)
            saida["demanda_atendida"][t] = demanda_atendida_hm3 * inv_fator_t
            saida["fonte_complementar"][t] = fonte_usada_hm3 * inv_fator_t
            saida["retirada_total"][t] = (
                demanda_atendida_acude_hm3 * inv_fator_t + transferencias_enviadas[i]
            )
            saida["evaporacao_hm3"][t] = evap_hm3
            saida["vertimento_hm3"][t] = vertimento
            saida["armazenamento_final"][t] = vol_final
            volumes_atuais[i] = vol_final

            if modo_id == "paralelo" and conjunta_bruta[i] > 0:
                # a retirada da unidade responsável atende, na mesma proporção, a
                # parcela própria e a parcela conjunta da demanda
                saida["responsavel_conjunta"][t] = True
                saida["conjunta_solicitada"][t] = conjunta_bruta[i]
                saida["conjunta_aplicada"][t] = conjunta_aplicada[i]
                fracao = demanda_atendida_hm3 / demanda_hm3 if demanda_hm3 > 0 else 1.0
                saida["conjunta_atendida"][t] = conjunta_aplicada[i] * min(1.0, fracao)

        if modo_id in {"paralelo", "serie"} and any(demandas_aplicaveis_do_mes) and all(
            f for f, d_ap in zip(falhas_do_mes, demandas_aplicaveis_do_mes) if d_ap
        ):
            for saida in saidas:
                saida["modo_operacao"][t] = "FALHA SISTÊMICA"

    return saidas


# ---------------------------------------------------------------------------
# Indicadores de desempenho
# ---------------------------------------------------------------------------
def _episodios(flag_bool):
    """Retorna lista de intervalos (inicio, fim), duração máxima e recuperações."""
    n = len(flag_bool)
    eventos = []
    inicio = None
    for t in range(n):
        if flag_bool[t] and inicio is None:
            inicio = t
        if inicio is not None and (not flag_bool[t] or t == n - 1):
            fim = t if flag_bool[t] else t - 1
            eventos.append((inicio, fim))
            inicio = None
    recuperacoes = sum(1 for _, fim in eventos if fim < n - 1)
    dur_max = max((b - a + 1 for a, b in eventos), default=0)
    return eventos, dur_max, recuperacoes


def _calcular_rrv(dem_hm3, def_hm3, falha_bool, base_nome):
    """Indicadores RRV (Hashimoto et al., 1982) para uma base de demanda explícita."""
    aplicavel = dem_hm3 > TOLERANCIA_DEMANDA_HM3
    denominador = int(aplicavel.sum())
    meses_falha = int((aplicavel & falha_bool).sum())
    eventos, dur_max, recuperacoes = _episodios(aplicavel & falha_bool)

    if denominador == 0:
        return {
            "base": base_nome,
            "denominador_meses": 0,
            "meses_falha": 0,
            "eventos_falha": 0,
            "duracao_maxima_meses": 0,
            "confiabilidade_percent": None,
            "resiliencia_percent": None,
            "resiliencia_por_convencao": False,
            "resiliencia_observacao": "Não aplicável (sem demanda no período).",
            "vulnerabilidade_percent": None,
        }

    if meses_falha == 0:
        return {
            "base": base_nome,
            "denominador_meses": denominador,
            "meses_falha": 0,
            "eventos_falha": 0,
            "duracao_maxima_meses": 0,
            "confiabilidade_percent": 100.0,
            "resiliencia_percent": 100.0,
            "resiliencia_por_convencao": True,
            "resiliencia_observacao": "100% por convenção (ausência de falha; não representa recuperação observada).",
            "vulnerabilidade_percent": 0.0,
        }

    def_pos = np.maximum(0.0, def_hm3)
    def_rel = np.where(aplicavel, def_pos / np.where(aplicavel, dem_hm3, 1.0), 0.0)
    vulnerabilidade = float(np.mean([def_rel[a:b + 1].max() for a, b in eventos])) * 100.0
    resiliencia = (recuperacoes / meses_falha) * 100.0
    return {
        "base": base_nome,
        "denominador_meses": denominador,
        "meses_falha": meses_falha,
        "eventos_falha": len(eventos),
        "duracao_maxima_meses": dur_max,
        "confiabilidade_percent": round((1.0 - meses_falha / denominador) * 100.0, 4),
        "resiliencia_percent": round(resiliencia, 4),
        "resiliencia_por_convencao": False,
        "resiliencia_observacao": "Recuperações divididas pelo total de meses em falha.",
        "vulnerabilidade_percent": round(vulnerabilidade, 4),
    }


def calcular_colapso_operacional(
    nominal_m3s,
    autorizada_m3s,
    atendida_m3s,
    fatores_t,
    limite_deficit_percent=None,
    escopo_demanda="agregada",
):
    """Avalia colapso operacional configurável: R/D <= (1 - limite/100) + tol.

    É exclusivamente um indicador de avaliação e não altera nenhuma função
    objetivo nem restrição dos otimizadores.
    """
    if limite_deficit_percent is None:
        return {
            "definido": False,
            "status": "não definido",
            "escopo_demanda": escopo_demanda,
            "limite_deficit_percent": None,
            "fracao_minima_atendimento_percent": None,
            "tolerancia_numerica": TOLERANCIA_COLAPSO,
            "denominador_meses_avaliados": 0,
            "meses_colapso": None,
            "percentual_meses_colapso": None,
            "episodios_colapso": None,
            "maior_duracao_colapso_meses": None,
            "deficit_total_colapso_hm3": None,
            "deficit_nao_planejado_colapso_hm3": None,
        }

    lim = float(limite_deficit_percent)
    if not (0.0 <= lim <= 100.0):
        raise ValueError("O limite de colapso operacional deve estar entre 0 e 100% de déficit.")

    D = np.asarray(nominal_m3s, dtype=float)
    A = np.asarray(autorizada_m3s, dtype=float)
    R = np.asarray(atendida_m3s, dtype=float)
    K = np.asarray(fatores_t, dtype=float)
    D_hm3 = D * K
    A_hm3 = A * K
    R_hm3 = R * K

    frac_min = 1.0 - lim / 100.0
    aplicavel = D_hm3 > TOLERANCIA_DEMANDA_HM3
    razao = np.where(aplicavel, R_hm3 / np.where(aplicavel, D_hm3, 1.0), 1.0)
    em_colapso = aplicavel & (razao <= frac_min + TOLERANCIA_COLAPSO)

    denom = int(aplicavel.sum())
    meses_col = int(em_colapso.sum())
    eventos, dur_max, _ = _episodios(em_colapso)
    def_tot_col = float(np.sum(np.maximum(0.0, D_hm3 - R_hm3)[em_colapso])) if meses_col else 0.0
    def_nplan_col = float(np.sum(np.maximum(0.0, A_hm3 - R_hm3)[em_colapso])) if meses_col else 0.0

    return {
        "definido": True,
        "status": "avaliado",
        "escopo_demanda": escopo_demanda,
        "limite_deficit_percent": round(lim, 4),
        "fracao_minima_atendimento_percent": round(frac_min * 100.0, 4),
        "tolerancia_numerica": TOLERANCIA_COLAPSO,
        "denominador_meses_avaliados": denom,
        "meses_colapso": meses_col,
        "percentual_meses_colapso": round(100.0 * meses_col / denom, 4) if denom > 0 else None,
        "episodios_colapso": len(eventos),
        "maior_duracao_colapso_meses": dur_max,
        "deficit_total_colapso_hm3": round(def_tot_col, 6),
        "deficit_nao_planejado_colapso_hm3": round(def_nplan_col, 6),
    }


def calcular_metricas_demanda(
    nominal_m3s,
    autorizada_m3s,
    atendida_m3s,
    fatores_t,
    escopo_demanda="agregada",
    limite_colapso_deficit_percent=None,
):
    """Decompõe déficits (planejado, não planejado, total) e RRV por perspectiva."""
    D = np.asarray(nominal_m3s, dtype=float)
    A = np.asarray(autorizada_m3s, dtype=float)
    R = np.asarray(atendida_m3s, dtype=float)
    K = np.asarray(fatores_t, dtype=float)

    def_plan_m3s = D - A
    def_nplan_m3s = A - R
    def_tot_m3s = D - R

    D_hm3 = D * K
    A_hm3 = A * K
    R_hm3 = R * K
    def_plan_hm3 = def_plan_m3s * K
    def_nplan_hm3 = def_nplan_m3s * K
    def_tot_hm3 = def_tot_m3s * K

    incons_aut_maior_nom = bool(np.any(A_hm3 > D_hm3 + TOLERANCIA_FALHA_HM3))
    incons_at_maior_aut = bool(np.any(R_hm3 > A_hm3 + TOLERANCIA_FALHA_HM3))
    exc_aut_sobre_nom_hm3 = float(np.sum(np.maximum(0.0, A_hm3 - D_hm3)))
    exc_at_sobre_aut_hm3 = float(np.sum(np.maximum(0.0, R_hm3 - A_hm3)))

    # Totais algébricos preservam D - R = (D - A) + (A - R); positivos mostram apenas faltas
    def_plan_pos_hm3 = np.maximum(0.0, def_plan_hm3)
    def_nplan_pos_hm3 = np.maximum(0.0, def_nplan_hm3)
    def_tot_pos_hm3 = np.maximum(0.0, def_tot_hm3)

    aplicavel_nom = D_hm3 > TOLERANCIA_DEMANDA_HM3
    aplicavel_aut = A_hm3 > TOLERANCIA_DEMANDA_HM3
    falha_regra = aplicavel_aut & ((R_hm3 + TOLERANCIA_FALHA_HM3) < A_hm3)
    falha_servico = aplicavel_nom & ((R_hm3 + TOLERANCIA_FALHA_HM3) < D_hm3)
    rac_plan = aplicavel_nom & (def_plan_hm3 > TOLERANCIA_FALHA_HM3)

    ev_rac, dur_rac, _ = _episodios(rac_plan)
    rrv_regra = _calcular_rrv(A_hm3, def_nplan_hm3, falha_regra, "demanda_autorizada")
    rrv_servico = _calcular_rrv(D_hm3, def_tot_hm3, falha_servico, "demanda_nominal")

    vol_nom = float(D_hm3.sum())
    vol_aut = float(A_hm3.sum())
    vol_at = float(R_hm3.sum())

    def_nplan_rel_pct = np.where(aplicavel_aut, np.maximum(0.0, def_nplan_hm3) / np.where(aplicavel_aut, A_hm3, 1.0) * 100.0, 0.0)
    def_tot_rel_pct = np.where(aplicavel_nom, np.maximum(0.0, def_tot_hm3) / np.where(aplicavel_nom, D_hm3, 1.0) * 100.0, 0.0)

    return {
        "escopo_demanda": escopo_demanda,
        "meses": len(D),
        "meses_com_demanda_nominal": int(aplicavel_nom.sum()),
        "meses_com_demanda_autorizada": int(aplicavel_aut.sum()),
        "volume_demanda_nominal_hm3": round(vol_nom, 6),
        "volume_demanda_autorizada_hm3": round(vol_aut, 6),
        "volume_atendido_hm3": round(vol_at, 6),
        "deficit_planejado_hm3": round(float(def_plan_pos_hm3.sum()), 6),
        "deficit_nao_planejado_hm3": round(float(def_nplan_pos_hm3.sum()), 6),
        "deficit_total_hm3": round(float(def_tot_pos_hm3.sum()), 6),
        "deficit_planejado_saldo_hm3": round(float(def_plan_hm3.sum()), 6),
        "deficit_nao_planejado_saldo_hm3": round(float(def_nplan_hm3.sum()), 6),
        "deficit_total_saldo_hm3": round(float(def_tot_hm3.sum()), 6),
        "deficit_planejado_max_m3s": round(float(np.max(np.maximum(0.0, def_plan_m3s))) if len(D) else 0.0, 6),
        "deficit_nao_planejado_max_m3s": round(float(np.max(np.maximum(0.0, def_nplan_m3s))) if len(D) else 0.0, 6),
        "deficit_total_max_m3s": round(float(np.max(np.maximum(0.0, def_tot_m3s))) if len(D) else 0.0, 6),
        "deficit_nao_planejado_max_percent": round(float(def_nplan_rel_pct.max()), 4) if aplicavel_aut.any() else None,
        "deficit_total_max_percent": round(float(def_tot_rel_pct.max()), 4) if aplicavel_nom.any() else None,
        "atendimento_nominal_percent": round(100.0 * vol_at / vol_nom, 4) if vol_nom > TOLERANCIA_DEMANDA_HM3 else None,
        "atendimento_autorizada_percent": round(100.0 * vol_at / vol_aut, 4) if vol_aut > TOLERANCIA_DEMANDA_HM3 else None,
        "meses_racionamento_planejado": int(rac_plan.sum()),
        "episodios_racionamento_planejado": len(ev_rac),
        "duracao_maxima_racionamento_meses": dur_rac,
        "inconsistencia_autorizada_maior_nominal": incons_aut_maior_nom,
        "inconsistencia_atendimento_maior_autorizada": incons_at_maior_aut,
        "excedente_autorizada_sobre_nominal_hm3": round(exc_aut_sobre_nom_hm3, 6),
        "excedente_atendimento_sobre_autorizada_hm3": round(exc_at_sobre_aut_hm3, 6),
        "rrv_cumprimento_regra": rrv_regra,
        "rrv_servico_nominal": rrv_servico,
        "colapso_operacional": calcular_colapso_operacional(
            D, A, R, K, limite_deficit_percent=limite_colapso_deficit_percent, escopo_demanda=escopo_demanda
        ),
    }


def indicadores_desempenho(saida, limite_colapso_deficit_percent=None):
    """Confiabilidade, resiliência e vulnerabilidade (Hashimoto et al., 1982).

    Mantém os campos originais (referentes à demanda autorizada/aplicada após
    racionamento) e adiciona a decomposição entre déficit planejado (D - A),
    não planejado (A - R) e total (D - R), além do RRV de serviço frente à
    demanda nominal (D).
    """
    n = len(saida["falha"])
    fatores_t = np.asarray(saida.get("fator_hm3_m3s", np.full(n, HM3_POR_M3S, dtype=float)), dtype=float)
    aplicada = np.asarray(saida["demanda_aplicada"], dtype=float)
    atendida = np.asarray(saida["demanda_atendida"], dtype=float)
    solicitada = np.asarray(saida["demanda_solicitada"], dtype=float)
    racionamento = np.asarray(saida["racionamento"], dtype=float)
    escopo = str(saida.get("escopo_demanda", "agregada"))

    limite_colapso = (
        saida.get("limite_colapso_deficit_percent")
        if limite_colapso_deficit_percent is None
        else limite_colapso_deficit_percent
    )
    metricas = calcular_metricas_demanda(
        solicitada, aplicada, atendida, fatores_t,
        escopo_demanda=escopo,
        limite_colapso_deficit_percent=limite_colapso,
    )
    rrv_regra = metricas["rrv_cumprimento_regra"]

    # Preserva exatamente o cálculo legado para confiabilidade/resiliência/vulnerabilidade
    # quando os meses são avaliados sobre o total do período (n).
    falha = np.asarray(saida["falha"]) == "Sim"
    deficit = np.clip(aplicada - atendida, 0.0, None)
    deficit_relativo = np.where(aplicada > 0, deficit / np.where(aplicada > 0, aplicada, 1.0), 0.0)
    meses_falha = int(falha.sum())
    eventos, dur_max, recuperacoes = _episodios(falha)
    if meses_falha:
        resiliencia = recuperacoes / meses_falha
        vulnerabilidade = float(np.mean([deficit_relativo[a:b + 1].max() for a, b in eventos])) * 100.0
    else:
        resiliencia = 1.0
        vulnerabilidade = 0.0

    fonte_arr = np.asarray(saida.get("fonte_complementar", np.zeros(n)), dtype=float)
    return {
        "meses": n,
        "meses_falha": meses_falha,
        "confiabilidade_percent": round((1.0 - meses_falha / n) * 100.0, 4) if n else None,
        "resiliencia_percent": round(resiliencia * 100.0, 4) if n else None,
        "resiliencia_por_convencao": bool(meses_falha == 0 and n > 0),
        "resiliencia_observacao": rrv_regra["resiliencia_observacao"],
        "vulnerabilidade_percent": round(vulnerabilidade, 4) if n else None,
        "eventos_falha": len(eventos),
        "duracao_maxima_falha_meses": dur_max,
        "deficit_acumulado_hm3": metricas["deficit_nao_planejado_hm3"],
        "atendimento_demanda_aplicada_percent": metricas["atendimento_autorizada_percent"],
        "atendimento_demanda_solicitada_percent": metricas["atendimento_nominal_percent"],
        "meses_racionamento": int((racionamento > 0).sum()),
        "fonte_complementar_total_hm3": round(float(np.sum(fonte_arr * fatores_t)), 6),
        "meses_fonte_complementar": int((fonte_arr > 1e-12).sum()),
        **metricas,
    }


def indicadores_sistema(saidas, modo, limite_colapso_deficit_percent=None):
    """Indicadores do conjunto de reservatórios (modos Individual, Série e Paralelo)."""
    modo_id = normalizar_modo_simulacao(modo)
    if not saidas:
        return {}
    n = len(saidas[0]["falha"])
    fatores_t = np.asarray(saidas[0].get("fator_hm3_m3s", np.full(n, HM3_POR_M3S, dtype=float)), dtype=float)
    falhas_legado = np.array([np.asarray(s["falha"]) == "Sim" for s in saidas], dtype=bool)

    demanda_aplicavel = np.zeros((len(saidas), n), dtype=bool)
    falha_aplicavel = np.zeros((len(saidas), n), dtype=bool)
    for i, s in enumerate(saidas):
        if "demanda_aplicada" in s and "demanda_atendida" in s:
            ap_hm3 = np.asarray(s["demanda_aplicada"], dtype=float) * fatores_t
            at_hm3 = np.asarray(s["demanda_atendida"], dtype=float) * fatores_t
            d_ap = ap_hm3 > TOLERANCIA_DEMANDA_HM3
            f_ap = d_ap & ((at_hm3 + TOLERANCIA_FALHA_HM3) < ap_hm3)
        else:
            d_ap = np.ones(n, dtype=bool)
            f_ap = falhas_legado[i]
        demanda_aplicavel[i] = d_ap
        falha_aplicavel[i] = f_ap

    tem_demanda_mes = demanda_aplicavel.any(axis=0)
    meses_avaliaveis = int(tem_demanda_mes.sum())
    meses_sem_demanda = int(n - meses_avaliaveis)
    meses_multiplas = int((demanda_aplicavel.sum(axis=0) >= 2).sum())
    falha_qualquer = tem_demanda_mes & falha_aplicavel.any(axis=0)
    # Simultânea apenas entre as unidades que possuem demanda aplicável naquele mês
    falha_simultanea = tem_demanda_mes & np.all((~demanda_aplicavel) | falha_aplicavel, axis=0)
    meses_falha_qualquer = int(falha_qualquer.sum())
    meses_falha_simultanea = int(falha_simultanea.sum())

    resultado = {
        "modo": modo_id,
        "meses": n,
        "meses_avaliaveis_sistema": meses_avaliaveis,
        "meses_sem_demanda_sistema": meses_sem_demanda,
        "meses_com_multiplas_unidades_demanda": meses_multiplas,
        "denominador_garantia_meses": meses_avaliaveis,
        "tolerancia_falha_hm3": TOLERANCIA_FALHA_HM3,
        "tolerancia_demanda_hm3": TOLERANCIA_DEMANDA_HM3,
        "meses_falha_qualquer_unidade": meses_falha_qualquer,
        "meses_falha_simultanea": meses_falha_simultanea,
        "garantia_qualquer_unidade_percent": (
            round((1.0 - meses_falha_qualquer / meses_avaliaveis) * 100.0, 4) if meses_avaliaveis > 0 else None
        ),
        "garantia_simultanea_percent": (
            round((1.0 - meses_falha_simultanea / meses_avaliaveis) * 100.0, 4) if meses_avaliaveis > 0 else None
        ),
        "falhas_por_unidade": [int(falha_aplicavel[i].sum()) for i in range(len(saidas))],
        "meses_com_demanda_por_unidade": [int(demanda_aplicavel[i].sum()) for i in range(len(saidas))],
        # Mantido por compatibilidade com a versão 1.0/TCC (usa todas as unidades cadastradas, inclusive sem demanda).
        "falhas_sistemicas": int(falhas_legado.all(axis=0).sum()) if len(saidas) > 1 else int(falhas_legado[0].sum()),
        "falhas_sistemicas_definicao_legada": "todas_unidades_cadastradas_inclusive_sem_demanda",
    }
    if modo_id == "paralelo":
        solicitada = sum(np.asarray(s["conjunta_solicitada"], dtype=float) for s in saidas)
        atendida = sum(np.asarray(s["conjunta_atendida"], dtype=float) for s in saidas)
        if all("conjunta_aplicada" in s for s in saidas):
            aplicada_total = sum(np.asarray(s["conjunta_aplicada"], dtype=float) for s in saidas)
        else:
            aplicada_total = sum(
                np.asarray(s["conjunta_solicitada"], dtype=float) * (1.0 - np.asarray(s["racionamento"], dtype=float) / 100.0)
                for s in saidas
            )
        sol_hm3 = solicitada * fatores_t
        ap_hm3 = aplicada_total * fatores_t
        at_hm3 = atendida * fatores_t
        denom_conj = int((sol_hm3 > TOLERANCIA_DEMANDA_HM3).sum())
        denom_conj_ap = int((ap_hm3 > TOLERANCIA_DEMANDA_HM3).sum())
        falha_conjunta = (ap_hm3 > TOLERANCIA_DEMANDA_HM3) & ((at_hm3 + TOLERANCIA_FALHA_HM3) < ap_hm3)
        meses_falha_conj = int(falha_conjunta.sum())
        responsavel = np.array([np.asarray(s["responsavel_conjunta"]) for s in saidas])
        indice_resp = np.where(responsavel.any(axis=0), responsavel.argmax(axis=0), -1)
        vol_sol_conj = float(sol_hm3.sum())
        vol_at_conj = float(at_hm3.sum())
        metricas_conj = calcular_metricas_demanda(
            solicitada, aplicada_total, atendida, fatores_t,
            escopo_demanda="demanda_conjunta",
            limite_colapso_deficit_percent=limite_colapso_deficit_percent,
        )
        resultado.update({
            "denominador_meses_demanda_conjunta": denom_conj,
            "denominador_meses_demanda_conjunta_aplicada": denom_conj_ap,
            "meses_falha_demanda_conjunta": meses_falha_conj,
            "garantia_demanda_conjunta_percent": (
                round((1.0 - meses_falha_conj / denom_conj_ap) * 100.0, 4) if denom_conj_ap > 0 else None
            ),
            "atendimento_demanda_conjunta_percent": (
                round(100.0 * vol_at_conj / vol_sol_conj, 4) if vol_sol_conj > 0 else None
            ),
            "indicadores_demanda_conjunta": metricas_conj,
            "meses_por_unidade_responsavel": [int((indice_resp == i).sum()) for i in range(len(saidas))],
            "mudancas_de_responsavel": int((np.diff(indice_resp) != 0).sum()) if n > 1 else 0,
            "meses_divisao_parcial": int((responsavel.sum(axis=0) > 1).sum()),
        })
    elif modo_id == "serie":
        enviada = sum(np.asarray(s["transferencia_enviada"], dtype=float) for s in saidas)
        resultado.update({
            "meses_com_transferencia": int((enviada > 1e-12).sum()),
            "volume_transferido_hm3": round(float(np.sum(enviada * fatores_t)), 6),
            "acionamentos_transferencia": int(np.sum(np.diff(np.r_[0, (enviada > 1e-12).astype(int)]) == 1)),
        })
    return resultado


# ---------------------------------------------------------------------------
# Vazões de garantia (permanência)
# ---------------------------------------------------------------------------
@njit(cache=CACHE_NUMBA)
def contar_falhas_demanda(demanda_hm3, aflu_hm3, evap_m, cap_hm3, cav_vol, cav_area, vol_inicial, vol_min=0.0):
    """Número de meses em que uma demanda constante não é integralmente atendida."""
    vol = vol_inicial
    falhas = 0
    for i in range(len(aflu_hm3)):
        vol, retirada_efetiva, _, _ = dinamica_mensal_fast(
            vol, aflu_hm3[i], evap_m[i], demanda_hm3, vol_min, cap_hm3, cav_vol, cav_area
        )
        if retirada_efetiva + 1e-7 < demanda_hm3:
            falhas += 1
    return falhas


@njit(cache=CACHE_NUMBA)
def contar_falhas_demanda_vec(demanda_m3s, fatores_t, aflu_hm3, evap_m, cap_hm3, cav_vol, cav_area, vol_inicial, vol_min=0.0):
    """Número de meses em que uma demanda constante em m³/s não é atendida, com fatores mensais."""
    vol = vol_inicial
    falhas = 0
    for i in range(len(aflu_hm3)):
        demanda_hm3 = demanda_m3s * fatores_t[i]
        vol, retirada_efetiva, _, _ = dinamica_mensal_fast(
            vol, aflu_hm3[i], evap_m[i], demanda_hm3, vol_min, cap_hm3, cav_vol, cav_area
        )
        if retirada_efetiva + 1e-7 < demanda_hm3:
            falhas += 1
    return falhas


def garantia_demanda(demanda_m3s, aflu_hm3, evap_m, cap_hm3, cav_vol, cav_area, vol_inicial_percent, vol_min=0.0, fatores_t=None):
    if len(aflu_hm3) == 0:
        return 0.0, 0
    vol = max(0.0, min(100.0, float(vol_inicial_percent))) / 100.0 * float(cap_hm3)
    if fatores_t is None:
        demanda_hm3 = max(0.0, float(demanda_m3s)) * 2.592
        falhas = int(contar_falhas_demanda(
            float(demanda_hm3),
            np.ascontiguousarray(aflu_hm3, dtype=np.float64),
            np.ascontiguousarray(evap_m, dtype=np.float64),
            float(cap_hm3),
            np.ascontiguousarray(cav_vol, dtype=np.float64),
            np.ascontiguousarray(cav_area, dtype=np.float64),
            float(vol),
            float(vol_min),
        ))
    else:
        falhas = int(contar_falhas_demanda_vec(
            max(0.0, float(demanda_m3s)),
            np.ascontiguousarray(fatores_t, dtype=np.float64),
            np.ascontiguousarray(aflu_hm3, dtype=np.float64),
            np.ascontiguousarray(evap_m, dtype=np.float64),
            float(cap_hm3),
            np.ascontiguousarray(cav_vol, dtype=np.float64),
            np.ascontiguousarray(cav_area, dtype=np.float64),
            float(vol),
            float(vol_min),
        ))
    garantia = 1.0 - (falhas / len(aflu_hm3))
    return float(max(0.0, min(1.0, garantia))), falhas


def buscar_vazao_por_garantia(garantia_alvo, aflu_hm3, evap_m, cap_hm3, cav_vol, cav_area, vol_inicial_percent, vol_min=0.0, fatores_t=None):
    """Maior demanda constante atendida com a garantia requerida (busca por bisseção)."""
    alvo = max(0.0, min(1.0, float(garantia_alvo)))
    if fatores_t is None:
        f_ref = 2.592
        high = max(0.001, float(np.nanmax(aflu_hm3 / f_ref)) + (float(cap_hm3) / f_ref))
    else:
        f_arr = np.ascontiguousarray(fatores_t, dtype=np.float64)
        high = max(0.001, float(np.nanmax(aflu_hm3 / f_arr)) + (float(cap_hm3) / float(np.min(f_arr))))

    garantia_high, _ = garantia_demanda(high, aflu_hm3, evap_m, cap_hm3, cav_vol, cav_area, vol_inicial_percent, vol_min, fatores_t)
    expansoes = 0
    while garantia_high >= alvo and high < 1e5 and expansoes < 20:
        high *= 2.0
        garantia_high, _ = garantia_demanda(high, aflu_hm3, evap_m, cap_hm3, cav_vol, cav_area, vol_inicial_percent, vol_min, fatores_t)
        expansoes += 1

    low = 0.0
    for _ in range(28):
        mid = (low + high) / 2.0
        garantia_mid, _ = garantia_demanda(mid, aflu_hm3, evap_m, cap_hm3, cav_vol, cav_area, vol_inicial_percent, vol_min, fatores_t)
        if garantia_mid >= alvo:
            low = mid
        else:
            high = mid

    garantia_final, falhas = garantia_demanda(low, aflu_hm3, evap_m, cap_hm3, cav_vol, cav_area, vol_inicial_percent, vol_min, fatores_t)
    return float(low), garantia_final, falhas
