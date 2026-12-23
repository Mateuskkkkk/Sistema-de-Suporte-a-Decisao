"""Testes de aceitação dos ajustes prioritários do Artigo 2."""
import json
import unittest

import numpy as np
from fastapi.testclient import TestClient

import main
import otimizador_multi as om
import otimizador_pareto as op
import optimizer_engine as oe
import simulador

K = simulador.HM3_POR_M3S


def _ler_evento_final(resp):
    ultimo = None
    for linha in resp.text.splitlines():
        if linha.startswith("data: "):
            evento = json.loads(linha[6:])
            if evento.get("status") in ("sucesso", "erro"):
                ultimo = evento
    return ultimo


def _curvas_para_plano(matriz_curvas, frac_durb, nomes):
    meses = ["JAN", "FEV", "MAR", "ABR", "MAI", "JUN", "JUL", "AGO", "SET", "OUT", "NOV", "DEZ"]
    faixas = []
    for k in range(len(matriz_curvas) - 1, -1, -1):
        faixa = {"Faixa": nomes[k + 1], "Racionamento": round((1.0 - float(frac_durb[k + 1])) * 100.0, 6)}
        for m_idx, mes in enumerate(meses):
            faixa[mes] = float(matriz_curvas[k][m_idx]) * 100.0
        faixas.append(faixa)
    faixas.append({
        "Faixa": nomes[0],
        "Racionamento": round((1.0 - float(frac_durb[0])) * 100.0, 6),
        **{mes: 100.0 for mes in meses},
    })
    return faixas


def _serie_sintetica(nome, vazoes_m3s, anos=None, meses_num=None, evap_mm=None):
    n = len(vazoes_m3s)
    if anos is None:
        anos = np.full(n, 2020, dtype=np.int32)
    if meses_num is None:
        meses_num = np.arange(1, n + 1, dtype=np.int16)
    meses_txt = [simulador.MESES[int(m) - 1] for m in meses_num]
    return {
        "nome_reservatorio": nome,
        "anos": np.asarray(anos, dtype=np.int32),
        "meses": meses_txt,
        "meses_num": np.asarray(meses_num, dtype=np.int16),
        "datas": [f"{int(a):04d}-{int(m):02d}" for a, m in zip(anos, meses_num)],
        "vazoes_m3s": np.asarray(vazoes_m3s, dtype=float),
        "evaporacao_mm": np.zeros(n, dtype=float) if evap_mm is None else np.asarray(evap_mm, dtype=float),
    }


def _param_sintetico(cod, cap, vol_ini, demanda_m3s, gatilho=0.0, area_const=0.0, **extra):
    p = {
        "cod": str(cod),
        "capacidade": float(cap),
        "vol_ini": float(vol_ini),
        "demanda_nominal": float(demanda_m3s),
        "gatilho": float(gatilho),
        "cav_vol": np.array([0.0, float(cap)], dtype=float),
        "cav_area": np.array([float(area_const), float(area_const)], dtype=float),
        "regras_secas": {},
    }
    p.update(extra)
    return p


class Item1HarmonizacaoFalhasTests(unittest.TestCase):
    def test_a_falha_dois_meses_b_atende(self):
        # Duas unidades, dois meses: A falha nos dois, B atende integralmente.
        sA = _serie_sintetica("A", [0.0, 0.0])
        sB = _serie_sintetica("B", [1.0, 1.0])
        pA = _param_sintetico("1", 10.0, 0.0, 0.5)
        pB = _param_sintetico("2", 10.0, 10.0, 0.5)
        saidas = simulador.simular_sistema_n([sA, sB], [pA, pB], "Série", 0.0)
        ind = simulador.indicadores_sistema(saidas, "Série")
        self.assertEqual(ind["meses_falha_qualquer_unidade"], 2)
        self.assertEqual(ind["meses_falha_simultanea"], 0)
        self.assertEqual(ind["falhas_sistemicas"], 0)
        self.assertEqual(ind["falhas_por_unidade"], [2, 0])
        self.assertEqual(ind["meses_avaliaveis_sistema"], 2)
        self.assertEqual(ind["garantia_qualquer_unidade_percent"], 0.0)
        self.assertEqual(ind["garantia_simultanea_percent"], 100.0)

    def test_ambas_falham_mesmo_mes_e_nenhuma_falha(self):
        sA = _serie_sintetica("A", [0.0, 5.0])
        sB = _serie_sintetica("B", [0.0, 5.0])
        pA = _param_sintetico("1", 20.0, 0.0, 0.5)
        pB = _param_sintetico("2", 20.0, 0.0, 0.5)
        saidas = simulador.simular_sistema_n([sA, sB], [pA, pB], "Série", 0.0)
        ind = simulador.indicadores_sistema(saidas, "Série")
        self.assertEqual(ind["meses_falha_qualquer_unidade"], 1)
        self.assertEqual(ind["meses_falha_simultanea"], 1)
        self.assertEqual(ind["falhas_sistemicas"], 1)
        self.assertEqual(ind["falhas_por_unidade"], [1, 1])

        # Nenhuma falha
        sC = _serie_sintetica("C", [5.0, 5.0])
        sD = _serie_sintetica("D", [5.0, 5.0])
        saidas_ok = simulador.simular_sistema_n([sC, sD], [pA, pB], "Série", 0.0)
        ind_ok = simulador.indicadores_sistema(saidas_ok, "Série")
        self.assertEqual(ind_ok["meses_falha_qualquer_unidade"], 0)
        self.assertEqual(ind_ok["meses_falha_simultanea"], 0)
        self.assertEqual(ind_ok["falhas_sistemicas"], 0)
        self.assertEqual(ind_ok["garantia_qualquer_unidade_percent"], 100.0)
        self.assertEqual(ind_ok["garantia_simultanea_percent"], 100.0)

    def test_unidade_sem_demanda_nao_distorce_falha_simultanea(self):
        sA = _serie_sintetica("A", [0.0, 0.0])
        sB = _serie_sintetica("B", [0.0, 0.0])
        pA = _param_sintetico("1", 10.0, 0.0, 0.5)
        pB = _param_sintetico("2", 10.0, 10.0, 0.0)  # sem demanda
        saidas = simulador.simular_sistema_n([sA, sB], [pA, pB], "Série", 0.0)
        ind = simulador.indicadores_sistema(saidas, "Série")
        self.assertEqual(ind["meses_falha_qualquer_unidade"], 2)
        self.assertEqual(ind["meses_falha_simultanea"], 2)  # B não tem demanda, logo não distorce
        self.assertEqual(ind["falhas_sistemicas"], 0)  # legado mantido
        self.assertEqual(ind["meses_com_demanda_por_unidade"], [2, 0])
        self.assertEqual(ind["meses_com_multiplas_unidades_demanda"], 0)

    def test_nenhuma_unidade_com_demanda(self):
        sA = _serie_sintetica("A", [1.0, 1.0])
        sB = _serie_sintetica("B", [1.0, 1.0])
        pA = _param_sintetico("1", 10.0, 5.0, 0.0)
        pB = _param_sintetico("2", 10.0, 5.0, 0.0)
        saidas = simulador.simular_sistema_n([sA, sB], [pA, pB], "Série", 0.0)
        ind = simulador.indicadores_sistema(saidas, "Série")
        self.assertEqual(ind["meses_avaliaveis_sistema"], 0)
        self.assertEqual(ind["meses_sem_demanda_sistema"], 2)
        self.assertEqual(ind["meses_falha_qualquer_unidade"], 0)
        self.assertEqual(ind["meses_falha_simultanea"], 0)
        self.assertIsNone(ind["garantia_qualquer_unidade_percent"])
        self.assertIsNone(ind["garantia_simultanea_percent"])

    def test_paridade_simulador_e_otimizador_multi(self):
        cliente = TestClient(main.app)
        frac = [1.0, 0.9, 0.7, 0.5]
        for modo, res_cfg, conj in [
            (
                "Série",
                [
                    {"nome": "Quixeramobim", "demanda_m3s": 0.342, "vol_inicial_percent": 50.0, "gatilho_percent": 30.0},
                    {"nome": "Fogareiro", "demanda_m3s": 0.272, "vol_inicial_percent": 50.0, "gatilho_percent": 0.0},
                ],
                0.5,
            ),
            (
                "Paralelo",
                [
                    {"nome": "Carnaubal", "demanda_m3s": 0.05, "vol_inicial_percent": 50.0, "gatilho_percent": 30.0},
                    {"nome": "Barragem do Batalhão", "demanda_m3s": 0.02, "vol_inicial_percent": 50.0, "gatilho_percent": 0.0},
                ],
                0.12,
            ),
        ]:
            resp = cliente.post(
                "/api/otimizador/multi/simular",
                json={
                    "cenario_id": f"paridade-{modo}",
                    "modo": modo,
                    "vazao_conjunta_m3s": conj,
                    "atendimento_transferencia": 100.0,
                    "divisao_parcial_paralelo": modo == "Paralelo",
                    "reservatorios": res_cfg,
                    "prob": 0.25,
                    "iters": 10,
                    "ninicio": 7,
                    "mes_inicio": 1,
                    "ano_inicio": 1911,
                    "mes_fim": 12,
                    "ano_fim": 1960,
                    "frac_durb": frac,
                    "garantia_req": [0.90, 0.95, 0.98, 1.0],
                    "quantidade_faixas": 4,
                    "seed": 1,
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            otim = _ler_evento_final(resp)
            self.assertEqual(otim["status"], "sucesso", otim)
            self.assertEqual(otim["indicador_falha_otimizado"], "meses_falha_qualquer_unidade")

            r_sim = cliente.post(
                "/api/simular",
                json={
                    "reservatorios": [
                        {
                            "nome": item["nome"],
                            "cod": item["cod"],
                            "capacidade": item["capacidade_hm3"],
                            "est_evap": item["est_evap"],
                            "vol_inicial": item["capacidade_hm3"] * (item["vol_inicial_percent"] / 100.0),
                            "demanda": item["demanda_m3s"],
                            "gatilho": item["gatilho_percent"],
                            "plano_secas_custom": _curvas_para_plano(item["matriz_curvas"], frac, otim["faixas_nomes"]),
                        }
                        for item in otim["reservatorios"]
                    ],
                    "modo": modo,
                    "vazao_conjunta": conj,
                    "atendimento_transferencia": 100.0,
                    "divisao_parcial_paralelo": modo == "Paralelo",
                    "usar_niveis_meta": True,
                    "mes_inicial": "JAN",
                    "ano_inicial": 1911,
                    "mes_final": "DEZ",
                    "ano_final": 1960,
                },
            )
            self.assertEqual(r_sim.status_code, 200, r_sim.text)
            sim = r_sim.json()
            sis_sim = sim["indicadores_sistema"]
            sis_otim = otim["indicadores_sistema"]
            self.assertEqual(sis_otim["meses_falha_qualquer_unidade"], sis_sim["meses_falha_qualquer_unidade"])
            self.assertEqual(sis_otim["meses_falha_simultanea"], sis_sim["meses_falha_simultanea"])
            self.assertEqual(sis_otim["falhas_sistemicas"], sis_sim["falhas_sistemicas"])
            self.assertEqual(sis_otim["falhas_por_unidade"], sis_sim["falhas_por_unidade"])
            self.assertEqual(otim["meses_falha"], sis_sim["meses_falha_qualquer_unidade"])
            if modo == "Paralelo":
                self.assertEqual(sis_otim["meses_falha_demanda_conjunta"], sis_sim["meses_falha_demanda_conjunta"])


class Item2DeficitsERrvTests(unittest.TestCase):
    def test_decomposicao_d100_a80_r70(self):
        # D = 100 L/s, A = 80 L/s, R = 70 L/s
        K_arr = np.array([K])
        m = simulador.calcular_metricas_demanda([0.100], [0.080], [0.070], K_arr)
        self.assertAlmostEqual(m["deficit_planejado_max_m3s"], 0.020, places=9)
        self.assertAlmostEqual(m["deficit_nao_planejado_max_m3s"], 0.010, places=9)
        self.assertAlmostEqual(m["deficit_total_max_m3s"], 0.030, places=9)
        self.assertAlmostEqual(m["deficit_planejado_hm3"], 0.020 * K, places=6)
        self.assertAlmostEqual(m["deficit_nao_planejado_hm3"], 0.010 * K, places=6)
        self.assertAlmostEqual(m["deficit_total_hm3"], 0.030 * K, places=6)
        self.assertAlmostEqual(m["atendimento_autorizada_percent"], 87.5, places=4)
        self.assertAlmostEqual(m["atendimento_nominal_percent"], 70.0, places=4)
        self.assertFalse(m["inconsistencia_autorizada_maior_nominal"])
        self.assertFalse(m["inconsistencia_atendimento_maior_autorizada"])
        self.assertEqual(m["rrv_cumprimento_regra"]["meses_falha"], 1)
        self.assertEqual(m["rrv_servico_nominal"]["meses_falha"], 1)

    def test_racionamento_cumprido_d100_a80_r80(self):
        K_arr = np.array([K, K])
        m = simulador.calcular_metricas_demanda([0.100, 0.100], [0.080, 0.080], [0.080, 0.080], K_arr)
        self.assertEqual(m["rrv_cumprimento_regra"]["meses_falha"], 0)
        self.assertEqual(m["rrv_cumprimento_regra"]["confiabilidade_percent"], 100.0)
        self.assertTrue(m["rrv_cumprimento_regra"]["resiliencia_por_convencao"])
        self.assertAlmostEqual(m["deficit_nao_planejado_hm3"], 0.0, places=9)
        self.assertAlmostEqual(m["deficit_planejado_hm3"], 2 * 0.020 * K, places=6)
        self.assertAlmostEqual(m["deficit_total_hm3"], 2 * 0.020 * K, places=6)
        self.assertEqual(m["rrv_servico_nominal"]["meses_falha"], 2)
        self.assertAlmostEqual(m["atendimento_nominal_percent"], 80.0, places=4)
        self.assertAlmostEqual(m["atendimento_autorizada_percent"], 100.0, places=4)

    def test_demanda_nula_e_sem_racionamento(self):
        m_nula = simulador.calcular_metricas_demanda([0.0, 0.0], [0.0, 0.0], [0.0, 0.0], np.array([K, K]))
        self.assertIsNone(m_nula["atendimento_nominal_percent"])
        self.assertIsNone(m_nula["atendimento_autorizada_percent"])
        self.assertIsNone(m_nula["rrv_cumprimento_regra"]["confiabilidade_percent"])
        self.assertIsNone(m_nula["rrv_servico_nominal"]["confiabilidade_percent"])
        self.assertEqual(m_nula["meses_com_demanda_nominal"], 0)

        m_sem_rac = simulador.calcular_metricas_demanda([0.1, 0.1], [0.1, 0.1], [0.1, 0.05], np.array([K, K]))
        self.assertAlmostEqual(m_sem_rac["deficit_planejado_hm3"], 0.0, places=9)
        self.assertAlmostEqual(m_sem_rac["deficit_nao_planejado_hm3"], m_sem_rac["deficit_total_hm3"], places=9)
        self.assertEqual(m_sem_rac["meses_racionamento_planejado"], 0)

    def test_transferencia_serie_nao_vira_consumo_do_doador(self):
        s_rec = _serie_sintetica("Receptor", [0.0, 0.0])
        s_doa = _serie_sintetica("Doador", [0.0, 0.0])
        p_rec = _param_sintetico("1", 10.0, 0.0, 0.0, gatilho=50.0)
        p_doa = _param_sintetico("2", 20.0, 20.0, 0.0)  # só transfere, sem demanda própria
        saidas = simulador.simular_sistema_n([s_rec, s_doa], [p_rec, p_doa], "Série", 1.0)
        ind_doa = simulador.indicadores_desempenho(saidas[1])
        self.assertGreater(float(saidas[1]["transferencia_enviada"].sum()), 0.0)
        self.assertEqual(ind_doa["volume_atendido_hm3"], 0.0)
        self.assertEqual(ind_doa["deficit_total_hm3"], 0.0)
        self.assertEqual(ind_doa["meses_com_demanda_nominal"], 0)

    def test_otimizador_expoe_indicadores_por_uso(self):
        cliente = TestClient(main.app)
        resp = cliente.post(
            "/api/otimizador/pareto",
            json={
                "reservatorio": "Mundaú",
                "durb_m3s": 0.15,
                "dsupl_m3s": 0.10,
                "frac_durb": [1.0, 1.0, 0.8, 0.5],
                "frac_dsup": [1.0, 0.8, 0.5, 0.0],
                "ninicio": 7,
                "populacao": 20,
                "geracoes": 5,
                "seed": 1,
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        res = _ler_evento_final(resp)
        self.assertEqual(res["status"], "sucesso", res)
        sol = res["solucoes"][0]
        self.assertIn("demanda_urbana", sol["indicadores_por_uso"])
        self.assertIn("demanda_suplementar", sol["indicadores_por_uso"])
        self.assertAlmostEqual(
            sol["deficit_planejado_hm3"] + sol["deficit_nao_planejado_hm3"],
            sol["deficit_total_hm3"],
            places=3,
        )


class Item3ColapsoOperacionalTests(unittest.TestCase):
    def test_sem_limite_nao_classifica(self):
        c = simulador.calcular_colapso_operacional([0.1, 0.1], [0.1, 0.1], [0.0, 0.0], np.array([K, K]), None)
        self.assertFalse(c["definido"])
        self.assertEqual(c["status"], "não definido")
        self.assertIsNone(c["meses_colapso"])

    def test_limiar_30_por_cento_inclui_igualdade(self):
        # D = 100 L/s, limite = 30% => colapso se R <= 70 L/s
        D = [0.100, 0.100, 0.100]
        A = [0.100, 0.100, 0.100]
        R = [0.071, 0.070, 0.069]
        c = simulador.calcular_colapso_operacional(D, A, R, np.array([K, K, K]), 30.0)
        self.assertTrue(c["definido"])
        self.assertEqual(c["status"], "avaliado")
        self.assertEqual(c["denominador_meses_avaliados"], 3)
        self.assertEqual(c["meses_colapso"], 2)  # 70 e 69 L/s
        self.assertEqual(c["episodios_colapso"], 1)
        self.assertEqual(c["maior_duracao_colapso_meses"], 2)
        self.assertAlmostEqual(c["deficit_total_colapso_hm3"], (0.030 + 0.031) * K, places=6)

    def test_entrega_70_com_autorizada_70_e_colapso_sem_falha_regra(self):
        m = simulador.calcular_metricas_demanda(
            [0.100], [0.070], [0.070], np.array([K]), limite_colapso_deficit_percent=30.0
        )
        self.assertEqual(m["rrv_cumprimento_regra"]["meses_falha"], 0)
        self.assertEqual(m["colapso_operacional"]["meses_colapso"], 1)

    def test_meses_sem_demanda_excluidos_e_episodios_separados(self):
        D = [0.100, 0.100, 0.0, 0.100, 0.100, 0.100]
        A = D
        R = [0.050, 0.090, 0.0, 0.060, 0.065, 0.090]
        c = simulador.calcular_colapso_operacional(D, A, R, np.full(6, K), 30.0)
        self.assertEqual(c["denominador_meses_avaliados"], 5)
        self.assertEqual(c["meses_colapso"], 3)
        self.assertEqual(c["episodios_colapso"], 2)
        self.assertEqual(c["maior_duracao_colapso_meses"], 2)

    def test_colapso_nao_altera_otimizacao_pareto(self):
        ev_sem = [json.loads(e[6:]) for e in op.pareto_generator(op.ParetoPayload(
            reservatorio="Mundaú", durb_m3s=0.25, frac_durb=[1, 1, 0.8, 0.5], frac_dsup=[1, 0.8, 0.5, 0],
            ninicio=7, seed=1, populacao=24, geracoes=6, limite_colapso_deficit_percent=None,
        ))][-1]
        ev_com = [json.loads(e[6:]) for e in op.pareto_generator(op.ParetoPayload(
            reservatorio="Mundaú", durb_m3s=0.25, frac_durb=[1, 1, 0.8, 0.5], frac_dsup=[1, 0.8, 0.5, 0],
            ninicio=7, seed=1, populacao=24, geracoes=6, limite_colapso_deficit_percent=30.0,
        ))][-1]
        self.assertEqual(
            [(s["meses_falha"], s["entregue_hm3"]) for s in ev_sem["solucoes"]],
            [(s["meses_falha"], s["entregue_hm3"]) for s in ev_com["solucoes"]],
        )
        self.assertFalse(ev_sem["solucoes"][0]["indicadores"]["colapso_operacional"]["definido"])
        self.assertTrue(ev_com["solucoes"][0]["indicadores"]["colapso_operacional"]["definido"])


class Item4VolumeMinimoOperacionalTests(unittest.TestCase):
    def test_vol_ini_igual_vol_min_sem_aflu_sem_evap(self):
        s = _serie_sintetica("A", [0.0])
        p = _param_sintetico("1", 20.0, 10.0, 1.0, area_const=0.0, vol_min=10.0)
        saida = simulador.simular_sistema_n([s], [p], "Individual", 0.0)[0]
        self.assertAlmostEqual(float(saida["demanda_atendida"][0]), 0.0, places=12)
        self.assertAlmostEqual(float(saida["armazenamento_final"][0]), 10.0, places=12)
        self.assertEqual(saida["falha"][0], "Sim")
        ind = simulador.indicadores_desempenho(saida)
        self.assertAlmostEqual(ind["deficit_nao_planejado_hm3"], K, places=6)

    def test_evaporacao_pode_reduzir_volume_abaixo_do_minimo_sem_criar_agua(self):
        # Área constante = 1 km², evaporação = 1000 mm = 1 m => evap = 1 hm³
        s = _serie_sintetica("A", [0.0], evap_mm=[1000.0])
        p = _param_sintetico("1", 20.0, 10.0, 1.0, area_const=1.0, vol_min=10.0)
        saida = simulador.simular_sistema_n([s], [p], "Individual", 0.0)[0]
        self.assertAlmostEqual(float(saida["demanda_atendida"][0]), 0.0, places=12)
        self.assertAlmostEqual(float(saida["evaporacao_hm3"][0]), 1.0, places=12)
        self.assertAlmostEqual(float(saida["armazenamento_final"][0]), 9.0, places=12)
        residuo = float(saida["armazenamento_final"][0]) - (10.0 + 0.0 - 0.0 - 1.0 - 0.0)
        self.assertAlmostEqual(residuo, 0.0, places=12)

    def test_vol_ini_abaixo_do_minimo_impede_retirada(self):
        s = _serie_sintetica("A", [0.0])
        p = _param_sintetico("1", 20.0, 8.0, 0.5, vol_min=10.0)
        saida = simulador.simular_sistema_n([s], [p], "Individual", 0.0)[0]
        self.assertAlmostEqual(float(saida["demanda_atendida"][0]), 0.0, places=12)
        self.assertAlmostEqual(float(saida["armazenamento_final"][0]), 8.0, places=12)

    def test_transferencia_serie_respeita_vol_min_doador(self):
        s_rec = _serie_sintetica("Receptor", [0.0])
        s_doa = _serie_sintetica("Doador", [0.0])
        p_rec = _param_sintetico("1", 20.0, 0.0, 0.0, gatilho=50.0, vol_min=0.0)
        p_doa = _param_sintetico("2", 20.0, 12.0, 0.0, vol_min=10.0)
        saidas = simulador.simular_sistema_n([s_rec, s_doa], [p_rec, p_doa], "Série", 5.0)
        # Apenas 2 hm³ disponíveis acima do mínimo operacional do doador
        self.assertAlmostEqual(float(saidas[1]["transferencia_enviada"][0] * K), 2.0, places=9)
        self.assertAlmostEqual(float(saidas[1]["armazenamento_final"][0]), 10.0, places=9)
        self.assertAlmostEqual(float(saidas[0]["armazenamento_final"][0]), 2.0, places=9)

    def test_paralelo_respeita_vol_min(self):
        s1 = _serie_sintetica("R1", [0.0])
        s2 = _serie_sintetica("R2", [0.0])
        p1 = _param_sintetico("1", 20.0, 1.0, 0.0, gatilho=50.0, vol_min=1.0)
        p2 = _param_sintetico("2", 20.0, 11.0, 0.0, vol_min=10.0)
        saidas = simulador.simular_sistema_n(
            [s1, s2], [p1, p2], "Paralelo", 2.0, divisao_parcial_paralelo=True
        )
        # R2 só tem 1 hm³ disponível acima do mínimo de 10 hm³
        self.assertAlmostEqual(float(saidas[1]["armazenamento_final"][0]), 10.0, places=9)
        self.assertAlmostEqual(float(saidas[1]["conjunta_atendida"][0] * K), 1.0, places=9)
        self.assertAlmostEqual(float(saidas[0]["armazenamento_final"][0]), 1.0, places=9)

    def test_propagacao_e_validacao_api_vol_min(self):
        cliente = TestClient(main.app)
        # Rejeita vol_min negativo e acima da capacidade
        for vm in (-1.0, 30.0):
            r = cliente.post("/api/simular", json={
                "reservatorios": [{
                    "nome": "Mundaú", "cod": "61", "capacidade": 21.3, "est_evap": "9",
                    "vol_inicial": 10.65, "demanda": 0.25, "gatilho": 0.0, "volume_minimo_hm3": vm,
                }],
                "modo": "Individual", "vazao_conjunta": 0.0,
                "mes_inicial": "JAN", "ano_inicial": 1911, "mes_final": "DEZ", "ano_final": 1915,
            })
            self.assertEqual(r.status_code, 422, r.text)

        # Permanência reduz com vol_min > 0 e mantém padrão com vol_min = 0
        p0 = cliente.post("/api/vazoes/permanencia", json={
            "reservatorio": "Mundaú", "vol_inicial_percent": 50.0, "volume_minimo_hm3": 0.0,
        }).json()
        p5 = cliente.post("/api/vazoes/permanencia", json={
            "reservatorio": "Mundaú", "vol_inicial_percent": 50.0, "volume_minimo_hm3": 5.0,
        }).json()
        self.assertAlmostEqual(p0["destaques"]["Q100"]["vazao_m3s"], 0.1428, places=3)
        self.assertLess(p5["destaques"]["Q100"]["vazao_m3s"], p0["destaques"]["Q100"]["vazao_m3s"])
        self.assertAlmostEqual(p5["volume_minimo_hm3"], 5.0, places=6)

        # Pareto aceita volume_minimo_hm3 e propaga metadados
        ev = _ler_evento_final(cliente.post("/api/otimizador/pareto", json={
            "reservatorio": "Mundaú", "durb_m3s": 0.25, "frac_durb": [1, 1, 0.8, 0.5],
            "frac_dsup": [1, 0.8, 0.5, 0], "ninicio": 7, "seed": 1,
            "populacao": 20, "geracoes": 5, "volume_minimo_hm3": 3.0,
        }))
        self.assertEqual(ev["status"], "sucesso", ev)
        self.assertAlmostEqual(ev["volume_minimo_hm3"], 3.0, places=6)

    def test_volume_minimo_em_percentual(self):
        cliente = TestClient(main.app)
        mundau = next(r for r in main.listar_reservatorios() if r["CORPO"] == "Mundaú")
        cap = float(mundau["capacidade_hm3"])

        # Rejeita percentual fora de [0, 100]
        r_inv = cliente.post("/api/simular", json={
            "reservatorios": [{
                "nome": "Mundaú", "cod": str(mundau["COD"]), "capacidade": cap,
                "est_evap": str(mundau["Est. Evap."]),
                "vol_inicial": cap * 0.5, "demanda": 0.25, "gatilho": 0.0,
                "volume_minimo_percent": 110.0,
            }],
            "modo": "Individual", "vazao_conjunta": 0.0,
            "mes_inicial": "JAN", "ano_inicial": 2010, "mes_final": "DEZ", "ano_final": 2015,
        })
        self.assertEqual(r_inv.status_code, 422, r_inv.text)

        # Simulador: 10% == cap * 0.1 hm³
        r_pct = cliente.post("/api/simular", json={
            "reservatorios": [{
                "nome": "Mundaú", "cod": str(mundau["COD"]), "capacidade": cap,
                "est_evap": str(mundau["Est. Evap."]),
                "vol_inicial": cap * 0.5, "demanda": 0.25, "gatilho": 0.0,
                "volume_minimo_percent": 10.0,
            }],
            "modo": "Individual", "vazao_conjunta": 0.0,
            "mes_inicial": "JAN", "ano_inicial": 1911, "mes_final": "DEZ", "ano_final": 2021,
        }).json()
        r_hm3 = cliente.post("/api/simular", json={
            "reservatorios": [{
                "nome": "Mundaú", "cod": str(mundau["COD"]), "capacidade": cap,
                "est_evap": str(mundau["Est. Evap."]),
                "vol_inicial": cap * 0.5, "demanda": 0.25, "gatilho": 0.0,
                "volume_minimo_hm3": cap * 0.10,
            }],
            "modo": "Individual", "vazao_conjunta": 0.0,
            "mes_inicial": "JAN", "ano_inicial": 1911, "mes_final": "DEZ", "ano_final": 2021,
        }).json()
        self.assertAlmostEqual(r_pct["resultados"][0]["volume_minimo_hm3"], cap * 0.10, places=5)
        self.assertEqual(
            r_pct["resultados"][0]["indicadores"]["meses_falha"],
            r_hm3["resultados"][0]["indicadores"]["meses_falha"],
        )

        # Permanência: 10% == cap * 0.1 hm³
        p_pct = cliente.post("/api/vazoes/permanencia", json={
            "reservatorio": "Mundaú", "vol_inicial_percent": 50.0, "volume_minimo_percent": 10.0,
        }).json()
        p_hm3 = cliente.post("/api/vazoes/permanencia", json={
            "reservatorio": "Mundaú", "vol_inicial_percent": 50.0, "volume_minimo_hm3": cap * 0.10,
        }).json()
        self.assertAlmostEqual(p_pct["destaques"]["Q100"]["vazao_m3s"], p_hm3["destaques"]["Q100"]["vazao_m3s"], places=6)

        # Pareto: 10%
        ev_par = _ler_evento_final(cliente.post("/api/otimizador/pareto", json={
            "reservatorio": "Mundaú", "durb_m3s": 0.25, "frac_durb": [1, 1, 0.8, 0.5],
            "frac_dsup": [1, 0.8, 0.5, 0], "ninicio": 7, "seed": 1,
            "populacao": 20, "geracoes": 5, "volume_minimo_percent": 10.0,
        }))
        self.assertEqual(ev_par["status"], "sucesso", ev_par)
        self.assertAlmostEqual(ev_par["volume_minimo_percent_capacidade"], 10.0, places=3)

        # Multi-reservatório PSO: 10% no receptor
        ev_mp = _ler_evento_final(cliente.post("/api/otimizador/multi/simular", json={
            "cenario_id": "vm-pct-multi", "modo": "Série", "vazao_conjunta_m3s": 0.5,
            "atendimento_transferencia": 100.0,
            "reservatorios": [
                {"nome": "Quixeramobim", "demanda_m3s": 0.342, "vol_inicial_percent": 50.0, "gatilho_percent": 30.0, "volume_minimo_percent": 10.0},
                {"nome": "Fogareiro", "demanda_m3s": 0.272, "vol_inicial_percent": 50.0, "gatilho_percent": 0.0, "volume_minimo_percent": 5.0},
            ],
            "prob": 0.25, "iters": 10, "ninicio": 7, "mes_inicio": 1, "ano_inicio": 1980,
            "mes_fim": 12, "ano_fim": 2019, "frac_durb": [1.0, 0.9, 0.7, 0.5],
            "garantia_req": [0.90, 0.95, 0.98, 1.0], "quantidade_faixas": 4,
        }))
        self.assertEqual(ev_mp["status"], "sucesso", ev_mp)
        self.assertAlmostEqual(ev_mp["reservatorios"][0]["volume_minimo_percent_capacidade"], 10.0, places=3)
        self.assertAlmostEqual(ev_mp["reservatorios"][1]["volume_minimo_percent_capacidade"], 5.0, places=3)


class Item5CalendarioCivilTests(unittest.TestCase):
    def test_fatores_jan_fev_mar_ano_comum_e_bissexto(self):
        # Ano comum (2023): 31, 28, 31
        dias_23, fat_23 = simulador.fatores_hm3_por_m3s([2023, 2023, 2023], [1, 2, 3], "civil_real")
        np.testing.assert_array_equal(dias_23, [31.0, 28.0, 31.0])
        np.testing.assert_allclose(fat_23, [2.6784, 2.4192, 2.6784], atol=1e-12)

        # Ano bissexto (2024): 31, 29, 31
        dias_24, fat_24 = simulador.fatores_hm3_por_m3s([2024, 2024, 2024], [1, 2, 3], "civil_real")
        np.testing.assert_array_equal(dias_24, [31.0, 29.0, 31.0])
        np.testing.assert_allclose(fat_24, [2.6784, 2.5056, 2.6784], atol=1e-12)

        # Confere conversão na simulação com 1 m³/s constante
        s_23 = _serie_sintetica("A", [1.0, 1.0, 1.0], anos=[2023, 2023, 2023], meses_num=[1, 2, 3])
        s_24 = _serie_sintetica("A", [1.0, 1.0, 1.0], anos=[2024, 2024, 2024], meses_num=[1, 2, 3])
        p = _param_sintetico("1", 50.0, 0.0, 0.0)
        out_23 = simulador.simular_sistema_n([s_23], [p], "Individual", 0.0, calendario_meses="civil_real")[0]
        out_24 = simulador.simular_sistema_n([s_24], [p], "Individual", 0.0, calendario_meses="civil_real")[0]
        np.testing.assert_allclose(out_23["armazenamento_final"], np.cumsum([2.6784, 2.4192, 2.6784]), atol=1e-12)
        np.testing.assert_allclose(out_24["armazenamento_final"], np.cumsum([2.6784, 2.5056, 2.6784]), atol=1e-12)
        np.testing.assert_array_equal(out_23["dias_mes"], [31.0, 28.0, 31.0])
        np.testing.assert_array_equal(out_24["dias_mes"], [31.0, 29.0, 31.0])

    def test_inicio_fora_de_janeiro_balanco_evap_e_transferencia(self):
        # Jul/2023 a Jun/2024 (inclui fev/2024 bissexto => 366 dias no ano)
        anos = [2023] * 6 + [2024] * 6
        meses_num = list(range(7, 13)) + list(range(1, 7))
        evap_mm = np.full(12, 150.0)  # 150 mm/mês = 0.15 m/mês, NÃO deve ser multiplicado por dias
        area_km2 = 2.0
        s_rec = _serie_sintetica("Rec", np.full(12, 0.2), anos=anos, meses_num=meses_num, evap_mm=evap_mm)
        s_doa = _serie_sintetica("Doa", np.full(12, 0.5), anos=anos, meses_num=meses_num, evap_mm=evap_mm)
        p_rec = _param_sintetico("1", 50.0, 5.0, 0.4, gatilho=80.0, area_const=area_km2)
        p_doa = _param_sintetico("2", 50.0, 25.0, 0.1, area_const=area_km2)

        saidas = simulador.simular_sistema_n(
            [s_rec, s_doa], [p_rec, p_doa], "Série", 0.3, calendario_meses="civil_real"
        )
        _, fatores = simulador.fatores_hm3_por_m3s(anos, meses_num, "civil_real")
        self.assertAlmostEqual(float(np.sum(saidas[0]["dias_mes"])), 366.0, places=9)

        for saida, serie in zip(saidas, (s_rec, s_doa)):
            # Evaporação mensal = área (2 km²) * lâmina (0.15 m) = 0.30 hm³, independente da duração do mês
            np.testing.assert_allclose(saida["evaporacao_hm3"], np.full(12, area_km2 * 0.15), atol=1e-12)
            # Balanço de massa mensal e anual (retirada_total já inclui transferencia_enviada)
            aflu_hm3 = serie["vazoes_m3s"] * fatores
            ret_hm3 = saida["retirada_total"] * fatores
            tr_rec_hm3 = saida["transferencia_recebida"] * fatores
            res_mensal = saida["armazenamento_final"] - (
                saida["armazenamento_inicial"] + aflu_hm3 + tr_rec_hm3
                - ret_hm3 - saida["evaporacao_hm3"] - saida["vertimento_hm3"]
            )
            self.assertLess(float(np.max(np.abs(res_mensal))), 1e-9)
            delta_anual = float(saida["armazenamento_final"][-1] - saida["armazenamento_inicial"][0])
            fluxo_anual = float(np.sum(
                aflu_hm3 + tr_rec_hm3 - ret_hm3 - saida["evaporacao_hm3"] - saida["vertimento_hm3"]
            ))
            self.assertLess(abs(delta_anual - fluxo_anual), 1e-9)

        # Conservação da transferência entre doador e receptor
        np.testing.assert_allclose(
            saidas[0]["transferencia_recebida"] * fatores,
            saidas[1]["transferencia_enviada"] * fatores,
            atol=1e-12,
        )
        self.assertGreater(float(np.sum(saidas[0]["transferencia_recebida"])), 0.0)

    def test_padrao_30_preserva_referencia_e_civil_real_nos_endpoints(self):
        cliente = TestClient(main.app)

        # Rejeita calendário inválido
        r_inv = cliente.post("/api/simular", json={
            "reservatorios": [{
                "nome": "Mundaú", "cod": "61", "capacidade": 21.3, "est_evap": "9",
                "vol_inicial": 10.65, "demanda": 0.25, "gatilho": 0.0,
            }],
            "modo": "Individual", "vazao_conjunta": 0.0, "calendario_meses": "invalido",
            "mes_inicial": "JAN", "ano_inicial": 1911, "mes_final": "DEZ", "ano_final": 1915,
        })
        self.assertEqual(r_inv.status_code, 422, r_inv.text)

        # padrao_30 reproduz Mundaú (1911-2021, 50% vol_ini, 250 L/s): 142 falhas e Q100 ~ 142.8 L/s
        mundau_info = next(r for r in main.listar_reservatorios() if r["CORPO"] == "Mundaú")
        cap_m = float(mundau_info["capacidade_hm3"])
        r_sim_30 = cliente.post("/api/simular", json={
            "reservatorios": [{
                "nome": "Mundaú", "cod": str(mundau_info["COD"]), "capacidade": cap_m,
                "est_evap": str(mundau_info["Est. Evap."]),
                "vol_inicial": cap_m * 0.5, "demanda": 0.25, "gatilho": 0.0,
            }],
            "modo": "Individual", "vazao_conjunta": 0.0, "calendario_meses": "padrao_30",
            "mes_inicial": "JAN", "ano_inicial": 1911, "mes_final": "DEZ", "ano_final": 2021,
        })
        self.assertEqual(r_sim_30.status_code, 200, r_sim_30.text)
        j30 = r_sim_30.json()
        self.assertEqual(j30["calendario_meses"], "padrao_30")
        self.assertEqual(j30["resultados"][0]["indicadores"]["meses_falha"], 142)

        # civil_real em /api/simular
        r_sim_cal = cliente.post("/api/simular", json={
            "reservatorios": [{
                "nome": "Mundaú", "cod": "61", "capacidade": 21.3, "est_evap": "9",
                "vol_inicial": 10.65, "demanda": 0.25, "gatilho": 0.0,
            }],
            "modo": "Individual", "vazao_conjunta": 0.0, "calendario_meses": "civil_real",
            "mes_inicial": "JAN", "ano_inicial": 2023, "mes_final": "DEZ", "ano_final": 2024,
        })
        self.assertEqual(r_sim_cal.status_code, 200, r_sim_cal.text)
        jcal = r_sim_cal.json()
        self.assertEqual(jcal["calendario_meses"], "civil_real")
        dados = jcal["resultados"][0]["dados"]
        self.assertEqual([d["Dias no Mês"] for d in dados[:3]], [31, 28, 31])
        self.assertEqual([d["Dias no Mês"] for d in dados[12:15]], [31, 29, 31])

        # /api/vazoes/permanencia
        p30 = cliente.post("/api/vazoes/permanencia", json={
            "reservatorio": "Mundaú", "vol_inicial_percent": 50.0, "calendario_meses": "padrao_30",
        }).json()
        pcal = cliente.post("/api/vazoes/permanencia", json={
            "reservatorio": "Mundaú", "vol_inicial_percent": 50.0, "calendario_meses": "civil_real",
        }).json()
        self.assertAlmostEqual(p30["destaques"]["Q100"]["vazao_m3s"], 0.1428, places=3)
        self.assertEqual(pcal["calendario_meses"], "civil_real")
        self.assertGreater(pcal["destaques"]["Q100"]["vazao_m3s"], 0.0)

        # /api/otimizador/simular (PSO)
        ev_pso = _ler_evento_final(cliente.post("/api/otimizador/simular", json={
            "reservatorio": "Mundaú", "durb_m3s": 0.25, "dsupl_m3s": 0.0, "frac_durb": [1, 1, 0.8, 0.5],
            "frac_dsup": [1, 0.8, 0.5, 0], "garantia_req": [0.90, 0.95, 0.98, 1.0],
            "ninicio": 7, "iters": 10, "ano_inicio": 1980, "ano_fim": 2021,
            "calendario_meses": "civil_real",
        }))
        self.assertEqual(ev_pso["status"], "sucesso", ev_pso)
        self.assertEqual(ev_pso["calendario_meses"], "civil_real")
        self.assertEqual(ev_pso["simulacao_historica"][0]["Dias no Mês"], 31)

        # /api/otimizador/pareto (NSGA-II)
        ev_par = _ler_evento_final(cliente.post("/api/otimizador/pareto", json={
            "reservatorio": "Mundaú", "durb_m3s": 0.25, "frac_durb": [1, 1, 0.8, 0.5],
            "frac_dsup": [1, 0.8, 0.5, 0], "ninicio": 7, "seed": 1,
            "populacao": 20, "geracoes": 5, "ano_inicio": 1980, "ano_fim": 2021,
            "calendario_meses": "civil_real",
        }))
        self.assertEqual(ev_par["status"], "sucesso", ev_par)
        self.assertEqual(ev_par["calendario_meses"], "civil_real")

        # /api/otimizador/multi/simular e /api/otimizador/multi/pareto
        base_multi = {
            "cenario_id": "cal-multi",
            "modo": "Série",
            "vazao_conjunta_m3s": 0.5,
            "atendimento_transferencia": 100.0,
            "reservatorios": [
                {"nome": "Quixeramobim", "demanda_m3s": 0.342, "vol_inicial_percent": 50.0, "gatilho_percent": 30.0},
                {"nome": "Fogareiro", "demanda_m3s": 0.272, "vol_inicial_percent": 50.0, "gatilho_percent": 0.0},
            ],
            "prob": 0.25, "ninicio": 7, "mes_inicio": 1, "ano_inicio": 1980, "mes_fim": 12, "ano_fim": 2019,
            "frac_durb": [1.0, 0.9, 0.7, 0.5], "quantidade_faixas": 4, "calendario_meses": "civil_real",
        }
        ev_mp = _ler_evento_final(cliente.post("/api/otimizador/multi/simular", json={
            **base_multi, "iters": 10, "garantia_req": [0.90, 0.95, 0.98, 1.0],
        }))
        self.assertEqual(ev_mp["status"], "sucesso", ev_mp)
        self.assertEqual(ev_mp["calendario_meses"], "civil_real")

        ev_mpar = _ler_evento_final(cliente.post("/api/otimizador/multi/pareto", json={
            **base_multi, "populacao": 20, "geracoes": 5, "seed": 1,
        }))
        self.assertEqual(ev_mpar["status"], "sucesso", ev_mpar)
        self.assertEqual(ev_mpar["calendario_meses"], "civil_real")


class Item6RelatorioPdfTests(unittest.TestCase):
    def test_pdf_com_novos_metadados_e_indicadores(self):
        cliente = TestClient(main.app)
        mundau = next(r for r in main.listar_reservatorios() if r["CORPO"] == "Mundaú")
        cap = float(mundau["capacidade_hm3"])
        r_sim = cliente.post("/api/simular", json={
            "reservatorios": [{
                "nome": "Mundaú", "cod": str(mundau["COD"]), "capacidade": cap,
                "est_evap": str(mundau["Est. Evap."]),
                "vol_inicial": cap * 0.5, "demanda": 0.25, "gatilho": 0.0,
                "volume_minimo_hm3": 2.0,
            }],
            "modo": "Individual", "vazao_conjunta": 0.0,
            "calendario_meses": "civil_real",
            "limite_colapso_deficit_percent": 30.0,
            "mes_inicial": "JAN", "ano_inicial": 2010, "mes_final": "DEZ", "ano_final": 2020,
        })
        self.assertEqual(r_sim.status_code, 200, r_sim.text)
        dados = r_sim.json()
        r_pdf = cliente.post("/api/relatorio/pdf", json={
            "meta": {
                "titulo": "Mundaú",
                "modo": "Individual",
                "periodo": "JAN/2010-DEZ/2020",
                "cenario_hidrologico": "Série histórica",
                "usar_niveis_meta": False,
                "calendario_meses": "civil_real",
                "limite_colapso_deficit_percent": 30.0,
                "volumes_minimos_resumo": "Mundaú: 2,00 hm³",
            },
            "resultados": dados["resultados"],
            "indicadores_sistema": dados["indicadores_sistema"],
            "graficos_png": [],
        })
        self.assertEqual(r_pdf.status_code, 200, r_pdf.text)
        self.assertTrue(r_pdf.content.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
