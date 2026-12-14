"""Testes da otimização multi-reservatório (PSO e NSGA-II, Série e Paralelo)."""
import json
import unittest

from fastapi.testclient import TestClient

from main import app

MESES = ["JAN", "FEV", "MAR", "ABR", "MAI", "JUN", "JUL", "AGO", "SET", "OUT", "NOV", "DEZ"]


def _ler_evento_final(resp):
    ultimo = None
    for linha in resp.text.splitlines():
        if linha.startswith("data: "):
            evento = json.loads(linha[6:])
            if evento.get("status") in ("sucesso", "erro"):
                ultimo = evento
    return ultimo


def _curvas_para_plano(matriz_curvas, frac_durb, nomes):
    # matriz_curvas vem do topo (Alerta) para baixo (Seca Severa);
    # simulador espera da mais severa para cima + Normal (100%).
    faixas = []
    n_curvas = len(matriz_curvas)
    for k in range(n_curvas - 1, -1, -1):
        rac = round((1.0 - float(frac_durb[k + 1])) * 100.0, 6)
        faixa = {"Faixa": nomes[k + 1], "Racionamento": rac}
        for m_idx, mes in enumerate(MESES):
            faixa[mes] = float(matriz_curvas[k][m_idx]) * 100.0
        faixas.append(faixa)
    faixas.append({
        "Faixa": nomes[0],
        "Racionamento": round((1.0 - float(frac_durb[0])) * 100.0, 6),
        **{mes: 100.0 for mes in MESES},
    })
    return faixas


class TestOtimizadorMulti(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_limites_comuns_multi(self):
        r = self.client.post(
            "/api/otimizador/multi/limites",
            json={"reservatorios": ["Quixeramobim", "Fogareiro"]},
        )
        self.assertEqual(r.status_code, 200, r.text)
        dados = r.json()
        self.assertEqual(dados["status"], "limites")
        self.assertGreaterEqual(dados["meses_comuns"], 24)
        self.assertLessEqual(dados["ano_min"], dados["ano_max"])

    def test_pso_multi_serie_bate_com_simulador(self):
        frac = [1.0, 0.9, 0.7, 0.5]
        r = self.client.post(
            "/api/otimizador/multi/simular",
            json={
                "cenario_id": "teste-serie-pso",
                "modo": "Série",
                "vazao_conjunta_m3s": 0.5,
                "atendimento_transferencia": 100.0,
                "reservatorios": [
                    {"nome": "Quixeramobim", "demanda_m3s": 0.342, "vol_inicial_percent": 50.0, "gatilho_percent": 30.0},
                    {"nome": "Fogareiro", "demanda_m3s": 0.272, "vol_inicial_percent": 50.0, "gatilho_percent": 0.0},
                ],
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
        self.assertEqual(r.status_code, 200, r.text)
        res = _ler_evento_final(r)
        self.assertIsNotNone(res)
        self.assertEqual(res["status"], "sucesso", res)
        self.assertTrue(res["multi"])
        self.assertEqual(len(res["reservatorios"]), 2)
        for item in res["reservatorios"]:
            self.assertEqual(len(item["matriz_curvas"]), 3)
            self.assertEqual(len(item["matriz_curvas"][0]), 12)
            self.assertEqual(len(item["volumes_historicos"]), 600)

        # Confere aderência com /api/simular usando exatamente as curvas otimizadas
        sim_payload = {
            "reservatorios": [
                {
                    "nome": item["nome"],
                    "cod": item["cod"],
                    "capacidade": item["capacidade_hm3"],
                    "est_evap": item["est_evap"],
                    "vol_inicial": item["capacidade_hm3"] * (item["vol_inicial_percent"] / 100.0),
                    "demanda": item["demanda_m3s"],
                    "gatilho": item["gatilho_percent"],
                    "plano_secas_custom": _curvas_para_plano(item["matriz_curvas"], frac, res["faixas_nomes"]),
                }
                for item in res["reservatorios"]
            ],
            "modo": "Série",
            "vazao_conjunta": 0.5,
            "atendimento_transferencia": 100.0,
            "usar_niveis_meta": True,
            "mes_inicial": "JAN",
            "ano_inicial": 1911,
            "mes_final": "DEZ",
            "ano_final": 1960,
        }
        r_sim = self.client.post("/api/simular", json=sim_payload)
        self.assertEqual(r_sim.status_code, 200, r_sim.text)
        sim_res = r_sim.json()["resultados"]
        for i, item in enumerate(res["reservatorios"]):
            self.assertEqual(sim_res[i]["indicadores"]["meses_falha"], item["meses_falha"])

    def test_pareto_multi_paralelo_bate_com_simulador(self):
        frac = [1.0, 0.9, 0.7, 0.5]
        r = self.client.post(
            "/api/otimizador/multi/pareto",
            json={
                "cenario_id": "teste-paralelo-pareto",
                "modo": "Paralelo",
                "vazao_conjunta_m3s": 0.12,
                "divisao_parcial_paralelo": True,
                "reservatorios": [
                    {"nome": "Carnaubal", "demanda_m3s": 0.05, "vol_inicial_percent": 50.0, "gatilho_percent": 30.0},
                    {"nome": "Barragem do Batalhão", "demanda_m3s": 0.02, "vol_inicial_percent": 50.0, "gatilho_percent": 0.0},
                ],
                "prob": 0.25,
                "ninicio": 7,
                "mes_inicio": 1,
                "ano_inicio": 1911,
                "mes_fim": 12,
                "ano_fim": 1960,
                "frac_durb": frac,
                "quantidade_faixas": 4,
                "largura_minima": 0.03,
                "populacao": 24,
                "geracoes": 6,
                "seed": 1,
            },
        )
        self.assertEqual(r.status_code, 200, r.text)
        res = _ler_evento_final(r)
        self.assertIsNotNone(res)
        self.assertEqual(res["status"], "sucesso", res)
        self.assertEqual(res["metodo"], "nsga2")
        self.assertGreater(len(res["solucoes"]), 0)
        sol = res["solucoes"][res["destaques"]["equilibrio"]]
        self.assertEqual(len(sol["reservatorios"]), 2)

        # Confere aderência da solução de equilíbrio com /api/simular
        sim_payload = {
            "reservatorios": [
                {
                    "nome": item["nome"],
                    "cod": item["cod"],
                    "capacidade": item["capacidade_hm3"],
                    "est_evap": item["est_evap"],
                    "vol_inicial": item["capacidade_hm3"] * (item["vol_inicial_percent"] / 100.0),
                    "demanda": item["demanda_m3s"],
                    "gatilho": item["gatilho_percent"],
                    "plano_secas_custom": _curvas_para_plano(item["matriz_curvas"], frac, res["faixas_nomes"]),
                }
                for item in sol["reservatorios"]
            ],
            "modo": "Paralelo",
            "vazao_conjunta": 0.12,
            "divisao_parcial_paralelo": True,
            "usar_niveis_meta": True,
            "mes_inicial": "JAN",
            "ano_inicial": 1911,
            "mes_final": "DEZ",
            "ano_final": 1960,
        }
        r_sim = self.client.post("/api/simular", json=sim_payload)
        self.assertEqual(r_sim.status_code, 200, r_sim.text)
        sim_res = r_sim.json()["resultados"]
        for i, item in enumerate(sol["reservatorios"]):
            self.assertEqual(sim_res[i]["indicadores"]["meses_falha"], item["meses_falha"])

    def test_pareto_multi_serie_quixeramobim_fogareiro_viavel(self):
        r = self.client.post(
            "/api/otimizador/multi/pareto",
            json={
                "cenario_id": "teste-serie-qf",
                "modo": "Série",
                "vazao_conjunta_m3s": 0.5,
                "atendimento_transferencia": 100.0,
                "reservatorios": [
                    {"nome": "Quixeramobim", "demanda_m3s": 0.342, "vol_inicial_percent": 50.0, "gatilho_percent": 30.0},
                    {"nome": "Fogareiro", "demanda_m3s": 0.272, "vol_inicial_percent": 50.0, "gatilho_percent": 0.0},
                ],
                "prob": 0.25,
                "ninicio": 7,
                "mes_inicio": 1,
                "ano_inicio": 1911,
                "mes_fim": 12,
                "ano_fim": 2021,
                "frac_durb": [1.0, 1.0, 0.8, 0.5],
                "quantidade_faixas": 4,
                "largura_minima": 0.05,
                "populacao": 30,
                "geracoes": 10,
                "seed": 1,
            },
        )
        self.assertEqual(r.status_code, 200, r.text)
        res = _ler_evento_final(r)
        self.assertEqual(res["status"], "sucesso", res)
        self.assertGreater(len(res["solucoes"]), 0)

    def test_pso_multi_garantias_e_limites_por_reservatorio(self):
        r = self.client.post(
            "/api/otimizador/multi/simular",
            json={
                "cenario_id": "teste-multi-garantias-indep",
                "modo": "Série",
                "vazao_conjunta_m3s": 0.5,
                "atendimento_transferencia": 100.0,
                "reservatorios": [
                    {
                        "nome": "Quixeramobim",
                        "demanda_m3s": 0.342,
                        "vol_inicial_percent": 50.0,
                        "gatilho_percent": 30.0,
                        "frac_durb": [1.0, 0.9, 0.7, 0.4],
                        "garantia_req": [0.92, 0.96, 0.99, 1.0],
                    },
                    {
                        "nome": "Fogareiro",
                        "demanda_m3s": 0.272,
                        "vol_inicial_percent": 50.0,
                        "gatilho_percent": 0.0,
                        "frac_durb": [1.0, 0.85, 0.6, 0.25],
                        "garantia_req": [0.85, 0.92, 0.97, 1.0],
                    },
                ],
                "prob": 0.25,
                "iters": 10,
                "ninicio": 7,
                "mes_inicio": 1,
                "ano_inicio": 1911,
                "mes_fim": 12,
                "ano_fim": 1960,
                "frac_durb": [1.0, 0.9, 0.7, 0.4],
                "garantia_req": [0.92, 0.96, 0.99, 1.0],
                "quantidade_faixas": 4,
                "nivel_min": 0.15,
                "nivel_max": 0.85,
                "largura_minima": 0.03,
                "seed": 1,
            },
        )
        self.assertEqual(r.status_code, 200, r.text)
        res = _ler_evento_final(r)
        self.assertEqual(res["status"], "sucesso", res)
        self.assertEqual(res["reservatorios"][0]["garantias_requeridas"], [0.92, 0.96, 0.99, 1.0])
        self.assertEqual(res["reservatorios"][1]["garantias_requeridas"], [0.85, 0.92, 0.97, 1.0])
        self.assertEqual(res["reservatorios"][1]["frac_durb"], [1.0, 0.85, 0.6, 0.25])
        self.assertEqual(len(res["reservatorios"][0]["garantias_obtidas"]), 4)
        self.assertEqual(len(res["reservatorios"][1]["garantias_obtidas"]), 4)

    def test_validacao_minimo_dois_reservatorios(self):
        r = self.client.post(
            "/api/otimizador/multi/simular",
            json={
                "modo": "Série",
                "reservatorios": [{"nome": "Quixeramobim", "demanda_m3s": 0.1}],
                "frac_durb": [1.0, 0.5],
                "garantia_req": [0.9, 1.0],
                "quantidade_faixas": 2,
                "iters": 5,
            },
        )
        res = _ler_evento_final(r)
        self.assertEqual(res["status"], "erro")
        self.assertIn("2 a 4", res["mensagem"])


if __name__ == "__main__":
    unittest.main()
