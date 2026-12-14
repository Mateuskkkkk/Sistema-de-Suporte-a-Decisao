"""Os 12 casos controlados de verificação do TCC sobre `simular_sistema_n`.

Verificam conservação de massa, demanda isolada, evaporação com área constante,
vertimento, falha por falta de volume, racionamento por faixas, fronteira de
nível meta e situações de borda dos modos Série e Paralelo.
"""
import unittest

import numpy as np

import simulador

K = simulador.HM3_POR_M3S
MESES = simulador.MESES
TOL = 1e-12


def _serie(n, q=0.0, evap_mm=0.0):
    meses = [MESES[i % 12] for i in range(n)]
    return {
        "datas": [f"2000-{(i % 12) + 1:02d}" for i in range(n)],
        "meses": meses,
        "meses_num": np.array([(i % 12) + 1 for i in range(n)]),
        "vazoes_m3s": np.full(n, float(q)),
        "evaporacao_mm": np.full(n, float(evap_mm)),
    }


def _par(cap, v0, dem, gat=0.0, regras=None, area=1.0, cod="X"):
    return {
        "cod": cod,
        "cav_vol": np.array([0.0, 2.0 * cap]),
        "cav_area": np.array([area, area]),
        "regras_secas": regras or {},
        "nome_faixa_normal": "Normal",
        "capacidade": float(cap),
        "vol_ini": float(v0),
        "demanda_nominal": float(dem),
        "gatilho": float(gat),
    }


def _erro_massa(saida):
    esperado = (
        saida["armazenamento_inicial"]
        + (saida["transferencia_recebida"] - saida["transferencia_enviada"]) * K
        - saida["demanda_atendida"] * K
        - saida["evaporacao_hm3"]
        - saida["vertimento_hm3"]
    )
    return float(np.abs(saida["armazenamento_final"] - esperado).max())


class CasosControladosTccTests(unittest.TestCase):
    def test_01_volume_constante(self):
        s = simulador.simular_sistema_n([_serie(12)], [_par(10, 5, 0)], "Individual", 0)[0]
        self.assertLess(float(np.abs(s["armazenamento_final"] - 5.0).max()), TOL)

    def test_02_demanda_isolada(self):
        s = simulador.simular_sistema_n([_serie(12)], [_par(10, 5, 0.1)], "Individual", 0)[0]
        esperado = 5.0 - 0.2592 * np.arange(1, 13)
        self.assertLess(float(np.abs(s["armazenamento_final"] - esperado).max()), TOL)

    def test_03_evaporacao_area_constante(self):
        s = simulador.simular_sistema_n([_serie(1, evap_mm=200)], [_par(10, 5, 0, area=1.0)], "Individual", 0)[0]
        self.assertAlmostEqual(float(s["evaporacao_hm3"][0]), 0.2, delta=TOL)
        self.assertAlmostEqual(float(s["armazenamento_final"][0]), 4.8, delta=TOL)

    def test_04_vertimento(self):
        s = simulador.simular_sistema_n([_serie(3, q=1.0)], [_par(10, 10, 0)], "Individual", 0)[0]
        self.assertTrue(np.allclose(s["vertimento_hm3"], 2.592, atol=TOL))
        self.assertTrue(np.allclose(s["armazenamento_final"], 10.0, atol=TOL))

    def test_05_falha_por_falta_de_volume(self):
        s = simulador.simular_sistema_n([_serie(3)], [_par(10, 0.5, 0.1)], "Individual", 0)[0]
        r = s["demanda_atendida"] * K
        self.assertTrue(np.allclose(r, [0.2592, 0.2408, 0.0], atol=TOL))
        self.assertEqual(list(s["falha"]), ["Não", "Sim", "Sim"])
        self.assertGreaterEqual(float(s["armazenamento_final"].min()), 0.0)

    def test_06_aplicacao_de_racionamento(self):
        regras = {m: [(20.0, 80.0, "Seca Severa"), (40.0, 50.0, "Seca"), (60.0, 20.0, "Alerta")] for m in MESES}
        for v0, estado, rac in [(7, "Normal", 0), (5, "Alerta", 20), (3, "Seca", 50), (1, "Seca Severa", 80)]:
            s = simulador.simular_sistema_n([_serie(1)], [_par(10, v0, 0.1, regras=regras)], "Individual", 0)[0]
            self.assertEqual(s["modo_operacao"][0], estado)
            self.assertAlmostEqual(float(s["demanda_atendida"][0]), 0.1 * (1.0 - rac / 100.0), delta=TOL)

    def test_07_fronteira_de_nivel_meta(self):
        regras = {m: [(20.0, 80.0, "Seca Severa"), (40.0, 50.0, "Seca"), (60.0, 20.0, "Alerta")] for m in MESES}
        for pct, estado in [(60.0 - 1e-6, "Alerta"), (60.0, "Alerta"), (60.0 + 1e-6, "Normal")]:
            s = simulador.simular_sistema_n([_serie(1)], [_par(10, pct / 10.0, 0.0, regras=regras)], "Individual", 0)[0]
            self.assertEqual(s["modo_operacao"][0], estado)

    def test_08_ativacao_de_transferencia_serie(self):
        s = simulador.simular_sistema_n(
            [_serie(4), _serie(4)],
            [_par(10, 3.5, 0.2, gat=30, cod="A"), _par(50, 40, 0.0, cod="B")],
            "Série",
            0.1,
        )
        rec = s[0]["transferencia_recebida"]
        self.assertLess(abs(float(rec[0])), TOL)
        self.assertTrue(np.allclose(rec[1:], 0.1, atol=TOL))
        self.assertTrue(np.allclose(s[1]["transferencia_enviada"], rec, atol=TOL))
        for saida in s:
            self.assertLess(_erro_massa(saida), TOL)

    def test_09_redistribuicao_demanda_conjunta_paralelo(self):
        s = simulador.simular_sistema_n(
            [_serie(5), _serie(5)],
            [_par(10, 2.5, 0.0, gat=20, cod="A"), _par(10, 8, 0.0, cod="B")],
            "Paralelo",
            0.1,
        )
        resp = ["R1" if s[0]["demanda_atendida"][t] > 0 else "R2" for t in range(5)]
        self.assertEqual(resp, ["R1", "R1", "R2", "R2", "R2"])

    def test_10_transferencia_limitada_pelo_fornecedor(self):
        s = simulador.simular_sistema_n(
            [_serie(2), _serie(2)],
            [_par(10, 2.0, 0.0, gat=30, cod="A"), _par(50, 0.1, 0.0, cod="B")],
            "Série",
            0.1,
        )
        env = s[1]["transferencia_enviada"] * K
        self.assertTrue(np.allclose(env, [0.1, 0.0], atol=TOL))
        self.assertLess(abs(float(s[1]["armazenamento_final"][-1])), TOL)
        self.assertAlmostEqual(float(s[0]["armazenamento_final"][-1]), 2.1, delta=TOL)
        for saida in s:
            self.assertLess(_erro_massa(saida), TOL)

    def test_11_transferencia_com_vertimento_no_receptor(self):
        s = simulador.simular_sistema_n(
            [_serie(2), _serie(2)],
            [_par(1.0, 0.2, 0.0, gat=30, cod="A"), _par(50, 40, 0.0, cod="B")],
            "Série",
            1.0,
        )
        self.assertAlmostEqual(float(s[1]["transferencia_enviada"][0] * K), 2.592, delta=TOL)
        self.assertLess(abs(float(s[1]["transferencia_enviada"][1])), TOL)
        self.assertAlmostEqual(float(s[0]["armazenamento_final"][0]), 1.0, delta=TOL)
        self.assertAlmostEqual(float(s[0]["vertimento_hm3"][0]), 1.792, delta=TOL)
        self.assertAlmostEqual(float(s[1]["armazenamento_final"][0]), 37.408, delta=TOL)
        for saida in s:
            self.assertLess(_erro_massa(saida), TOL)

    def test_12_paralelo_segunda_unidade_sem_volume(self):
        s = simulador.simular_sistema_n(
            [_serie(3), _serie(3)],
            [_par(10, 0.3, 0.0, gat=20, cod="A"), _par(10, 0.1, 0.0, cod="B")],
            "Paralelo",
            0.1,
        )
        r1 = s[0]["demanda_atendida"] * K
        r2 = s[1]["demanda_atendida"] * K
        self.assertTrue(np.allclose(r1, [0.2592, 0.0408, 0.0], atol=TOL))
        self.assertEqual(list(s[0]["falha"]), ["Não", "Sim", "Sim"])
        self.assertLess(abs(float(r2.sum())), TOL)
        self.assertAlmostEqual(float(s[1]["armazenamento_final"][-1]), 0.1, delta=TOL)


if __name__ == "__main__":
    unittest.main()
