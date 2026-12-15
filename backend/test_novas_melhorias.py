"""Testes automatizados das melhorias 5, 8, 10, 11 e 12."""
import base64
import io
import unittest

import numpy as np
import openpyxl
from fastapi.testclient import TestClient

import main
import simulador

K = simulador.HM3_POR_M3S
MESES = simulador.MESES


def _serie(n, q=0.0, evap_mm=0.0):
    return {
        "datas": [f"2020-{(i % 12) + 1:02d}" for i in range(n)],
        "meses": [MESES[i % 12] for i in range(n)],
        "meses_num": np.array([(i % 12) + 1 for i in range(n)]),
        "vazoes_m3s": np.full(n, float(q)),
        "evaporacao_mm": np.full(n, float(evap_mm)),
    }


def _par(cap, v0, dem, gat=0.0, regras=None, fonte=0.0, modo_fonte="falha", cod="X"):
    return {
        "cod": cod,
        "cav_vol": np.array([0.0, 2.0 * cap]),
        "cav_area": np.array([1.0, 1.0]),
        "regras_secas": regras or {},
        "nome_faixa_normal": "Normal",
        "capacidade": float(cap),
        "vol_ini": float(v0),
        "demanda_nominal": float(dem),
        "gatilho": float(gat),
        "fonte_complementar": float(fonte),
        "fonte_complementar_modo": modo_fonte,
    }


class DivisaoParcialParaleloTests(unittest.TestCase):
    def test_divisao_parcial_usa_volume_da_segunda_unidade(self):
        # Mesmo cenário do caso controlado 12: R1 tem 0,3 hm³ (< 20%), R2 tem 0,1 hm³ (< 0,2592 hm³)
        s_off = simulador.simular_sistema_n(
            [_serie(3), _serie(3)],
            [_par(10, 0.3, 0.0, gat=20, cod="A"), _par(10, 0.1, 0.0, cod="B")],
            "Paralelo", 0.1, divisao_parcial_paralelo=False,
        )
        s_on = simulador.simular_sistema_n(
            [_serie(3), _serie(3)],
            [_par(10, 0.3, 0.0, gat=20, cod="A"), _par(10, 0.1, 0.0, cod="B")],
            "Paralelo", 0.1, divisao_parcial_paralelo=True,
        )
        # Sem divisão parcial, R2 fica parada em 0,1 hm³; com divisão parcial, R2 contribui no mês 1
        self.assertAlmostEqual(float(s_off[1]["demanda_atendida"].sum()), 0.0, places=9)
        self.assertAlmostEqual(float(s_on[1]["demanda_atendida"][0] * K), 0.1, places=6)
        self.assertAlmostEqual(float((s_on[0]["demanda_atendida"][0] + s_on[1]["demanda_atendida"][0]) * K), 0.2592, places=6)
        ind_on = simulador.indicadores_sistema(s_on, "Paralelo")
        self.assertGreaterEqual(ind_on["meses_divisao_parcial"], 1)
        self.assertGreater(
            ind_on["atendimento_demanda_conjunta_percent"],
            simulador.indicadores_sistema(s_off, "Paralelo")["atendimento_demanda_conjunta_percent"],
        )


class FonteComplementarTests(unittest.TestCase):
    def test_fonte_complementar_cobre_deficit_preservando_massa_do_acude(self):
        # Sem fonte: falha nos meses 2 e 3 (caso controlado 5)
        s_sem = simulador.simular_sistema_n([_serie(3)], [_par(10, 0.5, 0.1)], "Individual", 0)[0]
        # Com fonte de 0,1 m³/s no modo 'falha': nenhuma falha
        s_com = simulador.simular_sistema_n(
            [_serie(3)], [_par(10, 0.5, 0.1, fonte=0.1, modo_fonte="falha")], "Individual", 0
        )[0]
        self.assertEqual(list(s_sem["falha"]), ["Não", "Sim", "Sim"])
        self.assertEqual(list(s_com["falha"]), ["Não", "Não", "Não"])
        # Balanço do açude usa só retirada_total (não inclui água externa da fonte)
        for t in range(3):
            esperado = s_com["armazenamento_inicial"][t] - s_com["retirada_total"][t] * K
            self.assertAlmostEqual(float(s_com["armazenamento_final"][t]), float(esperado), places=9)
        ind = simulador.indicadores_desempenho(s_com)
        self.assertEqual(ind["meses_falha"], 0)
        self.assertGreater(ind["fonte_complementar_total_hm3"], 0.25)

    def test_fonte_complementar_continua_poupa_reservatorio(self):
        s_sem = simulador.simular_sistema_n([_serie(6)], [_par(10, 5.0, 0.1)], "Individual", 0)[0]
        s_cont = simulador.simular_sistema_n(
            [_serie(6)], [_par(10, 5.0, 0.1, fonte=0.05, modo_fonte="sempre")], "Individual", 0
        )[0]
        self.assertGreater(float(s_cont["armazenamento_final"][-1]), float(s_sem["armazenamento_final"][-1]))


class UploadPersonalizadoERelatorioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(main.app)

    def test_estacoes_evaporacao(self):
        r = self.client.get("/api/evaporacao/estacoes")
        self.assertEqual(r.status_code, 200)
        estacoes = r.json()
        self.assertGreaterEqual(len(estacoes), 10)
        self.assertEqual(len(estacoes[0]["evap_mensal_mm"]), 12)

    def test_importar_csv_e_simular_reservatorio_proprio(self):
        linhas = ["Ano;Mês;Vazão (m³/s)"]
        for ano in (2022, 2023):
            for m in MESES:
                linhas.append(f"{ano};{m};0,50")
        b64 = base64.b64encode("\n".join(linhas).encode("utf-8")).decode("ascii")
        r = self.client.post("/api/reservatorio-personalizado/analisar", json={
            "nome_arquivo": "Acude_Teste.csv",
            "conteudo_base64": b64,
        })
        self.assertEqual(r.status_code, 200, r.text)
        dados = r.json()
        self.assertEqual(dados["total_meses"], 24)
        self.assertEqual(dados["ano_inicial"], 2022)
        self.assertEqual(dados["ano_final"], 2023)

        sim = self.client.post("/api/simular", json={
            "reservatorios": [{
                "nome": dados["nome"],
                "cod": "custom_1",
                "capacidade": 15.0,
                "est_evap": "4",
                "vol_inicial": 7.5,
                "demanda": 0.1,
                "gatilho": 0.0,
                "serie_personalizada": dados["serie"],
            }],
            "modo": "Individual",
            "vazao_conjunta": 0.0,
            "mes_inicial": "JAN",
            "ano_inicial": 2022,
            "mes_final": "DEZ",
            "ano_final": 2023,
        })
        self.assertEqual(sim.status_code, 200, sim.text)
        out = sim.json()
        self.assertEqual(len(out["resultados"][0]["dados"]), 24)

        # Gera relatório PDF diretamente da saída simulada
        pdf = self.client.post("/api/relatorio/pdf", json={
            "meta": {"titulo": dados["nome"], "modo": "Individual", "periodo": "JAN/2022–DEZ/2023"},
            "resultados": out["resultados"],
            "indicadores_sistema": out["indicadores_sistema"],
        })
        self.assertEqual(pdf.status_code, 200)
        self.assertEqual(pdf.headers["content-type"], "application/pdf")
        self.assertTrue(pdf.content.startswith(b"%PDF-"))
        self.assertGreater(len(pdf.content), 1500)

    def test_importar_xlsx_com_cav_e_evaporacao(self):
        wb = openpyxl.Workbook()
        ws_v = wb.active
        ws_v.title = "Vazoes"
        ws_v.append(["Ano", "Mes", "Vazao (m3/s)"])
        for m in MESES:
            ws_v.append([2024, m, 0.25])
        ws_c = wb.create_sheet("CAV")
        ws_c.append(["Volume (hm3)", "Area (km2)"])
        ws_c.append([0.0, 0.0])
        ws_c.append([12.0, 2.4])
        ws_e = wb.create_sheet("Evaporacao")
        ws_e.append(list(MESES))
        ws_e.append([150.0] * 12)
        buf = io.BytesIO()
        wb.save(buf)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        r = self.client.post("/api/reservatorio-personalizado/analisar", json={
            "nome_arquivo": "Meu_Acude.xlsx",
            "conteudo_base64": b64,
        })
        self.assertEqual(r.status_code, 200, r.text)
        dados = r.json()
        self.assertEqual(dados["total_meses"], 12)
        self.assertEqual(len(dados["cav"]), 2)
        self.assertEqual(dados["capacidade_sugerida_hm3"], 12.0)
        self.assertEqual(len(dados["evaporacao_mm"]), 12)

    def test_csv_matriz_ano_por_meses_com_celulas_vazias(self):
        csv_txt = (
            ";JAN;FEV;MAR;ABR;MAI;JUN;JUL;AGO;SET;OUT;NOV;DEZ\n"
            "1910;;;;;;;;;;2,94602E-05;2,09761E-05;0,000268471\n"
            "1911;0,000196636;0,000148871;0,004243931;0,009373335;0,020490013;"
            "0,034510912;0,005218713;0,007248742;0,00161419;0,000126691;0,000294344;0,000620479\n"
        )
        b64 = base64.b64encode(csv_txt.encode("utf-8")).decode("ascii")
        r = self.client.post("/api/reservatorio-personalizado/analisar", json={
            "nome_arquivo": "vazoes_incrementais.csv",
            "conteudo_base64": b64,
        })
        self.assertEqual(r.status_code, 200, r.text)
        dados = r.json()
        self.assertEqual(dados["ano_inicial"], 1910)
        self.assertEqual(dados["mes_inicial"], "OUT")
        self.assertEqual(dados["ano_final"], 1911)
        self.assertEqual(dados["mes_final"], "DEZ")
        self.assertEqual(dados["total_meses"], 15)
        self.assertAlmostEqual(dados["serie"][0]["vazao_m3s"], 2.94602e-5, places=10)
        self.assertAlmostEqual(dados["serie"][-1]["vazao_m3s"], 0.000620479, places=9)


class CalibracaoKnnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(main.app)

    def test_calibracao_melhora_crpss_em_carnaubal(self):
        base = self.client.post("/api/previsao-knn/cenarios", json={
            "reservatorio": "Carnaubal", "mes_emissao": 12, "conjunto": "ambos",
            "incluir_cenarios": False, "calibrar": False,
        })
        cal = self.client.post("/api/previsao-knn/cenarios", json={
            "reservatorio": "Carnaubal", "mes_emissao": 12, "conjunto": "ambos",
            "incluir_cenarios": False, "calibrar": True,
        })
        self.assertEqual(base.status_code, 200)
        self.assertEqual(cal.status_code, 200)
        d_base = base.json()
        d_cal = cal.json()
        self.assertTrue(d_cal["calibracao"]["ativa"])
        self.assertGreater(d_cal["desempenho"]["crpss"], d_base["desempenho"]["crpss"])
        self.assertGreater(d_cal["desempenho"]["crpss"], 0.05)


class VazoesIncrementaisEPropagacaoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(main.app)

    def test_tabela_vazoes_incrementais_populada(self):
        con = main.get_db_connection()
        try:
            qtd_acudes = con.execute("SELECT COUNT(DISTINCT nome_reservatorio) FROM vazoes_incrementais").fetchone()[0]
            min_ano, max_ano, total = con.execute(
                'SELECT MIN("Ano"), MAX("Ano"), COUNT(*) FROM vazoes_incrementais'
            ).fetchone()
        finally:
            con.close()
        self.assertEqual(qtd_acudes, 152)
        self.assertEqual(min_ano, 1910)
        self.assertEqual(max_ano, 2017)
        self.assertGreater(total, 190000)

    def test_incremental_e_propagacao_vertimento_em_serie(self):
        con = main.get_db_connection()
        try:
            rows = con.execute('SELECT CORPO, COD, "CAPAC (m³)", "Est. Evap." FROM acudes WHERE CORPO IN (?, ?)', ("Quixeramobim", "Fogareiro")).fetchall()
        finally:
            con.close()
        acudes = {r[0]: {"CORPO": r[0], "COD": r[1], "CAPAC (m³)": r[2], "Est. Evap.": r[3]} for r in rows}
        q = acudes["Quixeramobim"]
        f = acudes["Fogareiro"]
        base_payload = {
            "reservatorios": [
                {
                    "nome": q["CORPO"],
                    "cod": str(q["COD"]),
                    "capacidade": q["CAPAC (m³)"] / 1e6,
                    "est_evap": str(q["Est. Evap."]),
                    "vol_inicial": (q["CAPAC (m³)"] / 1e6) * 0.5,
                    "demanda": 0.342,
                    "gatilho": 30.0,
                },
                {
                    "nome": f["CORPO"],
                    "cod": str(f["COD"]),
                    "capacidade": f["CAPAC (m³)"] / 1e6,
                    "est_evap": str(f["Est. Evap."]),
                    "vol_inicial": (f["CAPAC (m³)"] / 1e6) * 0.5,
                    "demanda": 0.272,
                    "gatilho": 0.0,
                },
            ],
            "modo": "Série",
            "vazao_conjunta": 0.5,
            "atendimento_transferencia": 100.0,
            "mes_inicial": "JAN",
            "ano_inicial": 1911,
            "mes_final": "DEZ",
            "ano_final": 2017,
            "cenario_hidrologico": "historico",
            "usar_niveis_meta": False,
        }

        r_total = self.client.post("/api/simular", json=base_payload)
        r_inc = self.client.post("/api/simular", json={**base_payload, "usar_vazao_incremental": True})
        r_prop = self.client.post("/api/simular", json={
            **base_payload,
            "usar_vazao_incremental": True,
            "propagar_vertimento_serie": True,
        })
        self.assertEqual(r_total.status_code, 200, r_total.text)
        self.assertEqual(r_inc.status_code, 200, r_inc.text)
        self.assertEqual(r_prop.status_code, 200, r_prop.text)

        d_total = r_total.json()
        d_inc = r_inc.json()
        d_prop = r_prop.json()

        self.assertFalse(d_total["usar_vazao_incremental"])
        self.assertTrue(d_inc["usar_vazao_incremental"])
        self.assertTrue(d_prop["propagar_vertimento_serie"])
        self.assertEqual(d_inc["acudes_sem_incremental"], [])

        # Vazão incremental de Quixeramobim deve ser menor que a vazão total
        media_total = sum(x["Vazão (m³/s)"] for x in d_total["resultados"][0]["dados"]) / len(d_total["resultados"][0]["dados"])
        media_inc = sum(x["Vazão (m³/s)"] for x in d_inc["resultados"][0]["dados"]) / len(d_inc["resultados"][0]["dados"])
        self.assertLess(media_inc, media_total * 0.5)

        # Propagação de vertimento deve entregar água de Fogareiro para Quixeramobim
        vert_rec_total = sum(x.get("Vertimento Recebido (hm³)", 0.0) for x in d_prop["resultados"][0]["dados"])
        vert_env_fog = sum(x["Vertimento (hm³)"] for x in d_prop["resultados"][1]["dados"])
        self.assertGreater(vert_rec_total, 0.0)
        self.assertAlmostEqual(vert_rec_total, vert_env_fog, places=4)
        self.assertLessEqual(
            d_prop["resultados"][0]["indicadores"]["meses_falha"],
            d_inc["resultados"][0]["indicadores"]["meses_falha"],
        )


if __name__ == "__main__":
    unittest.main()
