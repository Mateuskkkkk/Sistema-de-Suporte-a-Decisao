"""Geração de relatório técnico em PDF para os resultados do Simulador."""
from __future__ import annotations

import base64
import datetime as dt
import io
from typing import Any

from fpdf import FPDF


def _txt(valor: Any) -> str:
    """Normaliza caracteres fora de latin-1 para uso seguro com fontes padrão do PDF."""
    s = str(valor if valor is not None else "-")
    trocas = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00b3": "3",
        "\u00b2": "2",
        "\u2022": "-",
        "\u00a0": " ",
        "\u2192": "->",
        "\u00d7": "x",
        "\u2265": ">=",
        "\u2264": "<=",
    }
    for k, v in trocas.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


def _fmt_num(valor: Any, casas: int = 2, sufixo: str = "") -> str:
    if valor is None:
        return "-"
    try:
        n = float(valor)
    except (TypeError, ValueError):
        return _txt(valor)
    texto = f"{n:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{texto}{sufixo}"


class _RelatorioPDF(FPDF):
    def header(self):
        self.set_fill_color(11, 42, 69)  # #0b2a45
        self.rect(0, 0, self.w, 22, style="F")
        self.set_xy(14, 5)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 13)
        self.cell(0, 6, _txt("Sistema de Suporte à Decisão - Relatório Técnico"), new_x="LMARGIN", new_y="NEXT")
        self.set_x(14)
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(186, 214, 238)
        data_br = dt.datetime.now().strftime("%d/%m/%Y %H:%M")
        self.cell(0, 5, _txt(f"Simulação mensal de balanço hídrico de reservatórios (CE)  |  Gerado em {data_br}"), new_x="LMARGIN", new_y="NEXT")
        self.ln(6)

    def footer(self):
        self.set_y(-13)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(91, 107, 125)
        self.cell(0, 6, _txt(f"SSD Reservatórios · Página {self.page_no()}/{{nb}}"), align="C")


def _secao(pdf: FPDF, titulo: str):
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(3, 105, 161)  # #0369a1
    pdf.cell(0, 6, _txt(titulo), new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(219, 227, 234)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(2.5)
    pdf.set_text_color(15, 23, 42)


def _tabela(pdf: FPDF, cabecalho: list[str], linhas: list[list[str]], larguras: list[float], alinhamentos: list[str]):
    pdf.set_fill_color(224, 242, 254)
    pdf.set_text_color(7, 89, 133)
    pdf.set_font("Helvetica", "B", 8)
    for txt, w, al in zip(cabecalho, larguras, alinhamentos):
        pdf.cell(w, 6.5, _txt(txt), border=1, align=al, fill=True)
    pdf.ln()

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "", 8)
    for idx, linha in enumerate(linhas):
        if pdf.get_y() > pdf.h - 24:
            pdf.add_page()
            pdf.set_fill_color(224, 242, 254)
            pdf.set_text_color(7, 89, 133)
            pdf.set_font("Helvetica", "B", 8)
            for txt, w, al in zip(cabecalho, larguras, alinhamentos):
                pdf.cell(w, 6.5, _txt(txt), border=1, align=al, fill=True)
            pdf.ln()
            pdf.set_text_color(15, 23, 42)
            pdf.set_font("Helvetica", "", 8)
        fill = idx % 2 == 1
        pdf.set_fill_color(248, 250, 252)
        for txt, w, al in zip(linha, larguras, alinhamentos):
            pdf.cell(w, 6, _txt(txt), border=1, align=al, fill=fill)
        pdf.ln()


def gerar_relatorio_pdf(payload: dict) -> bytes:
    pdf = _RelatorioPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(14, 26, 14)
    pdf.add_page()

    meta = payload.get("meta") or {}
    resultados = payload.get("resultados") or []
    ind_sis = payload.get("indicadores_sistema") or {}
    graficos = payload.get("graficos_png") or []

    # 1. Configuração do cenário
    _secao(pdf, "1. Configuração do cenário simulado")
    calendario_val = meta.get("calendario_meses") or "padrao_30"
    calendario_txt = (
        "Calendário civil real (28/29/30/31 dias)"
        if calendario_val == "civil_real"
        else "Mês padronizado (30 dias)"
    )
    lim_col = meta.get("limite_colapso_deficit_percent")
    colapso_txt = (
        f">= {_fmt_num(lim_col, 1)}% de déficit nominal (atend. <= {_fmt_num(100.0 - float(lim_col), 1)}%)"
        if lim_col is not None
        else "Não definido"
    )
    pares_meta = [
        ("Cenário / Hidrossistema", meta.get("titulo") or ", ".join(r.get("reservatorio", "") for r in resultados)),
        ("Modo de operação", meta.get("modo") or ind_sis.get("modo") or "Individual"),
        ("Período simulado", meta.get("periodo") or "-"),
        ("Calendário mensal", calendario_txt),
        ("Cenário hidrológico", meta.get("cenario_hidrologico") or "Série histórica"),
        ("Níveis meta (racionamento)", "Ativados" if meta.get("usar_niveis_meta") else "Não aplicados"),
        ("Limite de colapso operacional", colapso_txt),
    ]
    if meta.get("volumes_minimos_resumo"):
        pares_meta.append(("Volume mínimo operacional", meta.get("volumes_minimos_resumo")))
    if meta.get("vazao_conjunta_lps"):
        pares_meta.append(("Vazão conjunta / transferência", f"{_fmt_num(meta.get('vazao_conjunta_lps'), 1)} L/s"))
    if meta.get("divisao_parcial_paralelo"):
        pares_meta.append(("Divisão parcial (Paralelo)", "Ativada"))
    if meta.get("observacao"):
        pares_meta.append(("Observações", meta.get("observacao")))

    pdf.set_font("Helvetica", "", 8.5)
    for rotulo, valor in pares_meta:
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(54, 5.5, _txt(rotulo + ":"))
        pdf.set_font("Helvetica", "", 8.5)
        pdf.multi_cell(0, 5.5, _txt(valor), new_x="LMARGIN", new_y="NEXT")

    # 2. Indicadores por reservatório (cumprimento da regra vs. serviço nominal)
    _secao(pdf, "2. Indicadores de desempenho - cumprimento da regra (demanda autorizada)")
    largura_util = pdf.w - pdf.l_margin - pdf.r_margin  # ~182 mm
    cab = [
        "Reservatório", "Confiab. (%)", "Resil. (%)", "Vulner. (%)",
        "Falhas", "Atend. (%)", "Déf. n. pl.", "Evap. (hm3)", "Vert. (hm3)",
    ]
    largs = [38, 18, 17, 18, 15, 18, 20, 19, 19]
    alins = ["L", "R", "R", "R", "R", "R", "R", "R", "R"]
    linhas = []
    usa_fonte = False
    usa_resil_conv = False
    linhas_serv = []
    for r in resultados:
        ind = r.get("indicadores") or {}
        dados = r.get("dados") or []
        evap_tot = sum(float(d.get("Evaporação (hm³)", 0.0) or 0.0) for d in dados)
        vert_tot = sum(float(d.get("Vertimento (hm³)", 0.0) or 0.0) for d in dados)
        if float(ind.get("fonte_complementar_total_hm3") or 0.0) > 0:
            usa_fonte = True
        if ind.get("resiliencia_por_convencao"):
            usa_resil_conv = True
        def_nplan = ind.get("deficit_nao_planejado_hm3")
        if def_nplan is None:
            def_nplan = ind.get("deficit_acumulado_hm3")
        linhas.append([
            str(r.get("reservatorio", ""))[:24],
            _fmt_num(ind.get("confiabilidade_percent"), 2),
            _fmt_num(ind.get("resiliencia_percent"), 2),
            _fmt_num(ind.get("vulnerabilidade_percent"), 2),
            str(int(ind.get("meses_falha") or 0)),
            _fmt_num(ind.get("atendimento_autorizada_percent", ind.get("atendimento_demanda_aplicada_percent")), 2),
            _fmt_num(def_nplan, 2),
            _fmt_num(evap_tot, 1),
            _fmt_num(vert_tot, 1),
        ])
        col = ind.get("colapso_operacional") or {}
        if col.get("definido"):
            col_txt = f"{int(col.get('meses_colapso') or 0)} m ({int(col.get('episodios_colapso') or 0)} ep.)"
        else:
            col_txt = "Não definido"
        linhas_serv.append([
            str(r.get("reservatorio", ""))[:22],
            _fmt_num(ind.get("atendimento_nominal_percent", ind.get("atendimento_demanda_solicitada_percent")), 2),
            _fmt_num(ind.get("deficit_planejado_hm3"), 2),
            _fmt_num(def_nplan, 2),
            _fmt_num(ind.get("deficit_total_hm3"), 2),
            str(int(ind.get("meses_racionamento_planejado", ind.get("meses_racionamento")) or 0)),
            col_txt,
        ])
    _tabela(pdf, cab, linhas, largs, alins)

    if usa_resil_conv:
        pdf.ln(1)
        pdf.set_font("Helvetica", "I", 7.5)
        pdf.set_text_color(91, 107, 125)
        pdf.multi_cell(
            0,
            4,
            _txt("Nota: resiliência de 100% em períodos sem falha decorre de convenção adotada e não representa recuperação observada."),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.set_text_color(15, 23, 42)

    pdf.ln(2.5)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(0, 5.5, _txt("Serviço nominal, decomposição de déficits e colapso operacional (demanda agregada)"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(15, 23, 42)
    _tabela(
        pdf,
        ["Reservatório", "Atend. nom. (%)", "Déf. plan. (hm3)", "Déf. n. plan. (hm3)", "Déf. total (hm3)", "Racion. (m)", "Colapso op."],
        linhas_serv,
        [36, 22, 24, 26, 24, 18, 32],
        ["L", "R", "R", "R", "R", "R", "C"],
    )

    if usa_fonte:
        pdf.ln(2)
        linhas_fc = []
        for r in resultados:
            ind = r.get("indicadores") or {}
            linhas_fc.append([
                str(r.get("reservatorio", "")),
                str(int(ind.get("meses_fonte_complementar") or 0)),
                _fmt_num(ind.get("fonte_complementar_total_hm3"), 3),
                str(int(ind.get("meses_racionamento") or 0)),
                str(int(ind.get("duracao_maxima_falha_meses") or 0)),
            ])
        _tabela(
            pdf,
            ["Reservatório", "Meses fonte compl.", "Volume fonte compl. (hm3)", "Meses racion.", "Maior seq. falhas"],
            linhas_fc,
            [56, 32, 38, 28, 28],
            ["L", "R", "R", "R", "R"],
        )

    # 3. Indicadores do sistema (quando Série ou Paralelo)
    modo_sis = str(ind_sis.get("modo") or "").lower()
    if modo_sis in {"paralelo", "serie"} and len(resultados) > 1:
        _secao(pdf, "3. Indicadores do hidrossistema")
        linhas_sis = [
            ["Meses avaliáveis no sistema", f"{ind_sis.get('meses_avaliaveis_sistema', ind_sis.get('meses', '-'))} / {ind_sis.get('meses', '-')}"],
            [
                "Meses com falha em ao menos uma unidade",
                f"{ind_sis.get('meses_falha_qualquer_unidade', 0)} (garantia {_fmt_num(ind_sis.get('garantia_qualquer_unidade_percent'), 2, '%')})",
            ],
            [
                "Meses com falha simultânea (unidades c/ demanda)",
                f"{ind_sis.get('meses_falha_simultanea', 0)} (garantia {_fmt_num(ind_sis.get('garantia_simultanea_percent'), 2, '%')})",
            ],
        ]
        if modo_sis == "paralelo":
            linhas_sis.extend([
                ["Meses com falha na demanda conjunta (ponto de atendimento)", str(ind_sis.get("meses_falha_demanda_conjunta", 0))],
                ["Atendimento da demanda conjunta", _fmt_num(ind_sis.get("atendimento_demanda_conjunta_percent"), 2, "%")],
                ["Trocas de unidade responsável", str(ind_sis.get("mudancas_de_responsavel", 0))],
                ["Meses com divisão parcial da demanda", str(ind_sis.get("meses_divisao_parcial", 0))],
            ])
        elif modo_sis == "serie":
            linhas_sis.extend([
                ["Meses com transferência", str(ind_sis.get("meses_com_transferencia", 0))],
                ["Volume total transferido", _fmt_num(ind_sis.get("volume_transferido_hm3"), 2, " hm3")],
                ["Acionamentos da transferência", str(ind_sis.get("acionamentos_transferencia", 0))],
            ])
        _tabela(pdf, ["Indicador do sistema", "Valor"], linhas_sis, [118, 64], ["L", "R"])

    # 4. Distribuição de estados operacionais
    linhas_est = []
    for r in resultados:
        dados = r.get("dados") or []
        if not dados:
            continue
        contagem: dict[str, int] = {}
        for d in dados:
            est = str(d.get("Modo Operação") or "Normal")
            contagem[est] = contagem.get(est, 0) + 1
        total = len(dados)
        resumo = ", ".join(f"{k}: {v} ({100.0 * v / total:.1f}%)" for k, v in sorted(contagem.items(), key=lambda kv: -kv[1]))
        linhas_est.append([str(r.get("reservatorio", ""))[:28], resumo])
    if linhas_est:
        _secao(pdf, "Estados operacionais no período")
        _tabela(pdf, ["Reservatório", "Distribuição de meses por estado"], linhas_est, [46, largura_util - 46], ["L", "L"])

    # 5. Gráficos capturados da interface (PNG em data URL ou base64)
    if graficos:
        _secao(pdf, "Gráficos da simulação")
        for g in graficos[:4]:
            titulo_g = g.get("titulo") or "Gráfico"
            b64 = str(g.get("imagem_base64") or "")
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            if not b64:
                continue
            try:
                img_bytes = base64.b64decode(b64)
            except Exception:
                continue
            if pdf.get_y() > pdf.h - 85:
                pdf.add_page()
            pdf.set_font("Helvetica", "B", 8.5)
            pdf.set_text_color(51, 65, 85)
            pdf.cell(0, 5.5, _txt(titulo_g), new_x="LMARGIN", new_y="NEXT")
            pdf.image(io.BytesIO(img_bytes), x=pdf.l_margin, w=largura_util)
            pdf.ln(4)

    return bytes(pdf.output())
