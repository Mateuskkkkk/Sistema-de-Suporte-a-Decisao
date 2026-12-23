import { VARS_ESCURO } from './tema'
import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, ReferenceArea,
  ScatterChart, Scatter, ZAxis,
} from 'recharts'
import {
  Activity, CheckCircle2, Database, Play, RefreshCw, Send,
  Download, FileSpreadsheet, FileText, Plus, Search, Trash2, X,
  ShieldCheck, Scale, Droplets, ChevronDown, ChevronLeft, ChevronRight,
} from 'lucide-react'
import * as XLSX from './utils/planilha'
import { elementToPngDataUrl } from './components/ChartExportMenu'

const MESES = ['JAN', 'FEV', 'MAR', 'ABR', 'MAI', 'JUN', 'JUL', 'AGO', 'SET', 'OUT', 'NOV', 'DEZ']
const MESES_NOMES = ['Janeiro', 'Fevereiro', 'Março', 'Abril', 'Maio', 'Junho', 'Julho', 'Agosto', 'Setembro', 'Outubro', 'Novembro', 'Dezembro']
const NIVEL_LABELS = ['Normal', 'Alerta', 'Seca', 'Seca Severa']
// cores fixas guardadas junto com as faixas enviadas ao simulador
const CURVE_HEX = ['#2a9d8f', '#d4a017', '#e07b2a', '#d94040']
// cores de exibição: seguem o tema (claro ou escuro)
const CURVE_COLORS = ['var(--faixa-normal)', 'var(--faixa-alerta)', 'var(--faixa-seca)', 'var(--faixa-severa)']
// cor de cada nível: a escolhida pelo usuário no cenário ou a padrão do tema
const corNivel = (scenario, i) => scenario?.cores?.[i] || CURVE_COLORS[i]
const corNivelHex = (scenario, i) => scenario?.cores?.[i] || CURVE_HEX[i]
const MAX_FAIXAS = 4

function labelsForBands(count) {
  return NIVEL_LABELS.slice(0, Math.min(MAX_FAIXAS, Math.max(2, Number(count) || MAX_FAIXAS)))
}

function defaultsForBands(count) {
  const labels = labelsForBands(count)
  const templates = {
    2: { fracDurb: [1, 0.5], fracDsup: [1, 0], garantiaReq: [0.9, 1] },
    3: { fracDurb: [1, 0.8, 0.5], fracDsup: [1, 0.5, 0], garantiaReq: [0.9, 0.98, 1] },
    4: { fracDurb: [1, 1, 0.8, 0.5], fracDsup: [1, 0.8, 0.5, 0], garantiaReq: [0.9, 0.95, 0.98, 1] },
  }
  return { labels, ...templates[labels.length] }
}

const m3sToLps = value => Number(((Number(value) || 0) * 1000).toFixed(3))
const lpsToM3s = value => Math.max(0, (Number(value) || 0) / 1000)

const DEFAULT_SCENARIO = {
  durb: 0.5,
  dsupl: 0,
  quantidadeFaixas: 4,
  ...defaultsForBands(4),
}

function createScenario(index) {
  return {
    id: `cenario-${Date.now()}-${index}`,
    name: `Cenário ${index}`,
    ...DEFAULT_SCENARIO,
    labels: [...DEFAULT_SCENARIO.labels],
    fracDurb: [...DEFAULT_SCENARIO.fracDurb],
    fracDsup: [...DEFAULT_SCENARIO.fracDsup],
    garantiaReq: [...DEFAULT_SCENARIO.garantiaReq],
  }
}

function pct(v) {
  return `${(Number(v || 0) * 100).toFixed(1)}%`
}

function downloadText(filename, content, type = 'text/csv;charset=utf-8;') {
  const blob = new Blob([content], { type })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
  URL.revokeObjectURL(url)
}

function safeName(value) {
  return String(value || 'otimizacao').replace(/[\\/:*?"<>|]+/g, '').replace(/\s+/g, '_')
}

function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;')
}

function makeApi(base) {
  const b = base || import.meta.env?.VITE_API_URL || 'http://127.0.0.1:8000'
  return {
    reservatorios: async () => {
      const r = await fetch(`${b}/api/otimizador/reservatorios`)
      if (!r.ok) throw new Error('Erro ao listar reservatórios')
      return r.json()
    },
    reservatoriosInfo: async () => {
      const r = await fetch(`${b}/api/reservatorios`)
      if (!r.ok) return []
      return r.json()
    },
    presets: async () => {
      const r = await fetch(`${b}/api/presets`)
      if (!r.ok) return []
      return r.json()
    },
    limites: async (reservatorio) => {
      const r = await fetch(`${b}/api/otimizador/limites`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reservatorio }),
      })
      if (!r.ok) throw new Error('Erro ao buscar limites')
      return r.json()
    },
    multiLimites: async (reservatorios) => {
      const r = await fetch(`${b}/api/otimizador/multi/limites`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reservatorios }),
      })
      if (!r.ok) {
        const err = await r.json().catch(() => ({}))
        throw new Error(err.detail || 'Erro ao buscar período comum')
      }
      return r.json()
    },
    simular: (payload) => fetch(`${b}/api/otimizador/simular`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
    pareto: (payload) => fetch(`${b}/api/otimizador/pareto`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
    multiSimular: (payload) => fetch(`${b}/api/otimizador/multi/simular`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
    multiPareto: (payload) => fetch(`${b}/api/otimizador/multi/pareto`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  }
}

function Card({ children, style }) {
  return (
    <div style={{
      background: 'var(--card)',
      border: '1.5px solid var(--border)',
      borderRadius: 'var(--radius)',
      boxShadow: 'var(--shadow)',
      ...style,
    }}>
      {children}
    </div>
  )
}

function Field({ label, children }) {
  return (
    <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 10, fontWeight: 800, color: 'var(--text-light)', textTransform: 'uppercase' }}>
      {label}
      {children}
    </label>
  )
}

function Input(props) {
  return <input {...props} style={{ width: '100%', padding: '8px 10px', border: '1.5px solid var(--border)', borderRadius: 'var(--radius-xs)', background: '#fff', color: 'var(--text)', fontSize: 12, outline: 'none', ...(props.style || {}) }} />
}

function Select(props) {
  return <select {...props} style={{ width: '100%', padding: '8px 10px', border: '1.5px solid var(--border)', borderRadius: 'var(--radius-xs)', background: '#fff', color: 'var(--text)', fontSize: 12, outline: 'none', ...(props.style || {}) }} />
}

function useBoxZoom(data, key = 'data') {
  const [left, setLeft] = useState(null)
  const [right, setRight] = useState(null)
  const [domain, setDomain] = useState(null)
  const activeData = useMemo(() => {
    if (!domain || !data?.length) return data
    const start = data.findIndex(d => String(d[key]) === String(domain.start))
    const end = data.findIndex(d => String(d[key]) === String(domain.end))
    if (start < 0 || end < 0) return data
    return data.slice(Math.min(start, end), Math.max(start, end) + 1)
  }, [data, domain, key])
  return {
    data: activeData,
    isZoomed: Boolean(domain),
    reset: () => setDomain(null),
    props: {
      onMouseDown: e => e?.activeLabel !== undefined && setLeft(e.activeLabel),
      onMouseMove: e => left !== null && e?.activeLabel !== undefined && setRight(e.activeLabel),
      onMouseUp: () => {
        if (left !== null && right !== null && String(left) !== String(right)) setDomain({ start: left, end: right })
        setLeft(null)
        setRight(null)
      },
    },
    area: left !== null && right !== null
      ? <ReferenceArea x1={left} x2={right} strokeOpacity={0.3} fill="var(--teal)" fillOpacity={0.16} />
      : null,
  }
}

function ReservatorioSearch({ lista, value, onChange }) {
  const [query, setQuery] = useState(value || '')
  const [open, setOpen] = useState(false)
  const ref = React.useRef(null)

  useEffect(() => { setQuery(value || '') }, [value])

  useEffect(() => {
    const handler = e => { if (ref.current && !ref.current.contains(e.target)) setOpen(false) }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [])

  const filtered = lista
    .filter(nome => String(nome || '').toLowerCase().includes(query.toLowerCase()))
    .slice(0, 60)

  const select = (nome) => {
    setQuery(nome)
    setOpen(false)
    onChange(nome)
  }

  return (
    <div className="opt-search" ref={ref}>
      <Search size={13} className="opt-search-icon" />
      <input
        className="opt-search-input"
        value={query}
        onChange={e => { setQuery(e.target.value); setOpen(true); if (!e.target.value) onChange('') }}
        onFocus={() => setOpen(true)}
        placeholder="Digite para buscar..."
      />
      {open && filtered.length > 0 && (
        <div className="opt-search-menu">
          {filtered.map(nome => (
            <button key={nome} type="button" className="opt-search-item" onMouseDown={() => select(nome)}>
              {nome}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

function curvasParaFaixas(result, scenario, usarFracDireta = false) {
  if (!result?.matriz_curvas?.length) return []
  const labels = scenario.labels || result.faixas_nomes || labelsForBands(scenario.quantidadeFaixas)
  const totalNormal = Number(scenario.durb || 0) + Number(scenario.dsupl || 0)
  const fracAtiva = (usarFracDireta && Array.isArray(result.frac_durb) && result.frac_durb.length)
    ? result.frac_durb
    : scenario.fracDurb
  return result.matriz_curvas.map((curve, idx) => {
    const nivelIdx = idx + 1
    let racionamento = 0
    if (usarFracDireta) {
      racionamento = Math.max(0, Math.min(100, (1 - Number(fracAtiva[nivelIdx] ?? 1)) * 100))
    } else {
      const vazaoNivel = (Number(scenario.durb || 0) * Number(scenario.fracDurb[nivelIdx] || 0))
        + (Number(scenario.dsupl || 0) * Number(scenario.fracDsup[nivelIdx] || 0))
      racionamento = totalNormal > 0 ? Math.max(0, Math.min(100, (1 - vazaoNivel / totalNormal) * 100)) : 0
    }
    return {
      Faixa: labels[nivelIdx] || `Faixa ${nivelIdx + 1}`,
      Racionamento: Number(racionamento.toFixed(1)),
      NomeFaixaNormal: labels[0] || 'Normal',
      _tipoFaixa: 'restrita',
      _estadoIndice: nivelIdx,
      _cor: corNivelHex(scenario, nivelIdx),
      ...Object.fromEntries(MESES.map((m, i) => [m, Number((Number(curve[i] || 0) * 100).toFixed(1))])),
    }
  })
}

function buildBandChartData(matrizCurvas, labels) {
  if (!matrizCurvas?.length) return { data: [], bands: [] }
  const restricted = labels.slice(1).map((label, index) => ({
    label,
    stateIndex: index + 1,
    thresholdIndex: index,
    key: `faixa_${index + 1}`,
  })).reverse()
  const bands = [
    ...restricted,
    { label: labels[0], stateIndex: 0, key: 'faixa_0' },
  ]
  const data = MESES.map((mes, monthIndex) => {
    const row = { mes }
    let previous = 0
    restricted.forEach(item => {
      const threshold = Number((Number(matrizCurvas[item.thresholdIndex]?.[monthIndex] || 0) * 100).toFixed(2))
      row[item.key] = Math.max(0, threshold - previous)
      row[`limite_${item.stateIndex}`] = threshold
      previous = threshold
    })
    row.faixa_0 = Math.max(0, 100 - previous)
    return row
  })
  return { data, bands }
}

function buildHistoricalVolumeData(result, mesIni, anoIni, labels) {
  if (!result?.volumes_historicos?.length) return []
  const simMesIni = result.mes_inicio ?? mesIni
  const simAnoIni = result.ano_inicio ?? anoIni
  const cap = result.capacidade_hm3 || 1

  const data = result.volumes_historicos.map((vol, index) => {
    const mesDoAno = (simMesIni - 1 + index) % 12
    const anoAtual = simAnoIni + Math.floor((simMesIni - 1 + index) / 12)
    const volPerc = (Number(vol || 0) / cap) * 100
    let estado = 0
    for (let thresholdIndex = 0; thresholdIndex < (result.matriz_curvas?.length || 0); thresholdIndex += 1) {
      const threshold = Number(result.matriz_curvas[thresholdIndex]?.[mesDoAno] || 0) * 100
      if (volPerc < threshold) estado = thresholdIndex + 1
    }

    const row = {
      data: `${MESES[mesDoAno]}/${anoAtual}`,
      origVol: Number(volPerc.toFixed(2)),
      origEstado: estado,
    }
    labels.forEach((_, stateIndex) => { row[`vol_${stateIndex}`] = null })
    return row
  })

  for (let i = 0; i < data.length; i += 1) {
    const curr = data[i]
    curr[`vol_${curr.origEstado}`] = curr.origVol
    if (i > 0) {
      const prev = data[i - 1]
      if (prev.origEstado !== curr.origEstado) curr[`vol_${prev.origEstado}`] = curr.origVol
    }
  }

  return data
}

function HistoricalVolumeTooltip({ active, payload, label, labels, cores = CURVE_COLORS }) {
  if (!active || !payload?.length) return null
  const point = payload.find(p => p?.payload?.origVol !== undefined)?.payload
  if (!point) return null
  const color = cores[point.origEstado] || cores[0]
  return (
    <div style={{ background: 'var(--card)', border: '1.5px solid var(--border)', borderRadius: 10, padding: '10px 12px', boxShadow: 'var(--shadow)', fontSize: 11 }}>
      <div style={{ fontWeight: 900, marginBottom: 7, color: 'var(--text)' }}>{label}</div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 7, marginBottom: 4 }}>
        <span style={{ width: 8, height: 8, borderRadius: 999, background: color }} />
        <span style={{ color: 'var(--text-mid)' }}>Volume:</span>
        <strong style={{ color: 'var(--text)' }}>{point.origVol.toFixed(2)}%</strong>
      </div>
      <div style={{ color, fontWeight: 900, textTransform: 'uppercase', fontSize: 9.5 }}>{labels[point.origEstado]}</div>
    </div>
  )
}

const METODOS = [
  { id: 'pso', nome: 'Garantias (PSO)', descricao: 'Busca as curvas que atingem as garantias requeridas de cada nível.' },
  { id: 'nsga2', nome: 'Pareto (NSGA-II)', descricao: 'Mostra o compromisso entre segurança (meses sem falha) e água entregue.' },
]

const CRITERIOS = [
  { id: 'gradual', nome: 'Racionamento gradual', descricao: 'Minimiza o déficit quadrático: cortes pequenos e frequentes pesam menos que cortes raros e profundos, o que escalona os níveis.' },
  { id: 'total', nome: 'Volume total', descricao: 'Maximiza o volume entregue. Tende a ir direto do atendimento pleno ao nível mais severo, com faixas intermediárias estreitas.' },
]

const DESTAQUES = [
  { chave: 'seguranca_total', titulo: 'Segurança total', Icone: ShieldCheck, cor: 'var(--teal)', vazio: 'Nenhuma solução sem falhas nesta demanda' },
  { chave: 'equilibrio', titulo: 'Equilíbrio', Icone: Scale, cor: 'var(--blue)' },
  { chave: 'maxima_entrega', titulo: 'Máxima entrega', Icone: Droplets, cor: 'var(--orange-deep)' },
]

const num = (valor, casas = 1) => Number(valor || 0).toLocaleString('pt-BR', { minimumFractionDigits: casas, maximumFractionDigits: casas })

function resumoSolucao(s) {
  return `${s.meses_falha} ${s.meses_falha === 1 ? 'mês' : 'meses'} com falha · ${num(s.entregue_percent)}% entregue · ${num(s.vazao_media_lps)} L/s`
}

function ParetoTooltip({ active, payload }) {
  const ponto = payload?.[0]?.payload
  if (!active || !ponto) return null
  return (
    <div style={{ background: 'var(--card)', border: '1.5px solid var(--border)', borderRadius: 10, padding: '9px 12px', boxShadow: 'var(--shadow)', fontSize: 11, color: 'var(--text)' }}>
      <div style={{ fontWeight: 900, marginBottom: 5 }}>{ponto.referencia ? 'Sem níveis meta (referência)' : `Solução ${ponto.id + 1}`}</div>
      <div>Meses com falha: <strong>{ponto.meses_falha}</strong> ({num(ponto.garantia_percent)}% de garantia)</div>
      <div>Água entregue: <strong>{num(ponto.entregue_percent)}%</strong> da demanda ({num(ponto.vazao_media_lps)} L/s em média)</div>
      <div>Déficit quadrático médio: <strong>{num(ponto.deficit_quadratico_percent, 2)}%</strong></div>
      {!ponto.referencia && <div>Meses em racionamento: <strong>{ponto.meses_racionamento}</strong></div>}
      <div>Volume mínimo: <strong>{num(ponto.volume_minimo_percent)}%</strong></div>
    </div>
  )
}

function ParetoPanel({ dados, selecionada, onSelect }) {
  const solucoes = dados.solucoes || []
  const ref = dados.referencia_sem_racionamento
  const destaques = dados.destaques || {}
  const corDe = id => DESTAQUES.find(d => destaques[d.chave] === id)?.cor
  // eixo x = o critério de água entregue que foi otimizado (no gradual, o déficit quadrático, com o melhor à direita)
  const gradual = dados.parametros?.criterio_entrega === 'gradual'
  const eixoX = s => (gradual ? s.deficit_quadratico_percent : s.entregue_percent)
  const pontos = solucoes.map(s => ({ ...s, x: eixoX(s), y: s.meses_falha }))
  const pontoRef = ref ? [{ ...ref, referencia: true, x: eixoX(ref), y: ref.meses_falha }] : []

  const forma = ({ cx, cy, payload }) => {
    if (cx == null || cy == null) return null
    const ativo = payload.id === selecionada
    const cor = corDe(payload.id) || 'var(--orange)'
    return (
      <g style={{ cursor: 'pointer' }}>
        {ativo && <circle cx={cx} cy={cy} r={11} fill="none" stroke="var(--text)" strokeWidth={2} />}
        <circle cx={cx} cy={cy} r={corDe(payload.id) ? 7 : 5} fill={cor} fillOpacity={ativo ? 1 : 0.78} stroke="var(--card)" strokeWidth={1.5} />
      </g>
    )
  }
  const formaRef = ({ cx, cy }) => (cx == null || cy == null ? null : (
    <path d={`M${cx - 7},${cy - 7}L${cx + 7},${cy + 7}M${cx + 7},${cy - 7}L${cx - 7},${cy + 7}`} stroke="var(--red)" strokeWidth={3} strokeLinecap="round" />
  ))

  return (
    <Card style={{ padding: 16 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginBottom: 4 }}>
        <Scale size={16} color="var(--orange)" />
        <span style={{ fontSize: 13.5, fontWeight: 900 }}>Fronteira de Pareto: segurança × água entregue</span>
      </div>
      <p style={{ fontSize: 11, color: 'var(--text-light)', margin: '0 0 12px' }}>
        {solucoes.length} soluções não dominadas ({num(dados.avaliacoes, 0)} simulações), critério {gradual ? 'racionamento gradual' : 'volume total'}. Nenhuma delas melhora a segurança sem piorar a entrega de água. Clique em um ponto para ver as curvas e aplicar no Simulador.
      </p>

      <div className="opt-pareto-cards">
        {DESTAQUES.map(({ chave, titulo, Icone, cor, vazio }) => {
          const id = destaques[chave]
          const s = id == null ? null : solucoes[id]
          return (
            <button
              key={chave}
              type="button"
              className={`opt-pareto-card ${s && id === selecionada ? 'active' : ''}`}
              style={{ '--cor-destaque': cor }}
              disabled={!s}
              onClick={() => s && onSelect(id)}
            >
              <span className="opt-pareto-card-title"><Icone size={14} /> {titulo}</span>
              <span className="opt-pareto-card-text">{s ? resumoSolucao(s) : vazio}</span>
            </button>
          )
        })}
        {ref && (
          <div className="opt-pareto-card ref" style={{ '--cor-destaque': 'var(--red)' }}>
            <span className="opt-pareto-card-title"><X size={14} /> Sem níveis meta</span>
            <span className="opt-pareto-card-text">{resumoSolucao(ref)}</span>
          </div>
        )}
      </div>

      <div data-chart-name="fronteira_pareto" style={{ height: 300 }}>
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 12, right: 18, bottom: 18, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--grade)" />
            <XAxis type="number" dataKey="x" name={gradual ? 'Déficit quadrático médio' : 'Água entregue'} domain={['auto', 'auto']}
              reversed={gradual} tickFormatter={v => `${num(v)}%`}
              tick={{ fill: 'var(--text-light)', fontSize: 11 }} tickLine={false}
              label={{ value: gradual ? 'Déficit quadrático médio (% da demanda, menor à direita)' : 'Água entregue (% da demanda)', position: 'insideBottom', offset: -10, fill: 'var(--text-light)', fontSize: 11 }} />
            <YAxis type="number" dataKey="y" name="Meses com falha" allowDecimals={false}
              tick={{ fill: 'var(--text-light)', fontSize: 11 }} tickLine={false}
              label={{ value: 'Meses com falha', angle: -90, position: 'insideLeft', offset: 14, fill: 'var(--text-light)', fontSize: 11 }} />
            <ZAxis range={[60, 60]} />
            <Tooltip content={<ParetoTooltip />} cursor={{ strokeDasharray: '3 3' }} />
            <Scatter name="Soluções" data={pontos} shape={forma} isAnimationActive={false}
              line={{ stroke: 'var(--border)', strokeWidth: 1.5 }} onClick={p => onSelect(p?.payload?.id ?? p?.id)} />
            {pontoRef.length > 0 && <Scatter name="Sem níveis meta" data={pontoRef} shape={formaRef} isAnimationActive={false} />}
          </ScatterChart>
        </ResponsiveContainer>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 10, marginTop: 6 }}>
        <button className="opt-btn opt-ghost" style={{ padding: '6px 9px' }} aria-label="Solução anterior"
          disabled={selecionada <= 0} onClick={() => onSelect(selecionada - 1)}><ChevronLeft size={14} /></button>
        <span style={{ fontSize: 11.5, fontWeight: 800, color: 'var(--text-mid)' }}>Solução {selecionada + 1} de {solucoes.length}</span>
        <button className="opt-btn opt-ghost" style={{ padding: '6px 9px' }} aria-label="Próxima solução"
          disabled={selecionada >= solucoes.length - 1} onClick={() => onSelect(selecionada + 1)}><ChevronRight size={14} /></button>
      </div>
    </Card>
  )
}

function MetricasSolucao({ s, isMulti = false }) {
  const falhaOtimizadaMulti = isMulti || s.indicador_falha_otimizado === 'meses_falha_qualquer_unidade'
  const col = s.indicadores?.colapso_operacional
  const colTxt = col?.definido ? `${col.meses_colapso} m` : 'Não definido'
  const colDetalhe = col?.definido ? `${col.episodios_colapso} ep. (≤${num(col.fracao_minima_atendimento_percent, 1)}%)` : 'limite não informado'
  const defPlan = s.deficit_planejado_hm3 ?? s.indicadores?.deficit_planejado_hm3
  const defNPlan = s.deficit_nao_planejado_hm3 ?? s.indicadores?.deficit_nao_planejado_hm3
  const defTot = s.deficit_total_hm3 ?? s.indicadores?.deficit_total_hm3 ?? s.deficit_hm3
  const itens = [
    [
      falhaOtimizadaMulti ? 'Meses c/ falha (≥1 unid.)' : 'Meses com falha na regra',
      `${s.meses_falha}`,
      falhaOtimizadaMulti ? `indicador otimizado · ${num(s.garantia_percent)}%` : `${num(s.garantia_percent)}% de garantia`,
    ],
    ...(falhaOtimizadaMulti && s.indicadores_sistema
      ? [['Falha simultânea', `${s.indicadores_sistema.meses_falha_simultanea ?? 0}`, 'unidades com demanda']]
      : []),
    ['Água entregue', `${num(s.entregue_percent)}%`, `${num(s.entregue_hm3)} hm³`],
    ['Vazão média', `${num(s.vazao_media_lps)} L/s`, 'entregue no período'],
    ['Déficit planejado', `${num(defPlan)} hm³`, 'D − A (racionamento)'],
    ['Déficit não planejado', `${num(defNPlan)} hm³`, 'A − R (falha na regra)'],
    ['Déficit total', `${num(defTot)} hm³`, 'D − R'],
    ['Déficit quadrático', `${num(s.deficit_quadratico_percent, 2)}%`, 'médio, da demanda'],
    ['Racionamento', `${s.meses_racionamento}`, 'meses abaixo do Normal'],
    ['Colapso operacional', colTxt, colDetalhe],
    ['Volume mínimo', `${num(s.volume_minimo_percent)}%`, 'da capacidade'],
  ]
  return (
    <div className="opt-metricas">
      {itens.map(([rotulo, valor, detalhe]) => (
        <div key={rotulo} className="opt-metrica">
          <span className="opt-metrica-rotulo">{rotulo}</span>
          <strong>{valor}</strong>
          <span className="opt-metrica-detalhe">{detalhe}</span>
        </div>
      ))}
    </div>
  )
}

export default function OtimizadorMeta({ apiUrl, onApplyCurvas, acudeInicial, darkMode = false }) {
  const api = useMemo(() => makeApi(apiUrl), [apiUrl])
  const [lista, setLista] = useState([])
  const [resInfo, setResInfo] = useState([])
  const [presets, setPresets] = useState([])
  const [escopo, setEscopo] = useState('unico')
  const [presetMulti, setPresetMulti] = useState('')
  const [modoMulti, setModoMulti] = useState('Série')
  const [vazaoConjMulti, setVazaoConjMulti] = useState(0.5)
  const [atendTransfMulti, setAtendTransfMulti] = useState(100)
  const [divParcialMulti, setDivParcialMulti] = useState(false)
  const [multiItens, setMultiItens] = useState([
    { nome: '', demandaM3s: 0.342, volInicialPct: 50, gatilhoPct: 30, volumeMinimoPct: 0, fracDurb: [...DEFAULT_SCENARIO.fracDurb], garantiaReq: [...DEFAULT_SCENARIO.garantiaReq] },
    { nome: '', demandaM3s: 0.272, volInicialPct: 50, gatilhoPct: 0, volumeMinimoPct: 0, fracDurb: [...DEFAULT_SCENARIO.fracDurb], garantiaReq: [...DEFAULT_SCENARIO.garantiaReq] },
  ])
  const [calendarioMeses, setCalendarioMeses] = useState('padrao_30')
  const [volumeMinimoUnicoPct, setVolumeMinimoUnicoPct] = useState(0)
  const [limiteColapso, setLimiteColapso] = useState('')
  const [resVisualizadoIdx, setResVisualizadoIdx] = useState(0)
  const [reservatorio, setReservatorio] = useState('')
  const [bounds, setBounds] = useState({ anoMin: 1911, mesMin: 1, anoMax: 2021, mesMax: 12 })
  const [prob, setProb] = useState(0.25)
  const [iters, setIters] = useState(50)
  const [metodo, setMetodo] = useState('pso')
  const [populacao, setPopulacao] = useState(80)
  const [geracoes, setGeracoes] = useState(60)
  const [larguraMinima, setLarguraMinima] = useState(5)
  const [larguraMinimaPso, setLarguraMinimaPso] = useState(0)
  const [nivelMinPct, setNivelMinPct] = useState(10)
  const [nivelMaxPct, setNivelMaxPct] = useState(90)
  const [criterioEntrega, setCriterioEntrega] = useState('gradual')
  const [selecaoPorCenario, setSelecaoPorCenario] = useState({})
  const [ninicio, setNinicio] = useState(7)
  const [mesIni, setMesIni] = useState(1)
  const [anoIni, setAnoIni] = useState(1911)
  const [mesFim, setMesFim] = useState(12)
  const [anoFim, setAnoFim] = useState(2021)
  const [scenarios, setScenarios] = useState(() => [{ ...createScenario(1), id: 'cenario-1', name: 'Cenário 1' }])
  const [activeScenarioId, setActiveScenarioId] = useState('cenario-1')
  const [loadingId, setLoadingId] = useState(null)
  const [progressByScenario, setProgressByScenario] = useState({})
  const [resultsByScenario, setResultsByScenario] = useState({})
  const [msg, setMsg] = useState(null)
  const [refAreaLeft, setRefAreaLeft] = useState(null)
  const [refAreaRight, setRefAreaRight] = useState(null)
  const [zoomDomain, setZoomDomain] = useState(null)
  const levelsChartRef = useRef(null)
  const volumeChartRef = useRef(null)
  const [menuExportar, setMenuExportar] = useState(false)
  const refExportar = useRef(null)

  useEffect(() => {
    if (!menuExportar) return
    const fechar = e => { if (!refExportar.current?.contains(e.target)) setMenuExportar(false) }
    const esc = e => { if (e.key === 'Escape') setMenuExportar(false) }
    document.addEventListener('mousedown', fechar)
    document.addEventListener('keydown', esc)
    return () => { document.removeEventListener('mousedown', fechar); document.removeEventListener('keydown', esc) }
  }, [menuExportar])

  const scenario = scenarios.find(s => s.id === activeScenarioId) || scenarios[0]
  const resultadoBruto = resultsByScenario[activeScenarioId] || null
  const isPareto = resultadoBruto?.metodo === 'nsga2'
  const solucoesPareto = isPareto ? (resultadoBruto.solucoes || []) : []
  const selecionada = Math.min(
    solucoesPareto.length - 1,
    selecaoPorCenario[activeScenarioId] ?? resultadoBruto?.destaques?.equilibrio ?? 0,
  )
  // no NSGA-II o resultado exibido (curvas, volumes, exportações) é o da solução escolhida na fronteira
  const result = isPareto
    ? (solucoesPareto.length ? { ...resultadoBruto, ...solucoesPareto[selecionada] } : null)
    : resultadoBruto
  const selecionarSolucao = (indice) => {
    if (indice == null || indice < 0 || indice >= solucoesPareto.length) return
    setSelecaoPorCenario(prev => ({ ...prev, [activeScenarioId]: indice }))
  }
  const loading = loadingId === activeScenarioId
  const progress = progressByScenario[activeScenarioId] || 0

  useEffect(() => {
    Promise.all([api.reservatorios(), api.reservatoriosInfo(), api.presets()])
      .then(([data, info, pr]) => {
        const itens = data.lista || []
        setLista(itens)
        setResInfo(Array.isArray(info) ? info : [])
        setPresets(Array.isArray(pr) ? pr : [])
        const doMapa = itens.includes(acudeInicial?.nome) ? acudeInicial.nome : ''
        setReservatorio(prev => doMapa || prev || itens[0] || '')
        setMultiItens(prev => {
          if (prev.every(it => it.nome)) return prev
          const n0 = itens.includes('Quixeramobim') ? 'Quixeramobim' : (itens[0] || '')
          const n1 = itens.includes('Fogareiro') ? 'Fogareiro' : (itens[1] || itens[0] || '')
          return [
            { ...prev[0], nome: prev[0]?.nome || n0 },
            { ...prev[1], nome: prev[1]?.nome || n1 },
          ]
        })
      })
      .catch(e => setMsg({ type: 'error', text: e.message }))
  }, [api])

  const multiNomesKey = multiItens.map(it => it.nome).filter(Boolean).join('|')

  useEffect(() => {
    if (escopo === 'multi') {
      const nomes = multiItens.map(it => it.nome).filter(Boolean)
      if (nomes.length < 2) return
      api.multiLimites(nomes)
        .then(data => {
          setBounds({
            anoMin: data.ano_min ?? 1911,
            mesMin: data.mes_min ?? 1,
            anoMax: data.ano_max ?? 2021,
            mesMax: data.mes_max ?? 12,
          })
          setAnoIni(data.ano_min ?? 1911)
          setMesIni(data.mes_min ?? 1)
          setAnoFim(data.ano_max ?? 2021)
          setMesFim(data.mes_max ?? 12)
        })
        .catch(() => {})
      return
    }
    if (!reservatorio) return
    api.limites(reservatorio)
      .then(data => {
        setBounds({
          anoMin: data.ano_min ?? 1911,
          mesMin: data.mes_min ?? 1,
          anoMax: data.ano_max ?? 2021,
          mesMax: data.mes_max ?? 12,
        })
        setAnoIni(data.ano_min ?? 1911)
        setMesIni(data.mes_min ?? 1)
        setAnoFim(data.ano_max ?? 2021)
        setMesFim(data.mes_max ?? 12)
      })
      .catch(() => {})
  }, [api, escopo, reservatorio, multiNomesKey])

  const aplicarPresetMulti = (nomePreset) => {
    setPresetMulti(nomePreset)
    const p = presets.find(x => x.nome === nomePreset)
    if (!p) return
    const modoNorm = String(p.modo || '').toLowerCase().includes('paral') ? 'Paralelo' : 'Série'
    setModoMulti(modoNorm)
    setVazaoConjMulti(lpsToM3s(p.vazao_transferencia_lps ?? 0))
    setAtendTransfMulti(p.atendimento_transferencia_percent ?? 100)
    const defsFaixas = defaultsForBands(scenario?.quantidadeFaixas || 4)
    const novos = (p.reservatorios || []).slice(0, 4).map((cod, idx) => {
      const info = resInfo.find(r => String(r.COD) === String(cod) || r.CORPO === cod)
      const defs = p.defaults?.[String(cod)] || {}
      return {
        nome: info?.CORPO || String(cod),
        demandaM3s: lpsToM3s(defs.demanda_lps ?? 0),
        volInicialPct: defs.vol_inicial_percent ?? 50,
        gatilhoPct: defs.gatilho_percent ?? (idx === 0 ? 30 : 0),
        fracDurb: [...defsFaixas.fracDurb],
        garantiaReq: [...defsFaixas.garantiaReq],
      }
    })
    if (novos.length >= 2) setMultiItens(novos)
  }

  const updateMultiItem = (idx, patch) => {
    setPresetMulti('')
    setMultiItens(prev => prev.map((it, i) => (i === idx ? { ...it, ...patch } : it)))
  }

  const setMultiArray = (resIdx, field, nivelIdx, value) => {
    setMultiItens(prev => prev.map((it, i) => {
      if (i !== resIdx) return it
      const arr = [...(it[field] || defaultsForBands(scenario.quantidadeFaixas)[field])]
      arr[nivelIdx] = value
      return { ...it, [field]: arr }
    }))
  }

  const copiarParametrosDoPrimeiro = (resIdx) => {
    setMultiItens(prev => {
      const ref = prev[0]
      if (!ref) return prev
      return prev.map((it, i) => (i === resIdx ? {
        ...it,
        fracDurb: [...(ref.fracDurb || defaultsForBands(scenario.quantidadeFaixas).fracDurb)],
        garantiaReq: [...(ref.garantiaReq || defaultsForBands(scenario.quantidadeFaixas).garantiaReq)],
      } : it))
    })
  }

  const addMultiItem = () => {
    if (multiItens.length >= 4) return
    const usados = new Set(multiItens.map(it => it.nome))
    const prox = lista.find(n => !usados.has(n)) || lista[0] || ''
    const defsFaixas = defaultsForBands(scenario?.quantidadeFaixas || 4)
    setPresetMulti('')
    setMultiItens(prev => [...prev, {
      nome: prox,
      demandaM3s: 0.05,
      volInicialPct: 50,
      gatilhoPct: 0,
      volumeMinimoPct: 0,
      fracDurb: [...defsFaixas.fracDurb],
      garantiaReq: [...defsFaixas.garantiaReq],
    }])
  }

  const removeMultiItem = (idx) => {
    if (multiItens.length <= 2) return
    setPresetMulti('')
    setMultiItens(prev => prev.filter((_, i) => i !== idx))
  }

  const updateScenario = (updater) => {
    setScenarios(prev => prev.map(item => {
      if (item.id !== activeScenarioId) return item
      const patch = typeof updater === 'function' ? updater(item) : updater
      return { ...item, ...patch }
    }))
  }

  const setArray = (field, idx, value) => {
    updateScenario(prev => {
      const arr = [...prev[field]]
      arr[idx] = value
      return { [field]: arr }
    })
  }

  const setFaixaNome = (idx, value) => {
    updateScenario(prev => {
      const labels = [...(prev.labels || labelsForBands(prev.quantidadeFaixas))]
      labels[idx] = value
      return { labels }
    })
  }

  const setCorNivel = (idx, cor) => {
    updateScenario(prev => {
      const cores = [...(prev.cores || [])]
      cores[idx] = cor
      return { cores }
    })
  }

  const restoreFaixaNome = (idx) => {
    if (String(scenario.labels?.[idx] || '').trim()) return
    setFaixaNome(idx, labelsForBands(scenario.quantidadeFaixas)[idx])
  }

  const setQuantidadeFaixas = (value) => {
    const quantidadeFaixas = Math.min(MAX_FAIXAS, Math.max(2, Number(value) || 2))
    const defaults = defaultsForBands(quantidadeFaixas)
    const resize = (values, fallback) => Array.from(
      { length: quantidadeFaixas },
      (_, index) => Number(values?.[index] ?? fallback[index])
    )
    updateScenario(prev => ({
      quantidadeFaixas,
      labels: Array.from(
        { length: quantidadeFaixas },
        (_, index) => prev.labels?.[index] ?? defaults.labels[index]
      ),
      fracDurb: resize(prev.fracDurb, defaults.fracDurb),
      fracDsup: resize(prev.fracDsup, defaults.fracDsup),
      garantiaReq: resize(prev.garantiaReq, defaults.garantiaReq),
    }))
    setMultiItens(prev => prev.map(it => ({
      ...it,
      fracDurb: resize(it.fracDurb, defaults.fracDurb),
      garantiaReq: resize(it.garantiaReq, defaults.garantiaReq),
    })))
    setResultsByScenario(prev => ({ ...prev, [activeScenarioId]: null }))
    setZoomDomain(null)
  }

  const addScenario = () => {
    const novo = createScenario(scenarios.length + 1)
    setScenarios(prev => [...prev, novo])
    setActiveScenarioId(novo.id)
    setMsg(null)
    setZoomDomain(null)
  }

  const removeScenario = (id) => {
    if (scenarios.length <= 1) return
    const nextScenarios = scenarios.filter(s => s.id !== id)
    setScenarios(nextScenarios)
    if (activeScenarioId === id) setActiveScenarioId(nextScenarios[0]?.id || 'cenario-1')
    setResultsByScenario(prev => {
      const next = { ...prev }
      delete next[id]
      return next
    })
    setProgressByScenario(prev => {
      const next = { ...prev }
      delete next[id]
      return next
    })
  }

  const handleRun = async () => {
    const modoMultiAtivo = escopo === 'multi'
    if (!modoMultiAtivo && !reservatorio) return
    if (modoMultiAtivo) {
      if (multiItens.length < 2 || multiItens.some(it => !it.nome)) {
        setMsg({ type: 'error', text: 'Selecione pelo menos 2 reservatórios para a otimização multi-reservatório.' })
        return
      }
      const demandaTotalSistema = multiItens.reduce((acc, it) => acc + (Number(it.demandaM3s) || 0), 0)
        + (modoMulti === 'Paralelo' ? (Number(vazaoConjMulti) || 0) : 0)
      if (demandaTotalSistema <= 0) {
        setMsg({ type: 'error', text: 'Informe ao menos uma demanda (ou demanda conjunta em Paralelo) maior que zero.' })
        return
      }
    }
    const nomesConfigurados = (scenario.labels || []).map(label => String(label).trim())
    if (nomesConfigurados.length !== scenario.quantidadeFaixas || nomesConfigurados.some(nome => !nome)) {
      setMsg({ type: 'error', text: 'Preencha o nome de todos os níveis de operação.' })
      return
    }
    if (new Set(nomesConfigurados.map(nome => nome.toLocaleLowerCase('pt-BR'))).size !== nomesConfigurados.length) {
      setMsg({ type: 'error', text: 'Use um nome diferente para cada nível de operação.' })
      return
    }
    const scenarioId = activeScenarioId
    const scenarioSnapshot = scenario
    setLoadingId(scenarioId)
    setProgressByScenario(prev => ({ ...prev, [scenarioId]: 0 }))
    setResultsByScenario(prev => ({ ...prev, [scenarioId]: null }))
    setSelecaoPorCenario(prev => ({ ...prev, [scenarioId]: undefined }))
    setResVisualizadoIdx(0)
    setMsg(null)
    setZoomDomain(null)

    const usarPareto = metodo === 'nsga2'
    const nMin = Math.min(85, Math.max(5, Number(nivelMinPct) || 10)) / 100
    const nMax = Math.min(98, Math.max(nMin * 100 + 5, Number(nivelMaxPct) || 90)) / 100
    const largPso = Math.min(25, Math.max(0, Number(larguraMinimaPso) || 0)) / 100
    const largPareto = Math.min(25, Math.max(0, Number(larguraMinima) || 0)) / 100
    let responsePromise
    if (modoMultiAtivo) {
      const defs = defaultsForBands(scenarioSnapshot.quantidadeFaixas)
      const comumMulti = {
        cenario_id: scenarioId,
        modo: modoMulti,
        vazao_conjunta_m3s: Math.max(0, Number(vazaoConjMulti) || 0),
        atendimento_transferencia: Math.min(100, Math.max(0, Number(atendTransfMulti) || 100)),
        divisao_parcial_paralelo: Boolean(divParcialMulti),
        reservatorios: multiItens.map(it => ({
          nome: it.nome,
          demanda_m3s: Math.max(0, Number(it.demandaM3s) || 0),
          vol_inicial_percent: Math.min(100, Math.max(0, Number(it.volInicialPct) || 50)),
          gatilho_percent: Math.min(100, Math.max(0, Number(it.gatilhoPct) || 0)),
          volume_minimo_percent: Math.min(100, Math.max(0, Number(it.volumeMinimoPct) || 0)),
          frac_durb: (it.fracDurb?.length === scenarioSnapshot.quantidadeFaixas) ? it.fracDurb : defs.fracDurb,
          garantia_req: (it.garantiaReq?.length === scenarioSnapshot.quantidadeFaixas) ? it.garantiaReq : defs.garantiaReq,
        })),
        prob,
        ninicio,
        mes_inicio: mesIni,
        ano_inicio: anoIni,
        mes_fim: mesFim,
        ano_fim: anoFim,
        frac_durb: (multiItens[0]?.fracDurb?.length === scenarioSnapshot.quantidadeFaixas) ? multiItens[0].fracDurb : scenarioSnapshot.fracDurb,
        quantidade_faixas: scenarioSnapshot.quantidadeFaixas,
        faixas_nomes: nomesConfigurados,
        nivel_min: nMin,
        nivel_max: nMax,
        calendario_meses: calendarioMeses,
        limite_colapso_deficit_percent: (limiteColapso === '' || limiteColapso === null) ? null : Number(limiteColapso),
      }
      const payloadMulti = usarPareto
        ? { ...comumMulti, populacao, geracoes, seed: 1, largura_minima: largPareto, criterio_entrega: criterioEntrega }
        : { ...comumMulti, iters, largura_minima: largPso, garantia_req: (multiItens[0]?.garantiaReq?.length === scenarioSnapshot.quantidadeFaixas) ? multiItens[0].garantiaReq : scenarioSnapshot.garantiaReq }
      responsePromise = usarPareto ? api.multiPareto(payloadMulti) : api.multiSimular(payloadMulti)
    } else {
      const comum = {
        cenario_id: scenarioId,
        reservatorio,
        prob,
        ninicio,
        mes_inicio: mesIni,
        ano_inicio: anoIni,
        mes_fim: mesFim,
        ano_fim: anoFim,
        durb_m3s: scenarioSnapshot.durb,
        dsupl_m3s: scenarioSnapshot.dsupl,
        frac_durb: scenarioSnapshot.fracDurb,
        frac_dsup: scenarioSnapshot.fracDsup,
        quantidade_faixas: scenarioSnapshot.quantidadeFaixas,
        faixas_nomes: nomesConfigurados,
        nivel_min: nMin,
        nivel_max: nMax,
        calendario_meses: calendarioMeses,
        volume_minimo_percent: Math.min(100, Math.max(0, Number(volumeMinimoUnicoPct) || 0)),
        limite_colapso_deficit_percent: (limiteColapso === '' || limiteColapso === null) ? null : Number(limiteColapso),
      }
      const payload = usarPareto
        ? { ...comum, populacao, geracoes, seed: 1, largura_minima: largPareto, criterio_entrega: criterioEntrega }
        : { ...comum, iters, largura_minima: largPso, garantia_req: scenarioSnapshot.garantiaReq }
      responsePromise = usarPareto ? api.pareto(payload) : api.simular(payload)
    }

    try {
      const response = await responsePromise
      if (!response.ok || !response.body) throw new Error('Falha ao iniciar otimização')
      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const chunks = buffer.split('\n\n')
        buffer = chunks.pop() || ''
        for (const chunk of chunks) {
          if (!chunk.startsWith('data: ')) continue
          const data = JSON.parse(chunk.slice(6))
          if (data.status === 'progresso') {
            setProgressByScenario(prev => ({ ...prev, [scenarioId]: Math.round((data.iteracao / data.total_iteracoes) * 100) }))
          } else if (data.status === 'sucesso') {
            if (usarPareto && !data.solucoes?.length) {
              setMsg({ type: 'error', text: 'O NSGA-II não encontrou soluções viáveis. Aumente a população ou as gerações.' })
              continue
            }
            setProgressByScenario(prev => ({ ...prev, [scenarioId]: 100 }))
            setResultsByScenario(prev => ({ ...prev, [scenarioId]: data }))
          } else if (data.status === 'erro') {
            setMsg({ type: 'error', text: data.mensagem || 'Erro na otimização' })
          }
        }
      }
    } catch (e) {
      setMsg({ type: 'error', text: e.message })
    } finally {
      setLoadingId(null)
    }
  }

  const isMultiResult = Boolean(resultadoBruto?.multi && result?.reservatorios?.length)
  const resListaResult = isMultiResult ? result.reservatorios : []
  const idxResVis = Math.min(Math.max(0, resVisualizadoIdx), Math.max(0, resListaResult.length - 1))
  const resAtivoResult = isMultiResult ? resListaResult[idxResVis] : null
  const resultVisualizado = isMultiResult && resAtivoResult
    ? {
        ...resAtivoResult,
        mes_inicio: resultadoBruto.mes_inicio,
        ano_inicio: resultadoBruto.ano_inicio,
        faixas_nomes: result.faixas_nomes,
      }
    : result
  const nomeVisualizado = isMultiResult
    ? (resAtivoResult?.nome || resListaResult.map(r => r.nome).join(' + '))
    : (resultadoBruto?.reservatorio || reservatorio)

  const apply = () => {
    if (isMultiResult) {
      onApplyCurvas?.({
        id: Date.now(),
        multi: true,
        modo: resultadoBruto.modo || modoMulti,
        vazao_conjunta: resultadoBruto.vazao_conjunta_m3s ?? vazaoConjMulti,
        atendimento_transferencia: resultadoBruto.atendimento_transferencia ?? atendTransfMulti,
        divisao_parcial_paralelo: Boolean(resultadoBruto.divisao_parcial_paralelo),
        periodo: {
          mes_inicial: MESES[(resultadoBruto.mes_inicio || mesIni || 1) - 1] || 'JAN',
          ano_inicial: resultadoBruto.ano_inicio ?? anoIni,
          mes_final: MESES[(resultadoBruto.mes_fim || mesFim || 12) - 1] || 'DEZ',
          ano_final: resultadoBruto.ano_fim ?? anoFim,
        },
        reservatorio: resListaResult.map(r => r.nome).join(' + '),
        reservatorios: resListaResult.map(r => ({
          ...r,
          faixas: curvasParaFaixas(r, scenario, true),
        })),
        result,
        scenario,
      })
      setMsg({ type: 'success', text: 'Sistema multi-reservatório e curvas otimizadas enviados ao Simulador.' })
      return
    }
    const faixas = curvasParaFaixas(result, scenario)
    onApplyCurvas?.({
      id: Date.now(),
      reservatorio,
      faixas,
      result,
      scenario,
    })
    setMsg({ type: 'success', text: 'Curvas enviadas para o simulador com reservatório e demanda preenchidos automaticamente.' })
  }

  const labelsAtivos = scenario?.labels || result?.faixas_nomes || labelsForBands(scenario?.quantidadeFaixas)
  const coresAtivas = CURVE_COLORS.map((_, i) => corNivel(scenario, i))

  const performanceRows = () => {
    if (isMultiResult && resAtivoResult) {
      const fracRes = resAtivoResult.frac_durb || multiItens[idxResVis]?.fracDurb || scenario.fracDurb
      const reqRes = resAtivoResult.garantias_requeridas || multiItens[idxResVis]?.garantiaReq || scenario.garantiaReq
      const obtRes = resAtivoResult.garantias_obtidas || result?.garantias_obtidas || []
      const demBase = Number(resAtivoResult.demanda_m3s || 0)
        + (resultadoBruto.modo === 'Paralelo' && idxResVis === 0 ? Number(resultadoBruto.vazao_conjunta_m3s || 0) : 0)
      return labelsAtivos.map((label, i) => ({
        'Nível Operacional': label,
        'Vazão Total (L/s)': Number((demBase * Number(fracRes[i] || 0) * 1000).toFixed(3)),
        ...(isPareto ? {} : { 'Garantia Requerida': Number(((Number(reqRes[i] || 0)) * 100).toFixed(2)) }),
        'Garantia Obtida': Number(((Number(obtRes[i] || 0)) * 100).toFixed(2)),
        _exigida: Number(reqRes[i] || 0),
        _obtida: Number(obtRes[i] || 0),
      }))
    }
    return labelsAtivos.map((label, i) => {
      const vazaoTotal = (Number(scenario.durb || 0) * Number(scenario.fracDurb[i] || 0))
        + (Number(scenario.dsupl || 0) * Number(scenario.fracDsup[i] || 0))
      const exigida = Number(scenario.garantiaReq[i] || 0)
      const obtida = Number(result?.garantias_obtidas?.[i] || 0)
      return {
        'Nível Operacional': label,
        'Vazão Total (L/s)': Number((vazaoTotal * 1000).toFixed(3)),
        ...(isPareto ? {} : { 'Garantia Requerida': Number((exigida * 100).toFixed(2)) }),
        'Garantia Obtida': Number((obtida * 100).toFixed(2)),
        _exigida: exigida,
        _obtida: obtida,
      }
    })
  }

  const nomesResultado = result?.faixas_nomes || labelsForBands(scenario?.quantidadeFaixas)
  const simulationRows = () => (resultVisualizado?.simulacao_historica || []).map(d => {
    const diasMes = Number(d['Dias no Mês']) || 30
    const fator = diasMes * 0.0864
    return {
      'Mês/Ano': d.Data,
      'Dias no Mês': diasMes,
      'Armazenamento Inicial (hm³)': Number(d['Armazenamento Inicial'] || 0),
      'Armazenamento Final (hm³)': Number(d['Armazenamento Final'] || 0),
      'Afluências (hm³/mês)': Number(d['Afluências (hm³/mês)'] || 0),
      'Evaporação (hm³)': Number(d['Evaporação (hm³)'] || 0),
      'Demanda Solicitada (m³/s)': Number(d['Demanda Solicitada (m³/s)'] || 0),
      'Demanda Aplicada (m³/s)': Number(d['Demanda Aplicada (m³/s)'] ?? d['Demanda Solicitada (m³/s)'] ?? 0),
      'Demanda Atendida (m³/s)': Number(d['Demanda Atendida (m³/s)'] || 0),
      'Demanda Atendida (hm³)': Number(d['Demanda Atendida (m³/s)'] || 0) * fator,
      'Déficit Planejado (m³/s)': Number(d['Déficit Planejado (m³/s)'] || 0),
      'Déficit Não Planejado (m³/s)': Number(d['Déficit Não Planejado (m³/s)'] || 0),
      'Déficit Total (m³/s)': Number(d['Déficit Total (m³/s)'] || 0),
      'Déficit Planejado (hm³)': Number(d['Déficit Planejado (hm³)'] || 0),
      'Déficit Não Planejado (hm³)': Number(d['Déficit Não Planejado (hm³)'] || 0),
      'Déficit Total (hm³)': Number(d['Déficit Total (hm³)'] || 0),
      'Racionamento (%)': Number(d['Racionamento (%)'] || 0),
      'Vertimento (hm³)': Number(d['Vertimento (hm³)'] || 0),
      'Falha': d.Falha || 'Não',
      'Colapso Operacional': d['Colapso Operacional'] || 'N/A',
      'Modo Operação': labelsAtivos[nomesResultado.indexOf(d['Modo Operação'])] || d['Modo Operação'] || labelsAtivos[0],
    }
  })

  const paretoRows = () => solucoesPareto.map((s, i) => ({
    'Solução': i + 1,
    Destaque: DESTAQUES.filter(d => resultadoBruto.destaques?.[d.chave] === i).map(d => d.titulo).join(', '),
    'Indicador de Falha Otimizado': s.indicador_falha_otimizado || (isMultiResult ? 'meses_falha_qualquer_unidade' : 'meses_falha_na_regra'),
    'Meses com Falha': s.meses_falha,
    ...(isMultiResult && s.indicadores_sistema ? { 'Meses com Falha Simultânea': s.indicadores_sistema.meses_falha_simultanea } : {}),
    'Garantia (%)': s.garantia_percent,
    'Água Entregue (%)': s.entregue_percent,
    'Água Entregue (hm³)': s.entregue_hm3,
    'Vazão Média (L/s)': s.vazao_media_lps,
    'Déficit Planejado (hm³)': s.deficit_planejado_hm3 ?? s.indicadores?.deficit_planejado_hm3 ?? null,
    'Déficit Não Planejado (hm³)': s.deficit_nao_planejado_hm3 ?? s.indicadores?.deficit_nao_planejado_hm3 ?? null,
    'Déficit Total (hm³)': s.deficit_total_hm3 ?? s.indicadores?.deficit_total_hm3 ?? s.deficit_hm3,
    'Déficit (hm³)': s.deficit_hm3,
    'Déficit Quadrático Médio (%)': s.deficit_quadratico_percent,
    'Meses em Racionamento': s.meses_racionamento,
    'Meses em Colapso': s.indicadores?.colapso_operacional?.definido ? s.indicadores.colapso_operacional.meses_colapso : 'Não definido',
    'Volume Mínimo (%)': s.volume_minimo_percent,
    ...Object.fromEntries((s.niveis_meta || []).map((n, k) => [`Nível Meta ${labelsAtivos[k + 1] || k + 1}`, Number(n.toFixed(4))])),
  }))

  const exportCurvesCSV = () => {
    if (!resultVisualizado?.matriz_curvas) return
    let csv = `Mês;${labelsAtivos.slice(1).join(';')}\n`
    MESES.forEach((mes, i) => {
      csv += `${mes};${resultVisualizado.matriz_curvas.map(curve => (Number(curve[i] || 0) * 100).toFixed(2)).join(';')}\n`
    })
    downloadText(`curvas_${safeName(nomeVisualizado)}.csv`, csv)
  }

  const exportVolumesCSV = () => {
    if (!resultVisualizado?.volumes_historicos?.length) return
    let csv = 'Data;Volume Absoluto (hm³);Volume Percentual (%)\n'
    const simMesIni = resultVisualizado.mes_inicio ?? mesIni
    const simAnoIni = resultVisualizado.ano_inicio ?? anoIni
    const cap = resultVisualizado.capacidade_hm3 || 1
    resultVisualizado.volumes_historicos.forEach((vol, index) => {
      const mesDoAno = (simMesIni - 1 + index) % 12
      const anoAtual = simAnoIni + Math.floor((simMesIni - 1 + index) / 12)
      csv += `${MESES[mesDoAno]}/${anoAtual};${Number(vol).toFixed(2)};${((Number(vol) / cap) * 100).toFixed(2)}\n`
    })
    downloadText(`volumes_${safeName(nomeVisualizado)}.csv`, csv)
  }

  const exportSimulationExcel = () => {
    const rows = simulationRows()
    if (!rows.length) return
    const wb = XLSX.utils.book_new()
    XLSX.utils.book_append_sheet(wb, XLSX.utils.json_to_sheet(rows), 'Simulação')
    XLSX.writeFile(wb, `simulacao_${safeName(nomeVisualizado)}.xlsx`)
  }

  const exportOptimizationExcel = () => {
    if (!result) return
    const wb = XLSX.utils.book_new()
    XLSX.utils.book_append_sheet(
      wb,
      XLSX.utils.json_to_sheet(performanceRows().map(({ _exigida, _obtida, ...limpo }) => limpo)),
      'Desempenho',
    )
    if (isMultiResult) {
      resListaResult.forEach((rItem, idx) => {
        const prefix = `R${idx + 1}_${String(rItem.nome || '').replace(/[\\/?*[\]:]/g, '').slice(0, 18)}`
        XLSX.utils.book_append_sheet(wb, XLSX.utils.json_to_sheet(curvasParaFaixas(rItem, scenario, true)), `${prefix}_Curvas`.slice(0, 31))
      })
    } else {
      XLSX.utils.book_append_sheet(wb, XLSX.utils.json_to_sheet(curvasParaFaixas(result, scenario)), 'Curvas')
    }
    XLSX.utils.book_append_sheet(wb, XLSX.utils.json_to_sheet(buildHistoricalVolumeData(resultVisualizado, mesIni, anoIni, labelsAtivos).map(d => ({
      Data: d.data,
      'Volume Percentual (%)': d.origVol,
      Estado: labelsAtivos[d.origEstado],
    }))), 'Volumes')
    const rows = simulationRows()
    if (rows.length) XLSX.utils.book_append_sheet(wb, XLSX.utils.json_to_sheet(rows), 'Simulação')
    if (isPareto) XLSX.utils.book_append_sheet(wb, XLSX.utils.json_to_sheet(paretoRows()), 'Fronteira de Pareto')
    XLSX.writeFile(wb, `otimizacao_${safeName(nomeVisualizado)}.xlsx`)
  }

  const exportOptimizationReport = async () => {
    if (!result) return
    setMsg({ type: 'success', text: 'Gerando relat\u00f3rio visual...' })
    try {
      const [levelsImage, volumeImage] = await Promise.all([
        elementToPngDataUrl(levelsChartRef.current),
        elementToPngDataUrl(volumeChartRef.current),
      ])
      const performance = performanceRows()
      const curves = curvasParaFaixas(result, scenario)
      const performanceHtml = performance.map(row => `
        <tr>
          <td>${escapeHtml(row['Nível Operacional'])}</td>
          <td>${escapeHtml(row['Vazão Total (L/s)'])}</td>
          ${isPareto ? '' : `<td>${escapeHtml(row['Garantia Requerida'])}%</td>`}
          <td>${escapeHtml(row['Garantia Obtida'])}%</td>
        </tr>`).join('')
      const paretoHtml = isPareto ? `
  <h2>Solu&ccedil;&atilde;o escolhida na fronteira de Pareto (NSGA-II)</h2>
  <div class="meta">
    <div><b>Meses com falha</b>${escapeHtml(result.meses_falha)} (${escapeHtml(num(result.garantia_percent))}% de garantia)</div>
    <div><b>&Aacute;gua entregue</b>${escapeHtml(num(result.entregue_percent))}% da demanda</div>
    <div><b>Vaz&atilde;o m&eacute;dia</b>${escapeHtml(num(result.vazao_media_lps))} L/s</div>
    <div><b>Meses em racionamento</b>${escapeHtml(result.meses_racionamento)}</div>
  </div>
  <p>Solu&ccedil;&atilde;o ${selecionada + 1} de ${solucoesPareto.length}. Sem n&iacute;veis meta: ${escapeHtml(resumoSolucao(resultadoBruto.referencia_sem_racionamento || {}))}.</p>` : ''
      const curvesHtml = curves.map(row => `
        <tr>
          <td>${escapeHtml(row.Faixa)}</td>
          ${MESES.map(month => `<td>${escapeHtml(row[month])}</td>`).join('')}
        </tr>`).join('')
      const html = `<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Relat&oacute;rio da otimiza&ccedil;&atilde;o - ${escapeHtml(reservatorio)}</title>
  <style>
    body{font-family:'Fira Sans',sans-serif;margin:0;color:#0f172a;background:#fff}main{max-width:1120px;margin:0 auto;padding:32px}
    h1{font-size:24px;margin:0 0 5px}h2{font-size:16px;margin:28px 0 10px;color:#075985}p{margin:4px 0;color:#475569}
    .meta{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:22px 0}.meta div{border:1px solid #dbe3ea;padding:10px}.meta b{display:block;font-size:11px;color:#5b6b7d;margin-bottom:4px}
    figure{margin:12px 0 24px;border:1px solid #dbe3ea;padding:12px;break-inside:avoid}figure img{display:block;width:100%;height:auto}figcaption{font-size:12px;font-weight:700;margin-bottom:9px}
    table{width:100%;border-collapse:collapse;font-size:11px}th,td{border:1px solid #dbe3ea;padding:7px;text-align:center}th{background:#f4f7fa;color:#475569}td:first-child,th:first-child{text-align:left;font-weight:700}
    footer{margin-top:28px;padding-top:12px;border-top:1px solid #dbe3ea;font-size:10px;color:#5b6b7d}@media print{main{max-width:none;padding:12mm}figure{page-break-inside:avoid}}
  </style>
</head>
<body><main>
  <h1>Relat&oacute;rio da otimiza&ccedil;&atilde;o de n&iacute;veis meta</h1>
  <p>${escapeHtml(reservatorio)} &middot; ${escapeHtml(scenario.name)}</p>
  <div class="meta">
    <div><b>Demanda</b>${escapeHtml(m3sToLps(scenario.durb))} L/s</div>
    <div><b>Per&iacute;odo</b>${MESES[mesIni - 1]}/${anoIni} a ${MESES[mesFim - 1]}/${anoFim}</div>
    <div><b>Probabilidade de aflu&ecirc;ncia</b>${escapeHtml((prob * 100).toFixed(0))}%</div>
    ${isPareto
      ? `<div><b>NSGA-II</b>${escapeHtml(resultadoBruto.parametros?.populacao)} indiv&iacute;duos &times; ${escapeHtml(resultadoBruto.parametros?.geracoes)} gera&ccedil;&otilde;es, crit&eacute;rio ${resultadoBruto.parametros?.criterio_entrega === 'gradual' ? 'racionamento gradual' : 'volume total'}, largura m&iacute;nima ${escapeHtml(num((resultadoBruto.parametros?.largura_minima || 0) * 100, 0))}%</div>`
      : `<div><b>Itera&ccedil;&otilde;es PSO</b>${escapeHtml(iters)}</div>`}
  </div>
  ${paretoHtml}
  ${levelsImage ? `<figure><figcaption>Curvas dos n&iacute;veis meta</figcaption><img src="${levelsImage}" alt="Curvas dos n&iacute;veis meta"></figure>` : ''}
  <h2>Desempenho por n&iacute;vel operacional</h2>
  <table><thead><tr><th>N&iacute;vel</th><th>Vaz&atilde;o total (L/s)</th>${isPareto ? '' : '<th>Garantia requerida</th>'}<th>Garantia obtida</th></tr></thead><tbody>${performanceHtml}</tbody></table>
  ${volumeImage ? `<figure><figcaption>S&eacute;rie hist&oacute;rica de volumes</figcaption><img src="${volumeImage}" alt="S&eacute;rie hist&oacute;rica de volumes"></figure>` : ''}
  <h2>Valores mensais das curvas (% do volume)</h2>
  <table><thead><tr><th>N&iacute;vel</th>${MESES.map(month => `<th>${month}</th>`).join('')}</tr></thead><tbody>${curvesHtml}</tbody></table>
  <footer>Gerado pelo Sistema de Suporte &agrave; Decis&atilde;o em ${new Date().toLocaleString('pt-BR')}.</footer>
</main></body></html>`
      downloadText(`relatorio_otimizacao_${safeName(reservatorio)}.html`, html, 'text/html;charset=utf-8;')
      setMsg({ type: 'success', text: 'Relat\u00f3rio visual exportado com gr\u00e1ficos e valores dos n\u00edveis.' })
    } catch (error) {
      setMsg({ type: 'error', text: `Falha ao gerar relat\u00f3rio: ${error.message}` })
    }
  }
  const chartModel = buildBandChartData(resultVisualizado?.matriz_curvas, labelsAtivos)
  const chartDataVolume = buildHistoricalVolumeData(resultVisualizado, mesIni, anoIni, labelsAtivos)
  const bandZoom = useBoxZoom(chartModel.data, 'mes')
  const activeDataVolume = zoomDomain ? chartDataVolume.slice(zoomDomain.start, zoomDomain.end + 1) : chartDataVolume

  const handleVolumeZoom = () => {
    if (!refAreaLeft || !refAreaRight || refAreaLeft === refAreaRight) {
      setRefAreaLeft(null)
      setRefAreaRight(null)
      return
    }
    let start = chartDataVolume.findIndex(d => d.data === refAreaLeft)
    let end = chartDataVolume.findIndex(d => d.data === refAreaRight)
    if (start < 0 || end < 0) {
      setRefAreaLeft(null)
      setRefAreaRight(null)
      return
    }
    if (start > end) [start, end] = [end, start]
    setZoomDomain({ start, end })
    setRefAreaLeft(null)
    setRefAreaRight(null)
  }

  return (
    <div className={`sim-root ${darkMode ? 'opt-dark' : ''}`} style={{ minHeight: '100vh', padding: 0 }}>
      <style>{`.sim-root{--bg:#f4f7fa;--orange:#0369a1;--orange-pale:#e0f2fe;--orange-deep:#075985;--teal:#2a9d8f;--teal-pale:#d4f5ef;--blue:#264fa3;--blue-pale:#dde8f8;--red:#d94040;--red-pale:#fde8e8;--yellow:#d4a017;--yellow-pale:#fef3cd;--text:#0f172a;--text-mid:#334155;--text-light:#5b6b7d;--border:#dbe3ea;--border-light:#edf1f5;--card:#fff;--card-2:#fff;--campo:#fff;--grade:#dbe3ea;--faixa-normal:#2a9d8f;--faixa-alerta:#d4a017;--faixa-seca:#e07b2a;--faixa-severa:#d94040;--sucesso:#10b981;--erro:#ef4444;--shadow:0 2px 16px rgba(15,23,42,.10);--radius:14px;--radius-sm:9px;--radius-xs:6px;font-family:'Fira Sans',sans-serif;background:var(--bg);color:var(--text)}.opt-layout{display:grid;grid-template-columns:320px minmax(0,1fr);gap:16px;align-items:start}.opt-side{position:sticky;top:16px;background:var(--card);border:1.5px solid var(--border);border-radius:var(--radius);box-shadow:var(--shadow);padding:16px}.opt-side-head{font-size:14px;font-weight:900;margin-bottom:12px;display:flex;gap:8px;align-items:center}.opt-section{border-top:1.5px solid var(--border-light);padding-top:10px}.opt-btn{display:inline-flex;align-items:center;justify-content:center;gap:7px;border:0;border-radius:9px;padding:9px 13px;font-size:12px;font-weight:800;cursor:pointer}.opt-primary{background:linear-gradient(135deg,var(--orange),var(--orange-deep));color:#fff}.opt-ghost{background:#fff;color:var(--text-mid);border:1.5px solid var(--border)}@keyframes opt-spin{to{transform:rotate(360deg)}}.opt-spin{animation:opt-spin 1.1s linear infinite}@media(max-width:920px){.opt-layout{grid-template-columns:1fr}.opt-side{position:relative;top:0}}`}</style>
      <style>{`.opt-layout{grid-template-columns:340px minmax(0,1fr);gap:0}.opt-side{position:sticky;top:12px;background:#fff;border:1px solid #cbd5e1;border-radius:0;box-shadow:0 10px 24px rgba(15,23,42,.12);padding:0;overflow:hidden;font-family:'Fira Code','Consolas',monospace}.opt-side-top{padding:16px;border-bottom:1px solid #cbd5e1;display:flex;flex-direction:column;gap:14px;background:#fff}.opt-side-body{padding:16px;display:flex;flex-direction:column;gap:22px;background:#fff}.opt-label{display:block;font-size:10px;text-transform:uppercase;color:#475569;font-weight:700;margin-bottom:5px}.opt-label.center{text-align:center}.opt-control-row{display:flex;align-items:center;gap:12px}.opt-control-row input[type=range]{flex:1;accent-color:#0ea5e9}.opt-mini{width:64px;text-align:center}.opt-select-wide{width:80%;margin:0 auto;display:block}.opt-period-row{display:flex;align-items:center;justify-content:center;gap:12px;margin-top:8px}.opt-period-name{width:42px;font-size:9px;text-transform:uppercase;color:#64748b}.opt-period-fields{display:flex;gap:4px}.opt-month{width:86px}.opt-year{width:86px;text-align:center}.opt-tabbar{display:flex;overflow-x:auto;border-bottom:1px solid #cbd5e1;background:#f1f5f9}.opt-tab{border:0;border-right:1px solid #cbd5e1;background:#fff;color:#0284c7;font:700 12px 'Fira Code','Consolas',monospace;padding:10px 16px}.opt-grid2{display:grid;grid-template-columns:1fr 1fr;gap:32px}.opt-matrix-title{text-align:center;font-size:10px;text-transform:uppercase;color:#475569;font-weight:700;margin:0 0 8px}.opt-matrix-labels,.opt-matrix{display:grid;grid-template-columns:repeat(4,1fr)}.opt-matrix-labels span{font-size:9px;text-align:center;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.opt-matrix{border:1px solid #cbd5e1;border-radius:4px;overflow:hidden}.opt-matrix input{border:0;border-right:1px solid #cbd5e1;background:#f1f5f9;text-align:center;font:12px 'Fira Code','Consolas',monospace;padding:7px 4px;min-width:0}.opt-matrix input:last-child{border-right:0}.opt-run{width:100%;padding:12px;border-radius:6px;background:#0284c7;color:#fff;font:800 12px 'Fira Code','Consolas',monospace;text-transform:uppercase;letter-spacing:.08em}.opt-side select,.opt-side input[type=number]{border:1px solid #cbd5e1;background:#f1f5f9;color:#0f172a;border-radius:4px;font:12px 'Fira Code','Consolas',monospace;padding:7px 8px}.opt-perm-table{width:100%;border-collapse:collapse;font:12px 'Fira Code','Consolas',monospace;text-align:center}.opt-perm-table th{color:#64748b;font-size:11px;font-weight:800;padding:8px 6px}.opt-perm-table td{border-top:1px solid #e2e8f0;padding:8px 6px;color:#334155}.opt-perm-table td:first-child{text-align:left;font-weight:800}.opt-section-title{font:800 12px 'Fira Code','Consolas',monospace;text-transform:uppercase;color:#475569;border-bottom:1px solid #e2e8f0;padding-bottom:6px;margin-bottom:8px}@media(max-width:920px){.opt-layout{grid-template-columns:1fr;gap:16px}.opt-side{position:relative;top:0;border-radius:var(--radius)}}`}</style>
      <style>{`.opt-dark{${VARS_ESCURO}}.opt-side,.opt-side-top,.opt-side-body,.opt-tab{background:var(--card);color:var(--text);font-family:'Fira Sans',sans-serif}.opt-side{border-color:var(--border);border-radius:var(--radius);box-shadow:var(--shadow)}.opt-side-top,.opt-tabbar{border-color:var(--border)}.opt-tabbar{background:var(--bg)}.opt-tab{border-color:var(--border);color:var(--orange-deep)}.opt-label,.opt-period-name,.opt-matrix-title,.opt-perm-table th,.opt-section-title{color:var(--text-light);font-family:'Fira Sans',sans-serif}.opt-matrix,.opt-side select,.opt-side input[type=number]{border-color:var(--border);background:var(--campo);color:var(--text);font-family:'Fira Sans',sans-serif}.opt-matrix input{border-color:var(--border);background:var(--campo);color:var(--text);font-family:'Fira Sans',sans-serif}.opt-dark option{background:var(--card);color:var(--text)}.opt-control-row input[type=range]{accent-color:var(--orange)}.opt-run{background:linear-gradient(135deg,var(--orange),var(--orange-deep));font-family:'Fira Sans',sans-serif}.opt-perm-table{font-family:'Fira Sans',sans-serif}.opt-perm-table td{border-color:var(--border-light);color:var(--text-mid)}.opt-section-title{border-color:var(--border-light)}.opt-dark .recharts-default-tooltip{background:var(--card)!important;border-color:var(--border)!important;color:var(--text)!important}`}</style>
      <style>{`.opt-search{position:relative;width:88%;margin:0 auto}.opt-search-icon{position:absolute;left:10px;top:50%;transform:translateY(-50%);color:var(--text-light);pointer-events:none}.opt-search-input{width:100%;border:1.5px solid var(--border);border-radius:8px;background:var(--card);color:var(--text);padding:9px 10px 9px 30px;font:12px 'Fira Sans',sans-serif;outline:none}.opt-search-input:focus{border-color:var(--orange-deep);box-shadow:0 0 0 3px var(--orange-pale)}.opt-search-menu{position:absolute;z-index:40;left:0;right:0;top:calc(100% + 4px);max-height:210px;overflow:auto;border:1.5px solid var(--border);border-radius:8px;background:var(--card);box-shadow:var(--shadow);padding:4px}.opt-search-item{display:block;width:100%;text-align:left;border:0;border-radius:6px;background:transparent;color:var(--text);padding:8px 9px;font:700 11.5px 'Fira Sans',sans-serif;cursor:pointer}.opt-search-item:hover{background:var(--orange-pale);color:var(--orange-deep)}.opt-input-card{border:1.5px solid var(--border);border-radius:10px;background:color-mix(in srgb,var(--card) 82%,var(--bg));padding:12px}.opt-demand-grid{display:grid;grid-template-columns:1fr;gap:12px}.opt-demand-input{width:100%;text-align:center;border-radius:8px!important;padding:10px!important;font-size:13px!important;font-weight:800!important}.opt-hydro-select{width:100%;text-align:left}.opt-tab{display:inline-flex;align-items:center;gap:7px}.opt-tab.active{background:var(--orange-pale);color:var(--orange-deep)}.opt-tab-add{border:0;background:transparent;color:var(--text-light);padding:9px 12px;cursor:pointer}.opt-tab-add:hover{color:var(--orange-deep);background:var(--orange-pale)}.opt-tab-close{border:0;background:transparent;color:inherit;padding:0;line-height:0;cursor:pointer;opacity:.7}.opt-tab-close:hover{opacity:1;color:var(--red)}.opt-dark .opt-ghost{background:var(--card);color:var(--text-light);border-color:var(--border)}.opt-dark .opt-ghost:hover{background:var(--orange-pale);color:var(--orange-deep);border-color:var(--orange-deep)}`}</style>
      <style>{`.opt-side,.opt-side-top,.opt-side-body,.opt-tab,.opt-btn,.opt-label,.opt-period-name,.opt-matrix-title,.opt-perm-table,.opt-section-title,.opt-search-input,.opt-search-item,.opt-side select,.opt-side input[type=number],.opt-matrix input,.opt-run{font-family:'Fira Sans',sans-serif}.opt-input-card{background:transparent!important;border:0!important;border-radius:0!important;padding:0!important}.opt-side-body{gap:18px}.opt-matrix-title{color:var(--text-light);letter-spacing:0}.opt-matrix-labels{gap:4px;margin-bottom:4px}.opt-matrix-labels span{font-family:'Fira Sans',sans-serif;font-weight:800}.opt-demand-input,.opt-side select,.opt-side input[type=number],.opt-matrix input{border-radius:var(--radius-xs)!important}.opt-matrix{gap:4px;border:0!important;border-radius:0!important;background:transparent!important;overflow:visible}.opt-matrix input{background:var(--card);color:var(--text);border:1.5px solid var(--border)!important;box-shadow:none!important;padding:8px 4px}.opt-matrix input:last-child{border-right:1.5px solid var(--border)!important}.sim-root:not(.opt-dark) .opt-side{background:var(--card);border:1.5px solid var(--border);border-radius:var(--radius);box-shadow:var(--shadow)}.sim-root:not(.opt-dark) .opt-side-top,.sim-root:not(.opt-dark) .opt-side-body{background:var(--card);border-color:var(--border-light)}.sim-root:not(.opt-dark) .opt-tabbar{background:var(--card);border-color:var(--border-light)}.sim-root:not(.opt-dark) .opt-tab{background:transparent;color:var(--text-light);border-color:var(--border-light)}.sim-root:not(.opt-dark) .opt-tab.active,.sim-root:not(.opt-dark) .opt-tab-add:hover{background:var(--orange-pale);color:var(--orange-deep)}.sim-root:not(.opt-dark) .opt-search-input,.sim-root:not(.opt-dark) .opt-search-menu{background:var(--card);color:var(--text);border-color:var(--border)}.sim-root:not(.opt-dark) .opt-search-item{color:var(--text)}.sim-root:not(.opt-dark) .opt-search-item:hover{background:var(--orange-pale);color:var(--orange-deep)}.sim-root:not(.opt-dark) .opt-side select,.sim-root:not(.opt-dark) .opt-side input[type=number],.sim-root:not(.opt-dark) .opt-matrix input{background:var(--card);color:var(--text);border-color:var(--border)!important}.sim-root:not(.opt-dark) .opt-ghost{background:var(--card);color:var(--text-mid);border-color:var(--border)}.opt-dark .opt-side select,.opt-dark .opt-side input[type=number],.opt-dark .opt-matrix input{background:var(--campo);color:var(--text);border-color:var(--border)!important}`}</style>

      <style>{`.opt-side{position:sticky!important;top:var(--topo-h, 0px)!important;height:calc(100vh - var(--topo-h, 0px))!important;max-height:calc(100vh - var(--topo-h, 0px))!important;display:flex;flex-direction:column;overflow:hidden!important}.opt-side-scroll{min-height:0;flex:1;overflow-y:auto;overscroll-behavior:contain;scrollbar-gutter:stable}.opt-side-scroll::-webkit-scrollbar{width:8px}.opt-side-scroll::-webkit-scrollbar-thumb{background:var(--border);border:2px solid var(--card);border-radius:8px}.opt-run-dock{flex:none;padding:12px 16px 16px;border-top:1.5px solid var(--border-light);background:var(--card);position:relative;z-index:2}.opt-run-dock .opt-run{margin:0}.opt-band-names{display:flex;flex-direction:column;gap:6px;margin:10px auto 0;width:88%}.opt-band-name-row{display:grid;grid-template-columns:16px minmax(0,1fr);align-items:center;gap:7px}.opt-band-cor{position:relative;display:block;width:14px;height:14px;border-radius:50%;cursor:pointer;box-shadow:0 0 0 2px var(--card),0 0 0 3px var(--border);transition:transform .15s}.opt-band-cor:hover{transform:scale(1.2)}.opt-band-cor:focus-within{box-shadow:0 0 0 2px var(--card),0 0 0 4px var(--orange-deep)}.opt-band-name-row .opt-band-cor input{position:absolute;inset:0;width:100%;height:100%;opacity:0;cursor:pointer;padding:0;border:0}.opt-band-reset{justify-self:start;background:none;border:0;padding:2px 0;color:var(--orange-deep);font:700 10.5px 'Fira Sans',sans-serif;cursor:pointer;text-decoration:underline}.opt-band-dot{width:8px;height:8px;border-radius:50%;display:block}.opt-band-name-row input{width:100%;min-width:0;border:1.5px solid var(--border);border-radius:var(--radius-xs);background:var(--card);color:var(--text);font:700 11px 'Fira Sans',sans-serif;padding:7px 8px;outline:none}.opt-band-name-row input:focus{border-color:var(--orange-deep);box-shadow:0 0 0 2px var(--orange-pale)}.opt-dark .opt-band-name-row input{background:var(--campo);color:var(--text);border-color:var(--border)}.opt-metodo{display:grid;grid-template-columns:1fr 1fr;gap:4px;padding:3px;border:1.5px solid var(--border);border-radius:9px;background:var(--bg)}.opt-metodo-btn{border:0;border-radius:6px;background:transparent;color:var(--text-light);font:800 10.5px 'Fira Sans',sans-serif;padding:7px 4px;cursor:pointer}.opt-metodo-btn.active{background:var(--card);color:var(--orange-deep);box-shadow:0 1px 4px rgba(0,0,0,.12)}.opt-metodo-desc{margin:6px 2px 0;font-size:10.5px;line-height:1.4;color:var(--text-light);text-align:center}.opt-pareto-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:8px;margin-bottom:12px}.opt-pareto-card{display:flex;flex-direction:column;gap:4px;text-align:left;border:1.5px solid var(--border);border-left:4px solid var(--cor-destaque);border-radius:var(--radius-sm);background:var(--card);color:var(--text);padding:9px 11px;cursor:pointer;font-family:'Fira Sans',sans-serif}.opt-pareto-card:hover:not(:disabled){border-color:var(--cor-destaque)}.opt-pareto-card.active{background:color-mix(in srgb,var(--cor-destaque) 12%,var(--card));border-color:var(--cor-destaque)}.opt-pareto-card:disabled{opacity:.6;cursor:default}.opt-pareto-card.ref{cursor:default;border-style:dashed;border-left-style:solid}.opt-pareto-card-title{display:flex;align-items:center;gap:6px;font-size:11.5px;font-weight:900;color:var(--cor-destaque)}.opt-pareto-card-text{font-size:10.5px;line-height:1.4;color:var(--text-mid)}.opt-metricas{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;margin:4px 0 14px}.opt-metrica{display:flex;flex-direction:column;gap:2px;border:1.5px solid var(--border-light);border-radius:var(--radius-sm);padding:8px 10px}.opt-metrica-rotulo{font-size:9.5px;font-weight:800;text-transform:uppercase;color:var(--text-light)}.opt-metrica strong{font-size:15px;color:var(--text)}.opt-metrica-detalhe{font-size:10px;color:var(--text-light)}.opt-btn:disabled{opacity:.45;cursor:default}@media(min-width:921px){.opt-layout{grid-template-columns:340px minmax(0,1fr)!important;gap:0!important}}@media(max-width:920px){.opt-layout{grid-template-columns:1fr!important;gap:0!important}.opt-side{position:static!important;top:0!important;height:auto!important;max-height:none!important;overflow:visible!important;border-right:0!important;border-bottom:1px solid var(--border)!important}.opt-side-scroll{overflow:visible;scrollbar-gutter:auto}}`}</style>
      <style>{`.opt-side{border:0!important;border-right:1px solid var(--border)!important;border-radius:0!important;box-shadow:none!important;font-family:'Fira Sans',sans-serif!important;background:var(--card)!important}.opt-side-top{padding:20px 18px 14px!important}.opt-side .opt-label,.opt-side .opt-label.center{display:block;text-align:left!important;text-transform:none!important;font:600 12px 'Fira Sans',sans-serif!important;color:var(--text-mid)!important;letter-spacing:0!important;margin:0 0 6px!important}.opt-side-top>div+div{border-top:1px solid var(--border);padding-top:12px;margin-top:12px}.opt-side input:not([type=range]):not([type=checkbox]):not([type=radio]),.opt-side select{min-height:36px;border:1px solid var(--border)!important;border-radius:8px!important;background:var(--campo)!important;color:var(--text)!important;font:500 13px 'Fira Sans',sans-serif!important}.opt-side input:focus,.opt-side select:focus{border-color:var(--orange)!important;box-shadow:0 0 0 3px rgba(3,105,161,.16)!important;outline:none}.opt-side .opt-search{width:100%!important}.opt-side .opt-matrix-title,.opt-side .opt-section-title,.opt-side .opt-period-name{text-transform:none!important;font:600 12px 'Fira Sans',sans-serif!important;color:var(--text-mid)!important;letter-spacing:0!important}.opt-side .opt-run{min-height:44px!important;border-radius:8px!important;background:var(--orange)!important;color:#fff!important;font:700 13.5px 'Fira Sans',sans-serif!important;text-transform:none!important;letter-spacing:0!important;box-shadow:none!important}.opt-side .opt-run:hover:not(:disabled){background:var(--orange-deep)!important}.app-dark .opt-side .opt-run,.opt-dark .opt-primary{color:#082f49!important}.opt-side .opt-metodo-btn{font:600 12px 'Fira Sans',sans-serif!important;text-transform:none!important}.opt-avancado{border-top:1px solid var(--border);padding-top:10px;margin-top:10px}.opt-avancado>summary{cursor:pointer;font:700 12px 'Fira Sans',sans-serif;color:var(--orange-deep);list-style:none;display:flex;align-items:center;justify-content:space-between;padding:4px 0}.opt-avancado>summary::-webkit-details-marker{display:none}.opt-avancado>summary::after{content:'▾';font-size:11px;transition:transform .15s}.opt-avancado[open]>summary::after{transform:rotate(180deg)}.opt-avancado-corpo{display:flex;flex-direction:column;gap:12px;margin-top:10px}.opt-tab-wrap{display:inline-flex;align-items:center;border-right:1px solid var(--border-light)}.opt-tab-wrap.active{background:var(--orange-pale)}.opt-tab-wrap .opt-tab{border-right:0!important}.opt-tab-wrap .opt-tab-close{padding:6px 8px 6px 2px;display:inline-flex;align-items:center;justify-content:center;color:var(--text-light)}.opt-tab-wrap .opt-tab-close:hover{color:var(--red)}`}</style>

      <div className="mod-topo" style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 9, marginBottom: 3 }}>
            <Activity size={21} color="var(--orange)" aria-hidden="true" />
            <h1 style={{ fontSize: 19, fontWeight: 800, margin: 0 }}>Otimizador de Níveis Meta</h1>
          </div>
          <p style={{ fontSize: 11.5, color: 'var(--text-light)', margin: 0 }}>Calcule curvas-guia por PSO (metas de garantia) ou NSGA-II (segurança × água entregue) e envie os limites mensais para o simulador.</p>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', justifyContent: 'flex-end' }}>
          {result && (
            <>
              <div className="exp-wrap" ref={refExportar}>
                <button type="button" className="opt-btn opt-ghost" onClick={() => setMenuExportar(v => !v)} aria-expanded={menuExportar} aria-haspopup="menu">
                  <Download size={14} aria-hidden="true" /> Exportar <ChevronDown size={13} aria-hidden="true" />
                </button>
                {menuExportar && (
                  <div className="exp-menu" role="menu">
                    <button type="button" className="exp-item" role="menuitem" onClick={() => { setMenuExportar(false); exportOptimizationReport() }}><FileText size={13} aria-hidden="true" /> Relatório visual (.html)</button>
                    <button type="button" className="exp-item" role="menuitem" onClick={() => { setMenuExportar(false); exportOptimizationExcel() }}><FileSpreadsheet size={13} aria-hidden="true" /> Excel resultados (.xlsx)</button>
                    <button type="button" className="exp-item" role="menuitem" onClick={() => { setMenuExportar(false); exportSimulationExcel() }}><FileSpreadsheet size={13} aria-hidden="true" /> Planilha simulação (.xlsx)</button>
                    <button type="button" className="exp-item" role="menuitem" onClick={() => { setMenuExportar(false); exportCurvesCSV() }}><Download size={13} aria-hidden="true" /> Curvas (.csv)</button>
                    <button type="button" className="exp-item" role="menuitem" onClick={() => { setMenuExportar(false); exportVolumesCSV() }}><Download size={13} aria-hidden="true" /> Volumes (.csv)</button>
                  </div>
                )}
              </div>
              <button type="button" className="opt-btn opt-primary" onClick={apply}>
                <Send size={14} aria-hidden="true" /> Aplicar no Simulador
              </button>
            </>
          )}
        </div>
      </div>

      <div className="opt-layout">
        <aside className="opt-side">
          <div className="opt-side-scroll">
          <div className="opt-side-top">
            <div>
              <div className="cfg-cab"><div className="cfg-titulo">Configurar otimização</div><div className="cfg-sub">Otimize curvas-guia para um reservatório ou para sistemas multi-reservatório (Série/Paralelo).</div></div>
              <label className="opt-label center">Escopo do sistema</label>
              <div className="opt-metodo" role="radiogroup" aria-label="Escopo da otimização" style={{ marginBottom: 12 }}>
                <button type="button" role="radio" aria-checked={escopo === 'unico'}
                  className={`opt-metodo-btn ${escopo === 'unico' ? 'active' : ''}`}
                  onClick={() => setEscopo('unico')}>
                  Reservatório único
                </button>
                <button type="button" role="radio" aria-checked={escopo === 'multi'}
                  className={`opt-metodo-btn ${escopo === 'multi' ? 'active' : ''}`}
                  onClick={() => setEscopo('multi')}>
                  Multi-reservatório
                </button>
              </div>

              {escopo === 'unico' ? (
                <>
                  <label className="opt-label center">Reservatório</label>
                  <ReservatorioSearch lista={lista} value={reservatorio} onChange={setReservatorio} />
                </>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {presets.length > 0 && (
                    <div>
                      <label className="opt-label">Hidrossistema pré-configurado</label>
                      <select value={presetMulti} onChange={e => aplicarPresetMulti(e.target.value)} style={{ width: '100%' }}>
                        <option value="">Configuração manual...</option>
                        {presets.map(p => <option key={p.nome} value={p.nome}>{p.nome} ({p.modo})</option>)}
                      </select>
                    </div>
                  )}

                  <div>
                    <label className="opt-label">Modo de operação</label>
                    <div className="opt-metodo" role="radiogroup" aria-label="Modo multi-reservatório">
                      {['Série', 'Paralelo'].map(m => (
                        <button key={m} type="button" role="radio" aria-checked={modoMulti === m}
                          className={`opt-metodo-btn ${modoMulti === m ? 'active' : ''}`}
                          onClick={() => { setPresetMulti(''); setModoMulti(m) }}>
                          {m}
                        </button>
                      ))}
                    </div>
                    <p className="opt-metodo-desc">
                      {modoMulti === 'Série'
                        ? '1º reservatório = receptor; os seguintes transferem água quando o receptor cair abaixo do gatilho.'
                        : 'A demanda conjunta começa no 1º reservatório e migra para o seguinte ao atingir o gatilho.'}
                    </p>
                  </div>

                  <div>
                    <label className="opt-label">{modoMulti === 'Série' ? 'Vazão de transferência (L/s)' : 'Demanda conjunta (L/s)'}</label>
                    <input type="number" min="0" step="10" value={m3sToLps(vazaoConjMulti)}
                      onChange={e => { setPresetMulti(''); setVazaoConjMulti(lpsToM3s(e.target.value)) }} style={{ width: '100%' }} />
                  </div>

                  {modoMulti === 'Série' ? (
                    <div>
                      <label className="opt-label">Atendimento da transferência (%)</label>
                      <input type="number" min="0" max="100" step="5" value={atendTransfMulti}
                        onChange={e => setAtendTransfMulti(Number(e.target.value))} style={{ width: '100%' }} />
                    </div>
                  ) : (
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 11.5, color: 'var(--text-mid)', cursor: 'pointer' }}>
                      <input type="checkbox" checked={divParcialMulti} onChange={e => setDivParcialMulti(e.target.checked)} />
                      Divisão parcial da demanda conjunta
                    </label>
                  )}

                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                    <label className="opt-label" style={{ marginBottom: 0 }}>Reservatórios ({multiItens.length}/4)</label>
                    {multiItens.map((it, idx) => (
                      <div key={idx} style={{ border: '1px solid var(--border)', borderRadius: 8, padding: 9, background: 'var(--bg)', display: 'flex', flexDirection: 'column', gap: 7 }}>
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                          <span style={{ fontSize: 11, fontWeight: 800, color: 'var(--orange-deep)' }}>
                            {idx + 1}. {modoMulti === 'Série' ? (idx === 0 ? 'Receptor (jusante)' : 'Fornecedor (montante)') : (idx === 0 ? 'Principal' : 'Apoio')}
                          </span>
                          {multiItens.length > 2 && (
                            <button type="button" onClick={() => removeMultiItem(idx)} aria-label={`Remover reservatório ${idx + 1}`}
                              style={{ border: 0, background: 'transparent', color: 'var(--text-light)', cursor: 'pointer', padding: 2 }}>
                              <Trash2 size={13} />
                            </button>
                          )}
                        </div>
                        <ReservatorioSearch lista={lista} value={it.nome} onChange={nome => updateMultiItem(idx, { nome })} />
                        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 6 }}>
                          <label style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                            <span style={{ fontSize: 10, color: 'var(--text-light)', fontWeight: 700 }}>Dem. (L/s)</span>
                            <input type="number" min="0" step="10" value={m3sToLps(it.demandaM3s)}
                              onChange={e => updateMultiItem(idx, { demandaM3s: lpsToM3s(e.target.value) })} style={{ width: '100%', padding: '5px 6px', fontSize: 12 }} />
                          </label>
                          <label style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                            <span style={{ fontSize: 10, color: 'var(--text-light)', fontWeight: 700 }}>Vol. ini. (%)</span>
                            <input type="number" min="0" max="100" step="5" value={it.volInicialPct}
                              onChange={e => updateMultiItem(idx, { volInicialPct: Number(e.target.value) })} style={{ width: '100%', padding: '5px 6px', fontSize: 12 }} />
                          </label>
                          <label style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                            <span style={{ fontSize: 10, color: 'var(--text-light)', fontWeight: 700 }}>Gatilho (%)</span>
                            <input type="number" min="0" max="100" step="5" value={it.gatilhoPct}
                              onChange={e => updateMultiItem(idx, { gatilhoPct: Number(e.target.value) })} style={{ width: '100%', padding: '5px 6px', fontSize: 12 }} />
                          </label>
                        </div>
                        <label style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                          <span style={{ fontSize: 10, color: 'var(--text-light)', fontWeight: 700 }}>Vol. mín. operacional (%)</span>
                          <input type="number" min="0" max="100" step="1" value={it.volumeMinimoPct ?? 0}
                            onChange={e => updateMultiItem(idx, { volumeMinimoPct: Math.min(100, Math.max(0, Number(e.target.value) || 0)) })} style={{ width: '100%', padding: '5px 6px', fontSize: 12 }} />
                        </label>
                      </div>
                    ))}
                    {multiItens.length < 4 && (
                      <button type="button" className="opt-btn opt-ghost" onClick={addMultiItem} style={{ width: '100%', padding: '7px 10px', fontSize: 11.5 }}>
                        <Plus size={13} /> Adicionar reservatório
                      </button>
                    )}
                  </div>
                </div>
              )}
            </div>

            <div>
              <label className="opt-label center">Método de otimização</label>
              <div className="opt-metodo" role="radiogroup" aria-label="Método de otimização">
                {METODOS.map(m => (
                  <button key={m.id} type="button" role="radio" aria-checked={metodo === m.id}
                    className={`opt-metodo-btn ${metodo === m.id ? 'active' : ''}`} onClick={() => setMetodo(m.id)}>
                    {m.nome}
                  </button>
                ))}
              </div>
              <p className="opt-metodo-desc">{METODOS.find(m => m.id === metodo)?.descricao}</p>
            </div>

            {metodo !== 'pso' && (
              <div>
                <label className="opt-label center">Critério da água entregue</label>
                <div className="opt-metodo" role="radiogroup" aria-label="Critério da água entregue">
                  {CRITERIOS.map(c => (
                    <button key={c.id} type="button" role="radio" aria-checked={criterioEntrega === c.id}
                      className={`opt-metodo-btn ${criterioEntrega === c.id ? 'active' : ''}`} onClick={() => setCriterioEntrega(c.id)}>
                      {c.nome}
                    </button>
                  ))}
                </div>
                <p className="opt-metodo-desc">{CRITERIOS.find(c => c.id === criterioEntrega)?.descricao}</p>
              </div>
            )}

            <div>
              <label className="opt-label">Período de simulação</label>
              <div className="opt-period-row">
                <span className="opt-period-name">Início</span>
                <div className="opt-period-fields">
                  <select className="opt-month" aria-label="Mês inicial" value={mesIni} onChange={e => setMesIni(Number(e.target.value))}>{MESES.map((m, i) => <option key={m} value={i + 1}>{m}</option>)}</select>
                  <input className="opt-year" aria-label="Ano inicial" type="number" min={bounds.anoMin} max={anoFim} value={anoIni} onChange={e => setAnoIni(Number(e.target.value))} />
                </div>
              </div>
              <div className="opt-period-row">
                <span className="opt-period-name">Fim</span>
                <div className="opt-period-fields">
                  <select className="opt-month" aria-label="Mês final" value={mesFim} onChange={e => setMesFim(Number(e.target.value))}>{MESES.map((m, i) => <option key={m} value={i + 1}>{m}</option>)}</select>
                  <input className="opt-year" aria-label="Ano final" type="number" min={anoIni} max={bounds.anoMax} value={anoFim} onChange={e => setAnoFim(Number(e.target.value))} />
                </div>
              </div>
            </div>

            <details className="opt-avancado">
              <summary>Parâmetros avançados</summary>
              <div className="opt-avancado-corpo">
                <div>
                  <label className="opt-label">Probabilidade de afluência</label>
                  <div className="opt-control-row">
                    <input type="range" aria-label="Probabilidade de afluência" min="0.05" max="0.95" step="0.05" value={prob} onChange={e => setProb(Number(e.target.value))} />
                    <input className="opt-mini" aria-label="Valor da probabilidade de afluência" type="number" min="0" max="1" step="0.05" value={prob} onChange={e => setProb(Number(e.target.value))} />
                  </div>
                </div>
                {metodo === 'pso' ? (
                  <>
                    <div>
                      <label className="opt-label">Iterações PSO</label>
                      <div className="opt-control-row">
                        <input type="range" aria-label="Iterações PSO" min="10" max="500" step="10" value={iters} onChange={e => setIters(Number(e.target.value))} />
                        <input className="opt-mini" aria-label="Número de iterações PSO" type="number" min="10" step="10" value={iters} onChange={e => setIters(Number(e.target.value))} />
                      </div>
                    </div>
                    <div>
                      <label className="opt-label">Limites das faixas (% do volume)</label>
                      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 6 }}>
                        <label style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                          <span style={{ fontSize: 10, color: 'var(--text-light)', fontWeight: 700 }}>Mín. (%)</span>
                          <input type="number" min="5" max="85" step="1" value={nivelMinPct} onChange={e => setNivelMinPct(Number(e.target.value))} style={{ width: '100%', padding: '5px 6px', fontSize: 12 }} />
                        </label>
                        <label style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                          <span style={{ fontSize: 10, color: 'var(--text-light)', fontWeight: 700 }}>Máx. (%)</span>
                          <input type="number" min="15" max="98" step="1" value={nivelMaxPct} onChange={e => setNivelMaxPct(Number(e.target.value))} style={{ width: '100%', padding: '5px 6px', fontSize: 12 }} />
                        </label>
                        <label style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                          <span style={{ fontSize: 10, color: 'var(--text-light)', fontWeight: 700 }}>Larg. mín.</span>
                          <input type="number" min="0" max="25" step="1" value={larguraMinimaPso} onChange={e => setLarguraMinimaPso(Number(e.target.value))} style={{ width: '100%', padding: '5px 6px', fontSize: 12 }} />
                        </label>
                      </div>
                      <p className="opt-metodo-desc">Intervalo de busca dos níveis meta (padrão 10% a 90%) e distância mínima opcional entre faixas vizinhas.</p>
                    </div>
                  </>
                ) : (
                  <>
                    <div>
                      <label className="opt-label">População NSGA-II</label>
                      <div className="opt-control-row">
                        <input type="range" aria-label="População NSGA-II" min="20" max="400" step="10" value={populacao} onChange={e => setPopulacao(Number(e.target.value))} />
                        <input className="opt-mini" aria-label="Tamanho da população NSGA-II" type="number" min="20" max="400" step="10" value={populacao} onChange={e => setPopulacao(Number(e.target.value))} />
                      </div>
                    </div>
                    <div>
                      <label className="opt-label">Gerações NSGA-II</label>
                      <div className="opt-control-row">
                        <input type="range" aria-label="Gerações NSGA-II" min="5" max="500" step="5" value={geracoes} onChange={e => setGeracoes(Number(e.target.value))} />
                        <input className="opt-mini" aria-label="Número de gerações NSGA-II" type="number" min="5" max="500" step="5" value={geracoes} onChange={e => setGeracoes(Number(e.target.value))} />
                      </div>
                    </div>
                    <div>
                      <label className="opt-label">Limites das faixas (% do volume)</label>
                      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, marginBottom: 8 }}>
                        <label style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                          <span style={{ fontSize: 10, color: 'var(--text-light)', fontWeight: 700 }}>Limite mínimo (%)</span>
                          <input type="number" min="5" max="85" step="1" value={nivelMinPct} onChange={e => setNivelMinPct(Number(e.target.value))} style={{ width: '100%', padding: '5px 6px', fontSize: 12 }} />
                        </label>
                        <label style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                          <span style={{ fontSize: 10, color: 'var(--text-light)', fontWeight: 700 }}>Limite máximo (%)</span>
                          <input type="number" min="15" max="98" step="1" value={nivelMaxPct} onChange={e => setNivelMaxPct(Number(e.target.value))} style={{ width: '100%', padding: '5px 6px', fontSize: 12 }} />
                        </label>
                      </div>
                      <label className="opt-label">Largura mínima de cada nível (% do volume)</label>
                      <div className="opt-control-row">
                        <input type="range" aria-label="Largura mínima de cada nível" min="0" max="20" step="1" value={larguraMinima} onChange={e => setLarguraMinima(Number(e.target.value))} />
                        <input className="opt-mini" aria-label="Valor da largura mínima" type="number" min="0" max="25" step="1" value={larguraMinima} onChange={e => setLarguraMinima(Number(e.target.value))} />
                      </div>
                      <p className="opt-metodo-desc">Distância mínima entre curvas vizinhas em todos os meses. Sem ela, o NSGA-II tende a espremer os níveis intermediários.</p>
                    </div>
                  </>
                )}
                <div>
                  <label className="opt-label center">Mês inicial do ano hidrológico</label>
                  <select className="opt-month opt-hydro-select" aria-label="Mês inicial do ano hidrológico" value={ninicio} onChange={e => setNinicio(Number(e.target.value))}>
                    {MESES_NOMES.map((m, i) => <option key={m} value={i + 1}>{m}</option>)}
                  </select>
                </div>
                <div>
                  <label className="opt-label">Calendário mensal</label>
                  <select className="opt-month opt-hydro-select" aria-label="Calendário mensal" value={calendarioMeses} onChange={e => setCalendarioMeses(e.target.value)}>
                    <option value="padrao_30">Mês padronizado (30 dias)</option>
                    <option value="civil_real">Calendário civil real (28/29/30/31 dias)</option>
                  </select>
                </div>
                {escopo === 'unico' && (() => {
                  const infoUnico = resInfo.find(r => r.CORPO === reservatorio || String(r.COD) === String(reservatorio))
                  const capUnico = Number(infoUnico?.capacidade_hm3 ?? infoUnico?.CAPACIDADE ?? 0)
                  const vmPct = Math.min(100, Math.max(0, Number(volumeMinimoUnicoPct) || 0))
                  return (
                    <div>
                      <label className="opt-label">Volume mínimo operacional (%)</label>
                      <input type="number" min="0" max="100" step="1" value={volumeMinimoUnicoPct} onChange={e => setVolumeMinimoUnicoPct(Math.min(100, Math.max(0, Number(e.target.value) || 0)))} style={{ width: '100%', padding: '5px 6px', fontSize: 12 }} />
                      {capUnico > 0 && <p className="opt-metodo-desc">= {num((capUnico * vmPct) / 100, 2)} hm³ (capacidade: {num(capUnico, 2)} hm³)</p>}
                    </div>
                  )
                })()}
                <div>
                  <label className="opt-label">Limite de colapso (% déficit nominal)</label>
                  <input type="number" min="0" max="100" step="1" placeholder="Não definido" value={limiteColapso} onChange={e => setLimiteColapso(e.target.value)} style={{ width: '100%', padding: '5px 6px', fontSize: 12 }} />
                  <p className="opt-metodo-desc">Apenas saída de avaliação; não altera os objetivos do PSO ou NSGA-II.</p>
                </div>
              </div>
            </details>

            <div>
              <label className="opt-label center">Níveis de operação</label>
              <select className="opt-month opt-hydro-select" value={scenario.quantidadeFaixas} onChange={e => setQuantidadeFaixas(e.target.value)}>
                {[2, 3, 4].map(quantidade => <option key={quantidade} value={quantidade}>{quantidade} níveis</option>)}
              </select>
              <div className="opt-band-names" aria-label="Nomes e cores dos níveis de operação">
                {scenario.labels.map((label, index) => (
                  <div className="opt-band-name-row" key={index}>
                    <label className="opt-band-cor" style={{ background: coresAtivas[index] }} title="Clique para escolher a cor deste nível">
                      <input
                        type="color"
                        aria-label={`Cor do nível ${label || index + 1}`}
                        value={corNivelHex(scenario, index)}
                        onChange={e => setCorNivel(index, e.target.value)}
                      />
                    </label>
                    <input
                      type="text"
                      maxLength={32}
                      aria-label={`Nome do nível ${index + 1}`}
                      value={label}
                      onChange={e => setFaixaNome(index, e.target.value)}
                      onBlur={() => restoreFaixaNome(index)}
                    />
                  </div>
                ))}
                {scenario.cores?.some(Boolean) && (
                  <button type="button" className="opt-band-reset" onClick={() => updateScenario({ cores: [] })}>Restaurar cores padrão</button>
                )}
              </div>
            </div>
          </div>

          <div className="opt-tabbar">
            {scenarios.map(s => (
              <div key={s.id} className={`opt-tab-wrap ${s.id === activeScenarioId ? 'active' : ''}`}>
                <button
                  className={`opt-tab ${s.id === activeScenarioId ? 'active' : ''}`}
                  type="button"
                  onClick={() => { setActiveScenarioId(s.id); setZoomDomain(null) }}
                >
                  {s.name}
                </button>
                {scenarios.length > 1 && (
                  <button
                    className="opt-tab-close"
                    type="button"
                    aria-label={`Remover ${s.name}`}
                    onClick={() => removeScenario(s.id)}
                  >
                    <X size={12} aria-hidden="true" />
                  </button>
                )}
              </div>
            ))}
            <button className="opt-tab-add" type="button" onClick={addScenario} title="Adicionar cenário" aria-label="Adicionar cenário">
              <Plus size={15} aria-hidden="true" />
            </button>
          </div>

          <div className="opt-side-body">
            {escopo === 'unico' ? (
              <>
                <div className="opt-input-card opt-demand-grid">
                  <label>
                    <span className="opt-label center">Demanda (L/s)</span>
                    <input className="opt-demand-input" type="number" min="0" step="10" value={m3sToLps(scenario.durb)} onChange={e => updateScenario({ durb: lpsToM3s(e.target.value) })} />
                  </label>
                </div>

                {metodo === 'pso' && (
                <div className="opt-input-card">
                  <p className="opt-matrix-title">Garantias requeridas (%)</p>
                  <div className="opt-matrix-labels" style={{ gridTemplateColumns: `repeat(${labelsAtivos.length}, minmax(0, 1fr))` }}>{labelsAtivos.map((label, i) => <span key={label} style={{ color: coresAtivas[i] }}>{label}</span>)}</div>
                  <div className="opt-matrix" style={{ gridTemplateColumns: `repeat(${labelsAtivos.length}, minmax(0, 1fr))` }}>
                    {scenario.garantiaReq.map((v, i) => (
                      <input key={i} type="number" step="1" min="0" max="100" value={Number((v * 100).toFixed(1))} onChange={e => setArray('garantiaReq', i, Number(e.target.value) / 100)} />
                    ))}
                  </div>
                </div>
                )}

                <div className="opt-input-card">
                  <p className="opt-matrix-title">Atendimento da demanda (%)</p>
                  <div className="opt-matrix-labels" style={{ gridTemplateColumns: `repeat(${labelsAtivos.length}, minmax(0, 1fr))` }}>{labelsAtivos.map((label, i) => <span key={label} style={{ color: coresAtivas[i] }}>{label}</span>)}</div>
                  <div className="opt-matrix" style={{ gridTemplateColumns: `repeat(${labelsAtivos.length}, minmax(0, 1fr))` }}>
                    {scenario.fracDurb.map((v, i) => (
                      <input key={i} type="number" step="1" min="0" max="100" value={Number((v * 100).toFixed(1))} onChange={e => setArray('fracDurb', i, Number(e.target.value) / 100)} />
                    ))}
                  </div>
                </div>
              </>
            ) : (
              multiItens.map((it, resIdx) => {
                const defs = defaultsForBands(scenario.quantidadeFaixas)
                const garArr = (it.garantiaReq?.length === scenario.quantidadeFaixas) ? it.garantiaReq : defs.garantiaReq
                const fracArr = (it.fracDurb?.length === scenario.quantidadeFaixas) ? it.fracDurb : defs.fracDurb
                return (
                  <div key={resIdx} style={{ border: '1px solid var(--border)', borderRadius: 8, padding: 10, background: 'var(--bg)', display: 'flex', flexDirection: 'column', gap: 10 }}>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                      <span style={{ fontSize: 12, fontWeight: 800, color: 'var(--orange-deep)' }}>
                        {resIdx + 1}. {it.nome || `Reservatório ${resIdx + 1}`}
                      </span>
                      {resIdx > 0 && (
                        <button type="button" className="opt-band-reset" onClick={() => copiarParametrosDoPrimeiro(resIdx)}>
                          Copiar do 1º
                        </button>
                      )}
                    </div>

                    {metodo === 'pso' && (
                      <div className="opt-input-card">
                        <p className="opt-matrix-title">Garantias requeridas (%)</p>
                        <div className="opt-matrix-labels" style={{ gridTemplateColumns: `repeat(${labelsAtivos.length}, minmax(0, 1fr))` }}>
                          {labelsAtivos.map((label, i) => <span key={label} style={{ color: coresAtivas[i] }}>{label}</span>)}
                        </div>
                        <div className="opt-matrix" style={{ gridTemplateColumns: `repeat(${labelsAtivos.length}, minmax(0, 1fr))` }}>
                          {garArr.map((v, i) => (
                            <input key={i} type="number" step="1" min="0" max="100" value={Number((v * 100).toFixed(1))}
                              onChange={e => setMultiArray(resIdx, 'garantiaReq', i, Number(e.target.value) / 100)} />
                          ))}
                        </div>
                      </div>
                    )}

                    <div className="opt-input-card">
                      <p className="opt-matrix-title">Atendimento da demanda (%)</p>
                      <div className="opt-matrix-labels" style={{ gridTemplateColumns: `repeat(${labelsAtivos.length}, minmax(0, 1fr))` }}>
                        {labelsAtivos.map((label, i) => <span key={label} style={{ color: coresAtivas[i] }}>{label}</span>)}
                      </div>
                      <div className="opt-matrix" style={{ gridTemplateColumns: `repeat(${labelsAtivos.length}, minmax(0, 1fr))` }}>
                        {fracArr.map((v, i) => (
                          <input key={i} type="number" step="1" min="0" max="100" value={Number((v * 100).toFixed(1))}
                            onChange={e => setMultiArray(resIdx, 'fracDurb', i, Number(e.target.value) / 100)} />
                        ))}
                      </div>
                    </div>
                  </div>
                )
              })
            )}

          </div>
          </div>

          <div className="opt-run-dock">
            <button className="opt-btn opt-run" onClick={handleRun} disabled={loading || (escopo === 'unico' ? !reservatorio : multiItens.some(it => !it.nome))} style={{ opacity: loading ? 0.7 : 1 }}>
              {loading ? <RefreshCw size={14} className="opt-spin" /> : <Play size={14} />}
              {loading ? `Otimizando ${progress}%` : (escopo === 'multi' ? 'Otimizar sistema multi-reservatório' : 'Otimizar cenário')}
            </button>
          </div>
        </aside>

        <div className="cfg-conteudo">
          {msg && (
            <div role={msg.type === 'success' ? 'status' : 'alert'} aria-live="polite" style={{ padding: '9px 13px', borderRadius: 'var(--radius-sm)', fontSize: 12, fontWeight: 700, background: msg.type === 'success' ? 'var(--teal-pale)' : 'var(--red-pale)', color: msg.type === 'success' ? 'var(--teal)' : 'var(--red)' }}>
              {msg.type === 'success' ? '✓' : '×'} {msg.text}
            </div>
          )}
          {!result && !loading && (
            <Card style={{ padding: 48, textAlign: 'center' }}>
              <Database size={32} color="var(--orange)" style={{ opacity: 0.4, marginBottom: 10 }} />
              <div style={{ fontSize: 14, fontWeight: 900, marginBottom: 5 }}>Pronto para otimizar</div>
              <div style={{ fontSize: 12, color: 'var(--text-light)' }}>Escolha o reservatório e os níveis de operação para calcular as curvas-guia.</div>
            </Card>
          )}

          {loading && (
            <Card style={{ padding: 42, textAlign: 'center' }}>
              <RefreshCw size={32} color="var(--orange)" className="opt-spin" style={{ marginBottom: 12 }} aria-hidden="true" />
              <div style={{ fontSize: 14, fontWeight: 900 }}>{metodo === 'nsga2' ? 'Construindo a fronteira de Pareto…' : 'Otimizando níveis meta…'}</div>
              <div style={{ margin: '14px auto 0', width: 'min(360px,100%)', height: 8, borderRadius: 999, background: 'var(--border)', overflow: 'hidden' }}>
                <div style={{ width: `${progress}%`, height: '100%', background: 'var(--orange)' }} />
              </div>
            </Card>
          )}

          {result && !loading && (
            <>
              {isPareto && <ParetoPanel dados={resultadoBruto} selecionada={selecionada} onSelect={selecionarSolucao} />}

              {isMultiResult && (
                <Card style={{ padding: 16 }}>
                  <div className="opt-section-title">
                    Desempenho do hidrossistema ({resultadoBruto.modo} · {resListaResult.map(r => r.nome).join(' + ')})
                  </div>
                  <MetricasSolucao s={result} isMulti />
                  {resultadoBruto.referencia_sem_racionamento && !isPareto && (
                    <div style={{ fontSize: 11.5, color: 'var(--text-light)', marginBottom: 10 }}>
                      Sem níveis meta: <strong style={{ color: 'var(--text)' }}>{resultadoBruto.referencia_sem_racionamento.meses_falha} meses com falha</strong> ({num(resultadoBruto.referencia_sem_racionamento.garantia_percent)}% de garantia, {num(resultadoBruto.referencia_sem_racionamento.entregue_percent)}% da demanda entregue).
                    </div>
                  )}
                  <div style={{ overflowX: 'auto' }}>
                  <table className="opt-perm-table">
                    <thead>
                      <tr>
                        <th style={{ textAlign: 'left' }}>Reservatório</th>
                        <th>Capacidade (hm³)</th>
                        <th>Demanda (L/s)</th>
                        <th>Meses c/ falha</th>
                        <th>Garantia</th>
                        <th>Entregue (hm³)</th>
                        <th>Vol. mín.</th>
                      </tr>
                    </thead>
                    <tbody>
                      {resListaResult.map((rItem, idx) => (
                        <tr key={rItem.nome} onClick={() => { setResVisualizadoIdx(idx); setZoomDomain(null) }} style={{ cursor: 'pointer', background: idx === idxResVis ? 'var(--orange-pale)' : 'transparent' }}>
                          <td style={{ color: idx === idxResVis ? 'var(--orange-deep)' : 'var(--text)' }}>
                            <button type="button" onClick={() => { setResVisualizadoIdx(idx); setZoomDomain(null) }} style={{ background: 'none', border: 0, padding: 0, color: 'inherit', font: 'inherit', cursor: 'pointer', textAlign: 'left' }}>{rItem.nome}</button>
                          </td>
                          <td>{num(rItem.capacidade_hm3, 2)}</td>
                          <td>{num(m3sToLps(rItem.demanda_m3s), 1)}</td>
                          <td>{rItem.meses_falha}</td>
                          <td style={{ fontWeight: 800 }}>{num(rItem.garantia_percent, 2)}%</td>
                          <td>{num(rItem.entregue_hm3, 2)}</td>
                          <td>{num(rItem.volume_minimo_percent, 1)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  </div>
                </Card>
              )}

              <Card style={{ padding: 16 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', fontSize: 13.5, fontWeight: 900, marginBottom: 12 }}>
                  <CheckCircle2 size={16} color="var(--teal)" /> {isPareto ? `Curvas da solução ${selecionada + 1} — ${nomeVisualizado}` : `Resultado para ${nomeVisualizado}`}
                  {isMultiResult && (
                    <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap', marginLeft: 'auto' }}>
                      {resListaResult.map((rItem, idx) => (
                        <button key={rItem.nome} type="button"
                          onClick={() => { setResVisualizadoIdx(idx); setZoomDomain(null) }}
                          className={`opt-btn ${idx === idxResVis ? 'opt-primary' : 'opt-ghost'}`}
                          style={{ padding: '5px 10px', fontSize: 11 }}>
                          {rItem.nome}
                        </button>
                      ))}
                    </div>
                  )}
                  {bandZoom.isZoomed && (
                    <button className="opt-btn opt-ghost" onClick={bandZoom.reset} style={{ marginLeft: isMultiResult ? 0 : 'auto', padding: '6px 10px', fontSize: 10 }}>
                      Resetar Zoom
                    </button>
                  )}
                </div>
                <div ref={levelsChartRef} data-chart-name="curvas_niveis_meta" style={{ height: 330 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={bandZoom.data} margin={{ top: 10, right: 12, bottom: 0, left: -18 }} {...bandZoom.props}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--grade)" />
                      <XAxis dataKey="mes" tick={{ fill: 'var(--text-light)', fontSize: 11 }} tickLine={false} />
                      <YAxis domain={[0, 100]} tick={{ fill: 'var(--text-light)', fontSize: 11 }} tickFormatter={v => `${v}%`} tickLine={false} />
                      <Tooltip formatter={v => `${Number(v).toFixed(2)}%`} />
                      <Legend />
                      {chartModel.bands.map(band => (
                        <Area key={band.key} isAnimationActive={false} type="linear" stackId="meta" name={band.label} dataKey={band.key} stroke={coresAtivas[band.stateIndex]} fill={coresAtivas[band.stateIndex]} fillOpacity={0.48} />
                      ))}
                      {bandZoom.area}
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </Card>

              <Card style={{ padding: 16 }}>
                <div className="opt-section-title">{isMultiResult ? `Desempenho e Vazões — ${nomeVisualizado}` : 'Desempenho e Vazões'}</div>
                {isPareto && !isMultiResult && <MetricasSolucao s={result} />}
                <table className="opt-perm-table">
                  <thead>
                    <tr>
                      <th style={{ textAlign: 'left' }}>Nível Operacional</th>
                      <th>Vazão Total (L/s)</th>
                      {!isPareto && <th>Garantia Requerida</th>}
                      <th>Garantia Obtida</th>
                    </tr>
                  </thead>
                  <tbody>
                    {performanceRows().map((row, i) => {
                      const exigida = row._exigida
                      const obtida = row._obtida
                      const ok = obtida >= exigida - 0.01
                      return (
                        <tr key={row['Nível Operacional']}>
                          <td style={{ color: coresAtivas[i], display: 'flex', alignItems: 'center', gap: 8 }}>
                            <span style={{ width: 8, height: 8, borderRadius: 999, background: coresAtivas[i], display: 'inline-block' }} />
                            {row['Nível Operacional']}
                          </td>
                          <td>{Number(row['Vazão Total (L/s)']).toFixed(1)}</td>
                          {!isPareto && <td>{pct(exigida)}</td>}
                          <td style={{ color: isPareto ? 'var(--text)' : ok ? 'var(--sucesso)' : 'var(--erro)', fontWeight: 900 }}>{pct(obtida)}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </Card>

              {chartDataVolume.length > 0 && (
                <Card style={{ padding: 16 }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, marginBottom: 12 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13.5, fontWeight: 900 }}>
                      <Activity size={16} color="var(--orange)" /> Simulação Histórica de Volumes (%)
                    </div>
                    {zoomDomain && (
                      <button className="opt-btn opt-ghost" onClick={() => setZoomDomain(null)} style={{ padding: '6px 10px', fontSize: 10 }}>
                        Resetar Zoom
                      </button>
                    )}
                  </div>
                  <div ref={volumeChartRef} data-chart-name="serie_historica_volumes" style={{ height: 300, userSelect: 'none' }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart
                        data={activeDataVolume}
                        margin={{ top: 10, right: 12, bottom: 0, left: -18 }}
                        onMouseDown={e => e && setRefAreaLeft(e.activeLabel ? String(e.activeLabel) : null)}
                        onMouseMove={e => e && refAreaLeft && setRefAreaRight(e.activeLabel ? String(e.activeLabel) : null)}
                        onMouseUp={handleVolumeZoom}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="var(--grade)" />
                        <XAxis dataKey="data" tick={{ fill: 'var(--text-light)', fontSize: 10 }} tickLine={false} minTickGap={36} />
                        <YAxis domain={[0, 100]} tick={{ fill: 'var(--text-light)', fontSize: 11 }} tickFormatter={v => `${v}%`} tickLine={false} />
                        <Tooltip content={<HistoricalVolumeTooltip labels={labelsAtivos} cores={coresAtivas} />} />
                        {refAreaLeft && refAreaRight && <ReferenceArea x1={refAreaLeft} x2={refAreaRight} strokeOpacity={0.3} fill="var(--teal)" fillOpacity={0.16} />}
                        {labelsAtivos.map((label, stateIndex) => (
                          <Area key={label} isAnimationActive={false} type="linear" dataKey={`vol_${stateIndex}`} name={label} stroke={coresAtivas[stateIndex]} strokeWidth={2.5} fill={coresAtivas[stateIndex]} fillOpacity={0.30 + stateIndex * 0.025} connectNulls={false} />
                        ))}
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </Card>
              )}

              <Card style={{ padding: 16 }}>
                <div className="opt-section-title">Valores das Curvas (% do Volume){isMultiResult ? ` — ${nomeVisualizado}` : ''}</div>
                <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11 }}>
                  <thead>
                    <tr style={{ background: 'var(--bg)' }}>
                      <th style={{ textAlign: 'left', padding: 9, color: 'var(--text-light)' }}>Nível</th>
                      {MESES.map(m => <th key={m} style={{ padding: 9, color: 'var(--text-light)' }}>{m}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {curvasParaFaixas(resultVisualizado, scenario, isMultiResult).map((f, i) => (
                      <tr key={f.Faixa}>
                        <td style={{ padding: 9, borderTop: '1px solid var(--border-light)', fontWeight: 900, color: coresAtivas[i + 1] || coresAtivas[0] }}>{f.Faixa}</td>
                        {MESES.map(m => <td key={m} style={{ padding: 9, borderTop: '1px solid var(--border-light)', textAlign: 'center', fontVariantNumeric: 'tabular-nums' }}>{f[m]}</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
                </div>
              </Card>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
