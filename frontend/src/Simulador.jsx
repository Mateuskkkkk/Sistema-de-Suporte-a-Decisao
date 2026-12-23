import React, { useState, useEffect, useMemo, useCallback, useRef } from 'react'
import {
  AreaChart, Area, LineChart, Line, BarChart, Bar, ComposedChart,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, ReferenceArea,
  ScatterChart, Scatter,
} from 'recharts'
import {
  Waves, Download, RefreshCw, AlertTriangle, CheckCircle2, AlertCircle,
  Plus, Trash2, Database, Calendar, Settings2, Zap, ChevronDown,
  ChevronLeft, ChevronRight, BarChart3, TrendingDown, Droplets,
  Save, Info, Shield, ArrowLeftRight, FileSpreadsheet, BarChart2,
  Activity, SlidersHorizontal, Play, FileText, Upload,
} from 'lucide-react'
import * as XLSX from './utils/planilha'
import { downloadElementAsPng } from './components/ChartExportMenu'
import { cssEscuro } from './tema'

// nomes dos meses abreviados, usados em vários lugares do app
const MESES = ['JAN','FEV','MAR','ABR','MAI','JUN','JUL','AGO','SET','OUT','NOV','DEZ']
const CENARIOS_HIDROLOGICOS = [
  { id: 'historico', label: 'Histórico' },
  { id: 'afluencia_zero', label: 'Afluência zero' },
  { id: 'seco_50', label: 'Seco -50%' },
  { id: 'umido_120', label: 'Úmido +20%' },
  { id: 'fator_personalizado', label: 'Percentual personalizado' },
  { id: 'seca_repetida', label: 'Repetir seca histórica' },
  { id: 'reamostragem_anual', label: 'Reamostragem de anos' },
]
const ANO_MIN_SERIE = 1911
const ANO_MAX_SERIE = 2021

const m3sToLps = value => Number(((parseFloat(value) || 0) * 1000).toFixed(3))
const lpsToM3s = value => Math.max(0, (parseFloat(value) || 0) / 1000)

function getCapacidadeHm3(reservatorio) {
  if (!reservatorio) return 0
  const chaveCapacidade = Object.keys(reservatorio).find(k => k.startsWith('CAPAC'))
  return parseFloat(reservatorio.capacidade_hm3 ?? reservatorio[chaveCapacidade] ?? 0) || 0
}

// lista de anos disponíveis pra seleção: de 1911 até 2020
const ANOS  = Array.from({ length: 110 }, (_, i) => 1911 + i)

// paleta de cores usada nos gráficos quando tem mais de um reservatório
const COLORS = [
  { stroke: 'var(--serie-1)', fill: 'var(--serie-1)', fillOp: 0.15 },
  { stroke: 'var(--serie-2)', fill: 'var(--serie-2)', fillOp: 0.15 },
  { stroke: 'var(--serie-3)', fill: 'var(--serie-3)', fillOp: 0.15 },
  { stroke: 'var(--serie-4)', fill: 'var(--serie-4)', fillOp: 0.15 },
]

// modo escuro: paleta compartilhada (tema.js) e ajustes próprios do simulador
const CSS_ESCURO = cssEscuro('.sim-root.app-dark') + `
.sim-root.app-dark .sim-ghost{background:var(--card);color:var(--text-mid);border-color:var(--border)}
.sim-root.app-dark .sim-ghost:hover{background:var(--orange-pale);color:var(--orange-deep);border-color:var(--orange-deep)}
.sim-root.app-dark .sim-tab.off{color:var(--text-light)}
.sim-root.app-dark .sim-aviso-api{background:var(--yellow-pale)!important;border-color:var(--yellow)!important}
.sim-root.app-dark .sim-aviso-api div,.sim-root.app-dark .sim-aviso-api code{color:var(--text-mid)!important;background:transparent!important}`

// CSS global injetado no componente — define as variáveis de cor, fontes,
// animações e os estilos das classes reutilizáveis (.sim-tab, .sim-ghost, etc.)
const CSS = `
  .sim-root *, .sim-root *::before, .sim-root *::after { box-sizing: border-box; }
  .sim-root {
    --bg: #f4f7fa; --orange: #0369a1; --orange-light: #7dd3fc;
    --orange-pale: #e0f2fe; --orange-deep: #075985; --orange-glow: rgba(3,105,161,0.18);
    --teal: #2a9d8f; --teal-pale: #d4f5ef;
    --blue: #264fa3; --blue-light: #4a7cc7; --blue-pale: #dde8f8;
    --red: #d94040; --red-pale: #fde8e8;
    --yellow: #d4a017; --yellow-pale: #fef3cd;
    --text: #0f172a; --text-mid: #334155; --text-light: #5b6b7d;
    --border: #dbe3ea; --border-light: #edf1f5; --card: #ffffff;
    --card-2: #ffffff; --campo: #f8fafc; --grade: #dbe3ea;
    --serie-1: #264fa3; --serie-2: #e07b2a; --serie-3: #2a9d8f; --serie-4: #9b2dca;
    --faixa-normal: #2a9d8f; --faixa-alerta: #d4a017; --faixa-seca: #e07b2a; --faixa-severa: #d94040; --faixa-colapso: #7f1d1d;
    --shadow-sm: 0 1px 4px rgba(15,23,42,0.08);
    --shadow: 0 2px 16px rgba(15,23,42,0.10);
    --radius: 10px; --radius-sm: 8px; --radius-xs: 6px;
    font-family: 'Fira Sans', sans-serif;
    background: var(--bg); color: var(--text);
    -webkit-font-smoothing: antialiased;
  }
  .sim-root ::-webkit-scrollbar { width: 5px; height: 5px; }
  .sim-root ::-webkit-scrollbar-track { background: var(--bg); }
  .sim-root ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 10px; }
  .sim-root input, .sim-root select, .sim-root textarea, .sim-root button { font-family: 'Fira Sans', sans-serif; }
  @keyframes sim-fade { from { opacity:0; transform:translateY(6px); } to { opacity:1; transform:translateY(0); } }
  @keyframes sim-spin  { to { transform: rotate(360deg); } }
  .sim-fade { animation: sim-fade 0.2s ease-out backwards; }
  .sim-spin { animation: sim-spin 1.2s linear infinite; }
  .sim-tab { padding:8px 16px; border-radius:9px; border:none; font-size:12px; font-weight:700; cursor:pointer; transition:all 0.15s; white-space:nowrap; }
  .sim-tab.on  { background:var(--orange-pale); color:var(--orange-deep); }
  .sim-tab.off { background:none; color:var(--text-light); }
  .sim-tab.off:hover { background:var(--orange-pale); color:var(--orange); }
  .sim-ghost { display:flex; align-items:center; gap:6px; background:none; border:1.5px solid var(--border); border-radius:var(--radius-xs); padding:6px 12px; font-size:11.5px; font-weight:600; color:var(--text-mid); cursor:pointer; transition:all 0.15s; }
  .sim-ghost:hover { border-color:var(--orange); color:var(--orange); }
  .sim-plano-inp { width:100%; border:1.5px solid transparent; border-radius:4px; background:transparent; text-align:center; font-size:11px; font-family:'Fira Sans',sans-serif; color:var(--text); padding:3px 2px; transition:all 0.15s; outline:none; }
  .sim-plano-inp:focus { border-color:var(--orange); background:var(--orange-pale); }
  .sim-tr:hover td { background: var(--orange-pale) !important; }
  .sim-root button:focus-visible, .sim-root input:focus-visible, .sim-root select:focus-visible {
    outline: 2px solid var(--orange-deep); outline-offset: 2px;
  }
  .sim-root .sim-invalid { border-color: var(--red) !important; background: var(--red-pale) !important; }
  .sim-erro-campo { font-size: 10px; color: var(--red); margin-top: 3px; font-weight: 600; line-height: 1.3; }
  .sim-layout { padding: 0; display: grid; grid-template-columns: 300px minmax(0, 1fr); gap: 0; align-items: start; }
  .sim-config-card { counter-reset: passo; }
  .sim-layout.recolhido { grid-template-columns: minmax(0, 1fr); }
  .sim-passo { display: flex; align-items: center; gap: 9px; font-size: 13px; font-weight: 700; color: var(--text); margin: 16px -18px 10px; padding: 14px 18px 0; border-top: 1px solid var(--border); }
  .sim-passo::before { counter-increment: passo; content: counter(passo); width: 22px; height: 22px; border-radius: 50%; background: var(--orange-pale); color: var(--orange-deep); font-size: 11.5px; font-weight: 800; display: inline-grid; place-items: center; flex: none; }
  .sim-passo svg { display: none; }
  .sim-config-wrap { display: contents; }
  .sim-config-wrap.oculto { display: none; }
  .sim-graficos { display: grid; grid-template-columns: minmax(0, 1fr); gap: 12px; }
  .sim-graficos > .sim-graf-largo { grid-column: 1 / -1; }
  .sim-duas-col { display: grid; grid-template-columns: minmax(0, 1fr); gap: 12px; align-items: start; }
  @media (min-width: 1200px) {
    .sim-layout.recolhido .sim-graficos { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .sim-layout.recolhido .sim-duas-col { grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr); }
  }
  .sim-pilha { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
  .sim-resumo { display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap; padding: 14px 18px; }
  .sim-resumo-titulo { font-size: 17px; font-weight: 800; color: var(--text); }
  .sim-resumo-dados { display: flex; flex-wrap: wrap; gap: 6px 18px; margin-top: 6px; }
  .sim-resumo-dado { font-size: 11.5px; color: var(--text-light); }
  .sim-resumo-dado strong { color: var(--text); font-weight: 700; }
  .sim-header { padding: 18px 26px 0; }
  @media (max-width: 920px) {
    .sim-layout { grid-template-columns: minmax(0, 1fr); padding: 0; }
    .sim-header { padding: 14px 12px 12px; }
    .sim-root .recharts-legend-wrapper { font-size: 9px !important; }
  }
  @media (prefers-reduced-motion: reduce) {
    .sim-fade, .sim-spin { animation: none !important; }
  }
`

// cria o objeto de API com os métodos de busca e simulação
// usa a URL passada como prop ou a variável de ambiente VITE_API_URL
function makeApi(base) {
  const b = base || import.meta.env?.VITE_API_URL || 'http://127.0.0.1:8000'

  // faz um GET simples e retorna o JSON; lança erro se der ruim
  const get  = async (p) => {
    const r = await fetch(`${b}${p}`)
    if (!r.ok) {
      const e = await r.json().catch(() => ({}))
      throw new Error(typeof e.detail === 'string' ? e.detail : `Erro ${r.status} ao consultar ${p}`)
    }
    return r.json()
  }

  // faz um POST com body JSON; trata os erros de validação do backend
  const post = async (p, body) => {
    const r = await fetch(`${b}${p}`, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body) })
    if (!r.ok) {
      const e = await r.json().catch(() => ({}))
      if (Array.isArray(e.detail)) throw new Error(e.detail.map(x => String(x.msg || '').replace(/^Value error,\s*/, '')).join(' '))
      throw new Error(typeof e.detail==='string' ? e.detail : JSON.stringify(e.detail) || 'Erro')
    }
    return r.json()
  }

  return {
    fetchReservatorios: () => get('/api/reservatorios'),
    fetchPresets:       () => get('/api/presets'),
    fetchEstacoesEvap:  () => get('/api/evaporacao/estacoes'),
    fetchPlanoSecas:    (cod) => get(`/api/plano-secas/${encodeURIComponent(cod)}`),
    runSimulacao:       (payload) => post('/api/simular', payload),
    analisarPersonalizado: (payload) => post('/api/reservatorio-personalizado/analisar', payload),
    gerarRelatorioPdf: async (payload) => {
      const r = await fetch(`${b}/api/relatorio/pdf`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
      })
      if (!r.ok) {
        const e = await r.json().catch(() => ({}))
        throw new Error(typeof e.detail === 'string' ? e.detail : 'Não foi possível gerar o PDF.')
      }
      return r.blob()
    },
  }
}

// fator de conversão de m³/s para hm³ respeitando os dias do mês do registro (30 dias por padrão)
const fatorHm3Reg = d => ((parseFloat(d?.['Dias no Mês']) || 30) * 86400) / 1e6

// exporta os resultados da simulação pra um arquivo Excel (.xlsx)
function exportExcel(resultados, modo) {
  const wb = XLSX.utils.book_new()
  const isSerie = modo === 'Série'

  resultados.forEach(r => {
    const rows = r.dados.map(d => {
      const fator = fatorHm3Reg(d)
      const row = {
        'Mês/Ano':                     d.Data,
        'Dias no Mês':                 parseInt(d['Dias no Mês'], 10) || 30,
        'Armazenamento Inicial (hm³)': parseFloat(d['Armazenamento Inicial'] ?? 0),
        'Armazenamento Final (hm³)':   parseFloat(d['Armazenamento Final'] ?? 0),
        'Afluências (hm³/mês)':        parseFloat(d['Afluências (hm³/mês)'] ?? 0),
        'Evaporação (hm³)':            parseFloat(d['Evaporação (hm³)'] ?? 0),
        'Demanda Solicitada (m³/s)':   parseFloat(d['Demanda Solicitada (m³/s)'] ?? 0),
        'Demanda Aplicada (m³/s)':     parseFloat(d['Demanda Aplicada (m³/s)'] ?? d['Demanda Solicitada (m³/s)'] ?? 0),
        'Demanda Atendida (m³/s)':     parseFloat(d['Demanda Atendida (m³/s)'] ?? 0),
        'Retirada Total (m³/s)':       parseFloat(d['Retirada Total (m³/s)'] ?? 0),
        'Demanda Atendida (hm³)':      parseFloat(d['Demanda Atendida (m³/s)'] ?? 0) * fator,
        'Déficit Planejado (m³/s)':     parseFloat(d['Déficit Planejado (m³/s)'] ?? 0),
        'Déficit Não Planejado (m³/s)': parseFloat(d['Déficit Não Planejado (m³/s)'] ?? 0),
        'Déficit Total (m³/s)':         parseFloat(d['Déficit Total (m³/s)'] ?? 0),
        'Déficit Planejado (hm³)':      parseFloat(d['Déficit Planejado (hm³)'] ?? 0),
        'Déficit Não Planejado (hm³)':  parseFloat(d['Déficit Não Planejado (hm³)'] ?? 0),
        'Déficit Total (hm³)':          parseFloat(d['Déficit Total (hm³)'] ?? 0),
        'Racionamento (%)':            parseFloat(d['Racionamento (%)'] ?? 0),
        'Vertimento (hm³)':            parseFloat(d['Vertimento (hm³)'] ?? 0),
        'Falha':                       d['Falha'] ?? 'Não',
        'Colapso Operacional':         d['Colapso Operacional'] ?? 'N/A',
        'Modo Operação':               d['Modo Operação'] ?? 'Normal',
      }
      if (isSerie) {
        row['Transferência Recebida (m³/s)'] = parseFloat(d['Transferência Recebida (m³/s)'] ?? 0)
        row['Transferência Enviada (m³/s)']  = parseFloat(d['Transferência Enviada (m³/s)'] ?? 0)
      }
      return row
    })
    const ws = XLSX.utils.json_to_sheet(rows)
    XLSX.utils.book_append_sheet(wb, ws, r.reservatorio.slice(0, 31))
  })
  const nomeAcude = resultados[0]?.reservatorio 
    ? resultados[0].reservatorio.replace(/\s+/g, '_') 
    : 'hidrica'

  XLSX.writeFile(wb, `simulacao_${nomeAcude}.xlsx`)
}

function Card({ children, style, className = '' }) {
  return <div className={className} style={{ background:'var(--card)', border:'1.5px solid var(--border)', borderRadius:'var(--radius)', boxShadow:'var(--shadow)', ...style }}>{children}</div>
}

function Label({ icon: Icon, children }) {
  return (
    <div className="sim-passo">
      {Icon && <Icon size={14} strokeWidth={2.2} aria-hidden="true" />}<span>{children}</span>
    </div>
  )
}

function FC({ as='input', children, style, invalid=false, className='', onFocus, onBlur, onChange, value, ...props }) {
  // Campos numéricos guardam o texto digitado enquanto estão em foco. Assim o
  // usuário pode apagar o valor (o estado recebe 0) sem que o campo volte a
  // exibir "0" antes do novo número.
  const [rascunho, setRascunho] = useState(null)
  const numerico = as !== 'select' && props.type === 'number'
  const base = { width:'100%', minHeight:36, padding:'7px 10px', border:'1px solid var(--border)', borderRadius:8, background:'var(--campo)', color:'var(--text)', fontSize:13, fontWeight:500, fontFamily:'"Fira Sans", sans-serif', outline:'none', transition:'border-color 0.15s', ...style }
  const onF = e => { e.target.style.borderColor = 'var(--orange)'; onFocus?.(e) }
  const onB = e => { e.target.style.borderColor = 'var(--border)'; if (numerico) setRascunho(null); onBlur?.(e) }
  const onC = e => { if (numerico) setRascunho(e.target.value); onChange?.(e) }
  const extra = { className: `${className} ${invalid ? 'sim-invalid' : ''}`.trim(), 'aria-invalid': invalid || undefined }
  if (as === 'select') return <select style={{ ...base, appearance:'none', cursor:'pointer' }} onFocus={onF} onBlur={onB} onChange={onC} value={value} {...extra} {...props}>{children}</select>
  return <input style={base} onFocus={onF} onBlur={onB} onChange={onC} value={numerico && rascunho !== null ? rascunho : value} {...extra} {...props} />
}

// mensagem de erro exibida logo abaixo de um campo
function ErroCampo({ id, children }) {
  if (!children) return null
  return <div id={id} className="sim-erro-campo" role="alert">{children}</div>
}

// valida a configuração antes do envio; devolve { geral: [...], itens: [{campo: msg}] }
function validarConfiguracao({ items, modo, mesIni, anoIni, mesFim, anoFim, cenarioHidrologico, fatorAfluencia, secaAnoIni, secaAnoFim, limiteColapso }) {
  const itens = items.map(it => {
    const e = {}
    if (!String(it.nome || '').trim()) e.nome = 'Selecione o reservatório.'
    const vol = parseFloat(it.volPct)
    if (!Number.isFinite(vol) || vol < 0 || vol > 100) e.volPct = 'Use um valor entre 0 e 100%.'
    const dem = parseFloat(it.demanda1 ?? it.demanda)
    if (!Number.isFinite(dem) || dem < 0) e.demanda = 'A demanda não pode ser negativa.'
    const gat = parseFloat(it.gatilho)
    if (modo !== 'Individual' && (!Number.isFinite(gat) || gat < 0 || gat > 100)) e.gatilho = 'Use um valor entre 0 e 100%.'
    const vmPct = parseFloat(it.volumeMinimoPct ?? 0)
    if (!Number.isFinite(vmPct) || vmPct < 0 || vmPct > 100) e.volumeMinimo = 'Use um valor entre 0 e 100%.'
    return e
  })
  const geral = {}
  if (limiteColapso !== '' && limiteColapso !== null && limiteColapso !== undefined) {
    const lc = parseFloat(limiteColapso)
    if (!Number.isFinite(lc) || lc < 0 || lc > 100) geral.limiteColapso = 'Use um percentual entre 0 e 100%.'
  }
  const temPersonalizado = items.some(it => Array.isArray(it.serie_personalizada) && it.serie_personalizada.length > 0)
  const anoMin = temPersonalizado ? 1800 : ANO_MIN_SERIE
  const anoMax = temPersonalizado ? 2100 : ANO_MAX_SERIE
  const ai = parseInt(anoIni), af = parseInt(anoFim)
  if (!Number.isFinite(ai) || ai < anoMin || ai > anoMax) geral.anoIni = `Ano entre ${anoMin} e ${anoMax}.`
  if (!Number.isFinite(af) || af < anoMin || af > anoMax) geral.anoFim = `Ano entre ${anoMin} e ${anoMax}.`
  if (!geral.anoIni && !geral.anoFim && ai * 12 + MESES.indexOf(mesIni) > af * 12 + MESES.indexOf(mesFim)) geral.periodo = 'O início deve ser anterior ao fim.'
  if (cenarioHidrologico === 'fator_personalizado') {
    const fp = parseFloat(fatorAfluencia)
    if (!Number.isFinite(fp) || fp < 0 || fp > 500) geral.fator = 'Use um percentual entre 0 e 500%.'
  }
  if (cenarioHidrologico === 'seca_repetida') {
    const a = parseInt(secaAnoIni), b = parseInt(secaAnoFim)
    if (!Number.isFinite(a) || !Number.isFinite(b) || a < ANO_MIN_SERIE || b > ANO_MAX_SERIE) geral.seca = `Informe anos entre ${ANO_MIN_SERIE} e ${ANO_MAX_SERIE}.`
    else if (a > b) geral.seca = 'O ano inicial da seca deve ser anterior ao final.'
  }
  const temErro = Object.keys(geral).length > 0 || itens.some(e => Object.keys(e).length > 0)
  return { geral, itens, temErro }
}

const CTip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null
  return (
    <div style={{ background:'var(--card)', border:'1.5px solid var(--border)', borderRadius:10, padding:'9px 13px', boxShadow:'var(--shadow)', fontSize:11 }}>
      <div style={{ fontWeight:700, marginBottom:5, color:'var(--text)' }}>{label}</div>
      {payload.map((p,i) => (
        <div key={i} style={{ display:'flex', gap:7, alignItems:'center', marginBottom:2 }}>
          <div style={{ width:7, height:7, borderRadius:'50%', background:p.color }} />
          <span style={{ color:'var(--text-mid)' }}>{p.name}:</span>
          <span style={{ fontWeight:600, fontFamily:'Fira Code', color:'var(--text)' }}>{typeof p.value==='number'?p.value.toFixed(2):p.value}</span>
        </div>
      ))}
    </div>
  )
}

function tickFmt(v) { if (!v) return ''; const p=v.split('-'); return `${p[1]}/${p[0]?.slice(2)}` }

function MCard({ label, value, sub, variant='default', icon:Icon }) {
  const C = { default:{a:'var(--orange)',b:'var(--orange-pale)',t:'var(--orange)'}, success:{a:'var(--teal)',b:'var(--teal-pale)',t:'var(--teal)'}, danger:{a:'var(--red)',b:'var(--red-pale)',t:'var(--red)'}, info:{a:'var(--blue)',b:'var(--blue-pale)',t:'var(--blue)'}, yellow:{a:'var(--yellow)',b:'var(--yellow-pale)',t:'var(--yellow)'} }[variant]
  return (
    <div className="sim-fade" style={{ background:'var(--card)', border:'1.5px solid var(--border)', borderRadius:'var(--radius)', padding:'14px 16px', boxShadow:'var(--shadow)', position:'relative', overflow:'hidden' }}>
      <div style={{ position:'absolute', top:0, left:0, right:0, height:3, background:C.a, borderRadius:'4px 4px 0 0' }} />
      <div style={{ display:'flex', alignItems:'flex-start', justifyContent:'space-between', marginBottom:7 }}>
        <div style={{ fontSize:9.5, fontWeight:700, color:'var(--text-light)', textTransform:'uppercase', letterSpacing:'0.06em' }}>{label}</div>
        {Icon && <div style={{ width:24, height:24, borderRadius:6, background:C.b, display:'flex', alignItems:'center', justifyContent:'center' }}><Icon size={12} color={C.a} strokeWidth={2.5} /></div>}
      </div>
      <div style={{ fontSize:24, fontWeight:800, color:C.t, fontFamily:'Fira Code', lineHeight:1, marginBottom:4 }}>{value}</div>
      <div style={{ fontSize:10.5, color:'var(--text-light)', lineHeight:1.4 }}>{sub}</div>
    </div>
  )
}

function calcFalhasConjuntas(resultados, modo) {
  if (!resultados?.length) return []
  const n = resultados[0].dados.length
  return Array.from({length:n}, (_,t) =>
    resultados.some(r=>r.dados[t]?.['Falha']==='Sim')
  )
}

function MetricsRow({ resultados, modo, sistema }) {
  if (!resultados?.length) return null
  const totalMeses = resultados[0].dados.length
  const falhasConj = calcFalhasConjuntas(resultados, modo)
  const falhasSist = sistema?.meses_falha_qualquer_unidade ?? falhasConj.filter(Boolean).length
  const multi = resultados.length > 1
  const falhasTodas = sistema?.meses_falha_simultanea ?? (multi
    ? Array.from({length: totalMeses}, (_, t) => resultados.every(r => r.dados[t]?.['Falha'] === 'Sim')).filter(Boolean).length
    : falhasSist)
  
  let rac=0, racM=0, atend=0, solic=0, vert=0, evap=0, transfHm3=0

  // Agrupa os dados por mês para não somar as métricas do sistema em dobro
  for (let t = 0; t < totalMeses; t++) {
    let teveRacNoMes = false
    let racMaxNoMes = 0
    
    resultados.forEach(r => {
      const d = r.dados[t]
      if (!d) return
      
      const rc = parseFloat(d['Racionamento (%)'])||0
      if (rc > 0) {
        teveRacNoMes = true
        racMaxNoMes = Math.max(racMaxNoMes, rc) // Pega o racionamento mais severo do sistema
      }
      
      atend += parseFloat(d['Demanda Atendida (m³/s)'])||0
      solic += parseFloat(d['Demanda Solicitada (m³/s)'])||0
      vert  += parseFloat(d['Vertimento (hm³)'])||0
      evap  += parseFloat(d['Evaporação (hm³)'])||0
      transfHm3 += (parseFloat(d['Transferência Recebida (m³/s)'])||0) * fatorHm3Reg(d)
    })
    
    // Contabiliza o mês de racionamento apenas 1 vez para o sistema
    if (teveRacNoMes) {
      racM++
      rac += racMaxNoMes
    }
  }

  const freq  = totalMeses>0?((falhasSist/totalMeses)*100).toFixed(1):'0.0'
  const at    = solic>0?((atend/solic)*100).toFixed(1):'100.0'
  const rm    = racM>0?(rac/racM).toFixed(1):'0.0'
  const ok    = parseFloat(freq)===0

  return (
    <div style={{ display:'grid', gridTemplateColumns:'repeat(auto-fit,minmax(min(172px,100%),1fr))', gap:10 }}>
      <div className="sim-fade" style={{ background:'var(--card)', border:`1.5px solid ${ok?'var(--teal-pale)':'var(--red-pale)'}`, borderRadius:'var(--radius)', padding:'14px 16px', boxShadow:'var(--shadow)', position:'relative', overflow:'hidden' }}>
        <div style={{ position:'absolute', top:0, left:0, right:0, height:3, background:ok?'var(--teal)':'var(--red)', borderRadius:'4px 4px 0 0' }} />
        <div style={{ display:'flex', justifyContent:'space-between', gap:8, marginBottom:7 }}>
          <div style={{ fontSize:9.5, fontWeight:700, color:'var(--text-light)', textTransform:'uppercase', letterSpacing:'0.06em' }}>{multi ? 'Meses com Falha' : 'Freq. de Falha'}</div>
          <div style={{ width:24, height:24, borderRadius:6, background:ok?'var(--teal-pale)':'var(--red-pale)', display:'flex', alignItems:'center', justifyContent:'center' }}>
            {ok?<CheckCircle2 size={12} color="var(--teal)"/>:<AlertCircle size={12} color="var(--red)"/>}
          </div>
        </div>
        <div style={{ fontSize:24, fontWeight:800, color:ok?'var(--teal)':'var(--red)', fontFamily:'Fira Code', lineHeight:1, marginBottom:4 }}>{freq}%</div>
        <div style={{ fontSize:10.5, color:'var(--text-light)' }}>{ok?'✓ Sistema 100% abastecido':`${falhasSist} mês(es) em ${totalMeses}${multi ? ' com falha em ao menos 1 reservatório' : ''}`}</div>
        {multi && <div style={{ fontSize:10.5, color:'var(--text-light)', marginTop:2 }}>{`Falha simultânea (unidades c/ demanda): ${falhasTodas} mês(es)`}</div>}
      </div>
      <MCard label="Atendimento Médio" value={`${at}%`} sub="Demanda atendida vs solicitada" variant={parseFloat(at)>=95?'success':parseFloat(at)>=80?'yellow':'danger'} icon={BarChart3}/>
      <MCard label="Meses Simulados" value={totalMeses} sub={`${resultados.length} reservatório(s)`} variant="info" icon={TrendingDown}/>
      <MCard label="Rac. Médio" value={`${rm}%`} sub={`em ${racM} mês(es) c/ restrição`} variant={parseFloat(rm)>20?'danger':parseFloat(rm)>0?'yellow':'success'} icon={AlertCircle}/>
      <MCard label="Evaporação Total" value={evap.toFixed(1)} sub="hm³ no período" variant="default" icon={Droplets}/>
      <MCard label="Vertimento Total" value={vert.toFixed(1)} sub={multi ? 'hm³ (soma das unidades)' : 'hm³ excedente'} variant={vert>0?'info':'success'} icon={Droplets}/>
      {transfHm3>0 && <MCard label="Transferências" value={transfHm3.toFixed(1)} sub="hm³ transferidos" variant="yellow" icon={ArrowLeftRight}/>}
    </div>
  )
}
function MesesAbastecidos({ resultados, modo, params }) {
  if (!resultados?.length) return null
  const totalSist = resultados[0].dados.length
  return (
    <Card className="sim-fade" style={{ padding:'16px 20px' }}>
      <div style={{ fontSize:13, fontWeight:800, color:'var(--text)', marginBottom:12, display:'flex', alignItems:'center', gap:8 }}>
        <Activity size={15} color="var(--orange)"/>
        Meses Abastecidos por Reservatório
      </div>
      <div style={{ display:'grid', gridTemplateColumns:'repeat(auto-fill,minmax(200px,1fr))', gap:10 }}>
        {resultados.map((r,i) => {
          const isParalelo = modo === 'Paralelo'
          const mesesComResp = isParalelo
            ? r.dados.filter(d => (parseFloat(d['Demanda Solicitada (m³/s)'])||0) > 0)
            : r.dados
          const atend = mesesComResp.filter(d => d['Falha']==='Não').length
          const base  = mesesComResp.length
          const pct   = base > 0 ? ((atend / base) * 100) : 0
          const cor     = pct>=95?'var(--teal)':pct>=80?'var(--yellow)':'var(--red)'
          const corPale = pct>=95?'var(--teal-pale)':pct>=80?'var(--yellow-pale)':'var(--red-pale)'
          return (
            <div key={i} style={{ background:'var(--bg)', border:'1.5px solid var(--border)', borderRadius:'var(--radius-sm)', padding:'12px 14px' }}>
              <div style={{ fontSize:11, fontWeight:700, color:'var(--text-mid)', marginBottom:6, whiteSpace:'nowrap', overflow:'hidden', textOverflow:'ellipsis' }}>{r.reservatorio}</div>
              <div style={{ display:'flex', alignItems:'baseline', gap:5, marginBottom:6 }}>
                <span style={{ fontSize:22, fontWeight:800, color:cor, fontFamily:'Fira Code' }}>{atend}</span>
                <span style={{ fontSize:11, color:'var(--text-light)' }}>
                  {isParalelo ? `/ ${base} meses c/ responsabilidade` : `/ ${totalSist} meses`}
                </span>
              </div>
              <div style={{ height:6, background:'var(--border)', borderRadius:99, overflow:'hidden' }}>
                <div style={{ width:`${pct}%`, height:'100%', background:cor, borderRadius:99, transition:'width 0.6s ease' }}/>
              </div>
              <div style={{ marginTop:5, display:'flex', justifyContent:'space-between' }}>
                <span style={{ fontSize:10, background:corPale, color:cor, borderRadius:20, padding:'1px 8px', fontWeight:700 }}>{pct.toFixed(1)}% atendido</span>
                {base-atend>0 && <span style={{ fontSize:10, color:'var(--red)' }}>{base-atend} falha(s)</span>}
              </div>
              {isParalelo && base < totalSist && (
                <div style={{ marginTop:4, fontSize:10, color:'var(--text-light)' }}>
                  {totalSist-base} mês(es) sob responsabilidade do outro reservatório
                </div>
              )}
            </div>
          )
        })}
      </div>
    </Card>
  )
}

function FailureDetail({ resultados }) {
  if (!resultados?.length) return null
  const falhas = []
  
  resultados.forEach(r => r.dados.forEach(d => {
    if (d['Falha']==='Sim') {
      falhas.push({ 
        reservatorio:r.reservatorio, 
        data:d.Data, 
        volIni:parseFloat(d['Armazenamento Inicial']||0).toFixed(2), 
        demSol:parseFloat(d['Demanda Solicitada (m³/s)']||0).toFixed(3), 
        demAt:parseFloat(d['Demanda Atendida (m³/s)']||0).toFixed(3), 
        rac:parseFloat(d['Racionamento (%)']||0).toFixed(1), 
        modo:d['Modo Operação'] 
      })
    }
  }))

  // Ordena cronologicamente para a tabela ficar bonita
  falhas.sort((a,b) => a.data.localeCompare(b.data))

  return (
    <Card style={{ padding:'16px 20px', borderColor:falhas.length>0?'var(--red-pale)':'var(--teal-pale)' }}>
      <div style={{ display:'flex', alignItems:'center', gap:9, marginBottom:falhas.length?12:0 }}>
        {falhas.length>0?<AlertCircle size={16} color="var(--red)"/>:<CheckCircle2 size={16} color="var(--teal)"/>}
        <div>
          <div style={{ fontSize:13, fontWeight:800, color:'var(--text)' }}>Falha de Atendimento da Demanda</div>
          {!falhas.length && <div style={{ fontSize:11.5, color:'var(--teal)', marginTop:2, fontWeight:600 }}>✓ Nenhuma falha no período.</div>}
        </div>
      </div>
      {falhas.length>0 && (
        <div style={{ maxHeight:250, overflowY:'auto', display:'flex', flexDirection:'column', gap:4 }}>
          {falhas.map((f,i) => (
            <div key={i} style={{ background:'var(--red-pale)', borderRadius:'var(--radius-xs)', padding:'8px 12px', display:'flex', alignItems:'center', justifyContent:'space-between', gap:8, flexWrap:'wrap' }}>
              <div style={{ display:'flex', alignItems:'center', gap:7 }}>
                <div style={{ background:'var(--red)', color:'#fff', borderRadius:5, padding:'1px 7px', fontSize:10, fontWeight:700, fontFamily:'Fira Code' }}>{f.data}</div>
                <span style={{ fontSize:11.5, fontWeight:700, color:'var(--red)' }}>{f.reservatorio}</span>
              </div>
              <div style={{ display:'flex', gap:10, fontSize:10.5, color:'var(--text-mid)', flexWrap:'wrap' }}>
                <span>Vol: <strong style={{ fontFamily:'Fira Code' }}>{f.volIni} hm³</strong></span>
                <span>Sol.: <strong style={{ fontFamily:'Fira Code' }}>{f.demSol}</strong></span>
                <span>At.: <strong style={{ fontFamily:'Fira Code', color:'var(--red)' }}>{f.demAt}</strong></span>
                {parseFloat(f.rac)>0 && <span>Rac: <strong>{f.rac}%</strong></span>}
                <span style={{ background:'rgba(217,64,64,0.1)', borderRadius:4, padding:'1px 5px', fontSize:10, fontWeight:600, color:'var(--red)' }}>{f.modo}</span>
              </div>
            </div>
          ))}
        </div>
      )}
    </Card>
  )
}
function ChartCard({ title, subtitle, children, action }) {
  return (
    <Card className="sim-fade" style={{ padding:'16px 18px' }}>
      <div style={{ marginBottom:12, display:'flex', alignItems:'flex-start', justifyContent:'space-between', gap:10 }}>
        <div>
          <div style={{ fontSize:13, fontWeight:800, color:'var(--text)' }}>{title}</div>
          {subtitle && <div style={{ fontSize:11, color:'var(--text-light)', marginTop:2 }}>{subtitle}</div>}
        </div>
        {action}
      </div>
      {children}
    </Card>
  )
}

function ExportTableImageButton({ targetId, filename }) {
  return (
    <button
      type="button"
      className="sim-ghost"
      title="Exportar tabela como imagem PNG"
      onClick={() => downloadElementAsPng(document.getElementById(targetId), filename)}
      style={{ flexShrink:0 }}
    >
      <Download size={12}/> Imagem PNG
    </button>
  )
}

function ResSel({ resultados, sel, onChange }) {
  if (resultados.length <= 1) return null
  return (
    <div style={{display:'flex',gap:4,flexWrap:'wrap',marginBottom:8}}>
      <button onClick={()=>onChange('todos')} style={{padding:'4px 11px',borderRadius:20,border:`1.5px solid ${sel==='todos'?'var(--orange)':'var(--border)'}`,background:sel==='todos'?'var(--orange-pale)':'none',color:sel==='todos'?'var(--orange-deep)':'var(--text-light)',fontSize:10.5,fontWeight:700,cursor:'pointer',transition:'all 0.15s'}}>Sobrepostos</button>
      {resultados.map((r,i)=>(
        <button key={i} onClick={()=>onChange(i)} style={{padding:'4px 11px',borderRadius:20,border:`1.5px solid ${sel===i?COLORS[i%4].stroke:'var(--border)'}`,background:sel===i?`color-mix(in srgb, ${COLORS[i%4].stroke} 10%, transparent)`:'none',color:sel===i?COLORS[i%4].stroke:'var(--text-light)',fontSize:10.5,fontWeight:700,cursor:'pointer',transition:'all 0.15s'}}>{r.reservatorio}</button>
      ))}
    </div>
  )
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

  const zoomProps = {
    onMouseDown: e => e?.activeLabel !== undefined && setLeft(e.activeLabel),
    onMouseMove: e => left !== null && e?.activeLabel !== undefined && setRight(e.activeLabel),
    onMouseUp: () => {
      if (left !== null && right !== null && String(left) !== String(right)) setDomain({ start: left, end: right })
      setLeft(null)
      setRight(null)
    },
  }

  return {
    data: activeData,
    isZoomed: Boolean(domain),
    reset: () => setDomain(null),
    props: zoomProps,
    area: left !== null && right !== null
      ? <ReferenceArea x1={left} x2={right} strokeOpacity={0.3} fill="var(--teal)" fillOpacity={0.16} />
      : null,
  }
}

function ZoomReset({ zoom }) {
  if (!zoom?.isZoomed) return null
  return (
    <button className="sim-ghost" onClick={zoom.reset} style={{ marginBottom: 8, padding: '5px 9px', fontSize: 10 }}>
      Resetar zoom
    </button>
  )
}

function normalizarNomeFaixa(nome) {
  return String(nome || '')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .trim()
    .toLowerCase()
}

function nomeFaixaGrafico(d) {
  if (d?.Falha === 'Sim') return 'Colapso'
  return String(d?.['Modo Operação'] || '').trim() || 'Normal'
}

function corFaixaGrafico(nome, racionamento = 0) {
  const faixa = normalizarNomeFaixa(nome)
  if (faixa.includes('colapso') || faixa.includes('falha')) return 'var(--faixa-colapso)'
  if (faixa.includes('normal') || faixa.includes('acima do teto')) return 'var(--faixa-normal)'
  if (faixa.includes('alerta') || faixa.includes('atencao')) return 'var(--faixa-alerta)'
  if (faixa.includes('severa') || faixa.includes('emerg') || faixa.includes('critic')) return 'var(--faixa-severa)'
  if (faixa.includes('seca')) return 'var(--faixa-seca)'
  if (racionamento >= 70) return 'var(--faixa-severa)'
  if (racionamento >= 35) return 'var(--faixa-seca)'
  if (racionamento > 0) return 'var(--faixa-alerta)'
  return 'var(--serie-1)'
}

function Charts({ resultados, params, modo, usarNiveisMeta = false, soVolume = false }) {
  const [selVol,setSelVol]=useState('todos')
  const [selDem,setSelDem]=useState('todos')
  const [selRac,setSelRac]=useState('todos')
  const [selBal,setSelBal]=useState('todos')
  const [selTr,setSelTr]=useState('todos')
  const [marcarFalhas,setMarcarFalhas]=useState(true)
  const [destacarRac,setDestacarRac]=useState(false)

  if (!resultados?.length) return null

  const allD = [...new Set(resultados.flatMap(r => r.dados.map(d => d.Data)))].sort()
  const iv   = Math.max(0, Math.floor(allD.length/12)-1)
  const resSel = (sel) => sel==='todos' ? resultados : [resultados[sel]]
  const volSeriesMeta = {}

  const mkVolData = (sel) => {
    const res = resSel(sel)
    const prevByRes = {}
    return allD.map(data => {
      const p = {data, __rac: 0}
      res.forEach((r,i) => {
        const d = r.dados.find(x=>x.Data===data)
        const ri = resultados.indexOf(r)
        const cap = params?.[ri]?.capacidade || 1
        if(d){
          const vf = parseFloat(d['Armazenamento Final'])||0
          const volPct = cap>0 ? parseFloat(((vf/cap)*100).toFixed(1)) : 0
          p.__rac = Math.max(p.__rac, parseFloat(d['Racionamento (%)']) || 0)
          if (d['Falha'] === 'Sim') p[`Falha (${r.reservatorio})`] = volPct
          if (usarNiveisMeta) {
            const faixa = nomeFaixaGrafico(d)
            const chave = `Vol.${faixa} (${r.reservatorio})`
            const racionamento = parseFloat(d['Racionamento (%)']) || 0
            p[chave] = volPct
            volSeriesMeta[chave] = {
              nome: `${faixa} (${r.reservatorio})`,
              cor: corFaixaGrafico(faixa, racionamento),
            }
            const anterior = prevByRes[r.reservatorio]
            if (anterior && anterior !== chave) p[anterior] = volPct
            prevByRes[r.reservatorio] = chave
          } else {
            p[`Vol.% (${r.reservatorio})`] = volPct
          }
        }
      })
      return p
    })
  }

  const mkDemData = (sel) => {
    const res = resSel(sel)
    return allD.map(data => { const p={data}; res.forEach(r=>{ const d=r.dados.find(x=>x.Data===data); if(d){p[`Sol.(${r.reservatorio})`]=parseFloat(d['Demanda Solicitada (m³/s)'])||0; p[`At.(${r.reservatorio})`]=parseFloat(d['Demanda Atendida (m³/s)'])||0} }); return p })
  }

  const mkRacData = (sel) => {
    const res = resSel(sel)
    return allD.map(data => { const p={data}; res.forEach(r=>{ const d=r.dados.find(x=>x.Data===data); if(d) p[r.reservatorio]=parseFloat(d['Racionamento (%)'])||0 }); return p })
  }

  const mkBalData = (sel) => {
    const res = resSel(sel)
    return allD.map(data => { const p={data}; res.forEach(r=>{ const d=r.dados.find(x=>x.Data===data); if(d){p[`Afluência(${r.reservatorio})`]=parseFloat(d['Afluências (hm³/mês)'])||0; p[`Evap.(${r.reservatorio})`]=parseFloat(d['Evaporação (hm³)'])||0; p[`Demanda Atendida(${r.reservatorio})`]=(parseFloat(d['Demanda Atendida (m³/s)'])||0)*fatorHm3Reg(d); p[`Vertimento(${r.reservatorio})`]=parseFloat(d['Vertimento (hm³)'])||0} }); return p })
  }

  const mkSerieVazoesData = (sel) => {
    const res = resSel(sel)
    return allD.map(data => { const p={data}; res.forEach(r=>{ const d=r.dados.find(x=>x.Data===data); if(d) p[r.reservatorio]=parseFloat(d['Vazão (m³/s)'])||0 }); return p })
  }

  const mkTrData = (sel) => {
    const res = resSel(sel)
    return allD.map(data => { const p={data}; res.forEach(r=>{ const d=r.dados.find(x=>x.Data===data); if(d){const ev=parseFloat(d['Transferência Enviada (m³/s)'])||0; if(ev>0)p[`Env.(${r.reservatorio})`]=ev} }); return p })
  }

  const volData = mkVolData(selVol)
  const demData = mkDemData(selDem)
  const racData = mkRacData(selRac)
  const serieVazoesData = mkSerieVazoesData(selBal)
  const trData  = mkTrData(selTr)
  const volZoom = useBoxZoom(volData)
  const demZoom = useBoxZoom(demData)
  const racZoom = useBoxZoom(racData)
  const serieVazoesZoom = useBoxZoom(serieVazoesData)
  const trZoom = useBoxZoom(trData)

  const keysFromAllRows = (data, predicate=()=>true) => [
    ...new Set(data.flatMap(row=>Object.keys(row).filter(k=>k!=='data'&&predicate(k))))
  ]
  const volKeys = keysFromAllRows(volData,k=>k.startsWith('Vol.'))
  const falhaKeys = keysFromAllRows(volData,k=>k.startsWith('Falha ('))
  const temRacionamento = volData.some(p => p.__rac > 0)
  // períodos contínuos com racionamento, calculados sobre o trecho visível (zoom)
  const periodosRac = []
  if (destacarRac) {
    let inicio = null
    volZoom.data.forEach((p, idx) => {
      const ativo = p.__rac > 0
      if (ativo && inicio === null) inicio = p.data
      const proximoAtivo = volZoom.data[idx + 1]?.__rac > 0
      if (ativo && !proximoAtivo) { periodosRac.push([inicio, p.data]); inicio = null }
    })
  }
  const racKeys = keysFromAllRows(racData)
  const serieKeys = keysFromAllRows(serieVazoesData)
  const trKeys = keysFromAllRows(trData)
  const hasTransf = modo==='Série' && trKeys.length>0
  const activeRes = (sel) => sel==='todos'?resultados:[resultados[sel]]

  return (
    <div className="sim-graficos">
      <div className="sim-graf-largo">
      <ChartCard title="Volume Armazenado (%)" subtitle={marcarFalhas && falhaKeys.length ? 'Pontos vermelhos: meses com falha de atendimento' : undefined}>
        <ResSel resultados={resultados} sel={selVol} onChange={setSelVol}/>
        <div style={{display:'flex',gap:14,flexWrap:'wrap',marginBottom:6,fontSize:10.5,color:'var(--text-mid)'}}>
          <label style={{display:'inline-flex',alignItems:'center',gap:5,cursor:'pointer'}}>
            <input type="checkbox" checked={marcarFalhas} onChange={e=>setMarcarFalhas(e.target.checked)}/> Marcar meses com falha
          </label>
          {temRacionamento&&(
            <label style={{display:'inline-flex',alignItems:'center',gap:5,cursor:'pointer'}}>
              <input type="checkbox" checked={destacarRac} onChange={e=>setDestacarRac(e.target.checked)}/> Destacar períodos com racionamento
            </label>
          )}
        </div>
        <ZoomReset zoom={volZoom}/>
        <div style={{ height:250 }}>
          <ResponsiveContainer>
            <ComposedChart data={volZoom.data} margin={{top:4,right:28,left:0,bottom:0}} {...volZoom.props}>
              <CartesianGrid strokeDasharray={"3 3"} stroke="var(--grade)"/>
              <XAxis dataKey="data" tickFormatter={tickFmt} interval="preserveStartEnd" minTickGap={36} tick={{fontSize:10,fill:'var(--text-light)'}}/>
              <YAxis yAxisId="vol" domain={[0,100]} tick={{fontSize:10,fill:'var(--blue)'}} label={{value:'%',angle:-90,position:'insideLeft',fill:'var(--blue)',fontSize:10}}/>
              <Tooltip content={<CTip/>}/><Legend wrapperStyle={{fontSize:10}}/>
              {usarNiveisMeta
                ? volKeys.map((k)=>{
                    const meta = volSeriesMeta[k] || { nome:k.replace(/^Vol\./, ''), cor:COLORS[0].stroke }
                    return <Line key={k} yAxisId="vol" type="linear" dataKey={k} name={meta.nome} stroke={meta.cor} strokeWidth={2.2} dot={false} connectNulls={false}/>
                  })
                : volKeys.map((k,i)=><Area key={k} yAxisId="vol" type="monotone" dataKey={k} stroke={COLORS[i%4].stroke} fill={COLORS[i%4].fill} fillOpacity={COLORS[i%4].fillOp} strokeWidth={2} dot={false}/>)}
              {periodosRac.map(([x1,x2],idx)=>(
                <ReferenceArea key={`rac${idx}`} yAxisId="vol" x1={x1} x2={x2} fill="var(--faixa-alerta)" fillOpacity={0.14} strokeOpacity={0} ifOverflow="hidden"/>
              ))}
              {marcarFalhas&&falhaKeys.map(k=>(
                <Line key={k} yAxisId="vol" dataKey={k} name={k} stroke="none" legendType="circle" isAnimationActive={false}
                  dot={{r:2.6,fill:'var(--red)',stroke:'var(--card)',strokeWidth:0.6}} activeDot={{r:4,fill:'var(--red)'}}/>
              ))}
              {volZoom.area}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </ChartCard>
      </div>

      {!soVolume && <>
      <ChartCard title="Demanda: Solicitada vs Atendida" subtitle="m³/s mensal">
        <ResSel resultados={resultados} sel={selDem} onChange={setSelDem}/>
        <ZoomReset zoom={demZoom}/>
        <div style={{ height:200 }}>
          <ResponsiveContainer>
            <LineChart data={demZoom.data} margin={{top:4,right:20,left:0,bottom:0}} {...demZoom.props}>
              <CartesianGrid strokeDasharray={"3 3"} stroke="var(--grade)"/>
              <XAxis dataKey="data" tickFormatter={tickFmt} interval="preserveStartEnd" minTickGap={36} tick={{fontSize:10,fill:'var(--text-light)'}}/>
              <YAxis tick={{fontSize:10,fill:'var(--text-light)'}} label={{value:'m³/s',angle:-90,position:'insideLeft',fill:'var(--text-light)',fontSize:10}}/>
              <Tooltip content={<CTip/>}/><Legend wrapperStyle={{fontSize:10}}/>
              {activeRes(selDem).map((r,i)=>{const gi=resultados.indexOf(r);return[
                <Line key={`a${gi}`} type="monotone" dataKey={`At.(${r.reservatorio})`}  stroke={COLORS[gi%4].stroke} strokeWidth={2} dot={false}/>,
                <Line key={`s${gi}`} type="monotone" dataKey={`Sol.(${r.reservatorio})`} stroke="var(--serie-2)" strokeWidth={1.8} strokeDasharray={"6 4"} dot={false}/>,
              ]})}
              {demZoom.area}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </ChartCard>

      {racKeys.length>0 && (
        <ChartCard title="Racionamento Mensal" subtitle="Níveis Meta — Racionamento aplicado (%)">
          <ResSel resultados={resultados} sel={selRac} onChange={setSelRac}/>
          <ZoomReset zoom={racZoom}/>
          <div style={{ height:180 }}>
            <ResponsiveContainer>
              <BarChart data={racZoom.data} margin={{top:4,right:20,left:0,bottom:0}} {...racZoom.props}>
                <CartesianGrid strokeDasharray={"3 3"} stroke="var(--grade)"/>
                <XAxis dataKey="data" tickFormatter={tickFmt} interval="preserveStartEnd" minTickGap={36} tick={{fontSize:10,fill:'var(--text-light)'}}/>
                <YAxis domain={[0,100]} tick={{fontSize:10,fill:'var(--text-light)'}} label={{value:'%',angle:-90,position:'insideLeft',fill:'var(--text-light)',fontSize:10}}/>
                <Tooltip content={<CTip/>}/><Legend wrapperStyle={{fontSize:10}}/>
                {racKeys.map((k,i)=><Bar key={k} dataKey={k} fill={COLORS[resultados.findIndex(r=>r.reservatorio===k)%4]?.stroke||COLORS[0].stroke} fillOpacity={0.75} radius={[3,3,0,0]}/>)}
                {racZoom.area}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      )}

      <ChartCard title="Série de Vazões Afluentes" subtitle="Vazão mensal afluente a cada reservatório (m³/s)">
        <ResSel resultados={resultados} sel={selBal} onChange={setSelBal}/>
        <ZoomReset zoom={serieVazoesZoom}/>
        <div style={{ height:185 }}>
          <ResponsiveContainer>
            <LineChart data={serieVazoesZoom.data} margin={{top:4,right:20,left:0,bottom:0}} {...serieVazoesZoom.props}>
              <CartesianGrid strokeDasharray={"3 3"} stroke="var(--grade)"/>
              <XAxis dataKey="data" tickFormatter={tickFmt} interval="preserveStartEnd" minTickGap={36} tick={{fontSize:10,fill:'var(--text-light)'}}/>
              <YAxis tick={{fontSize:10,fill:'var(--text-light)'}} label={{value:'m³/s',angle:-90,position:'insideLeft',fill:'var(--text-light)',fontSize:10}}/>
              <Tooltip content={<CTip/>}/><Legend wrapperStyle={{fontSize:10}}/>
              {serieKeys.map((k,i)=><Line key={k} type="monotone" dataKey={k} stroke={COLORS[i%4].stroke} strokeWidth={1.8} dot={false}/>)}
              {serieVazoesZoom.area}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </ChartCard>

      {hasTransf && (
        <ChartCard title="Transferências entre Reservatórios" subtitle="m³/s mensal">
          <ResSel resultados={resultados} sel={selTr} onChange={setSelTr}/>
          <ZoomReset zoom={trZoom}/>
          <div style={{ height:180 }}>
            <ResponsiveContainer>
              <BarChart data={trZoom.data} margin={{top:4,right:20,left:0,bottom:0}} {...trZoom.props}>
                <CartesianGrid strokeDasharray={"3 3"} stroke="var(--grade)"/>
                <XAxis dataKey="data" tickFormatter={tickFmt} interval="preserveStartEnd" minTickGap={36} tick={{fontSize:10,fill:'var(--text-light)'}}/>
                <YAxis tick={{fontSize:10,fill:'var(--text-light)'}} label={{value:'m³/s',angle:-90,position:'insideLeft',fill:'var(--text-light)',fontSize:10}}/>
                <Tooltip content={<CTip/>}/><Legend wrapperStyle={{fontSize:10}}/>
                {trKeys.map((k)=><Bar key={k} dataKey={k} fill="var(--serie-4)" fillOpacity={0.7} radius={[3,3,0,0]}/>)}
                {trZoom.area}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      )}
      </>}
    </div>
  )
}

function VazoesDetail({ resultados, modo }) {
  const [sel, setSel] = useState(0)
  const [page, setPage] = useState(0)
  const PAGE = 18

  if (!resultados?.length) return null

  const r = resultados[sel]
  const dados = r.dados
  const allD  = [...new Set(resultados.flatMap(x => x.dados.map(d => d.Data)))].sort()
  const iv    = Math.max(0, Math.floor(allD.length/12)-1)

  const serieData = allD.map(data => {
    const p = { data }
    resultados.forEach(res => {
      const d = res.dados.find(x => x.Data === data)
      if (d) {
        p[`Afluência (${res.reservatorio})`] = parseFloat(d['Afluências (hm³/mês)']) || 0
        p[`Demanda Atendida (${res.reservatorio})`] = (parseFloat(d['Demanda Atendida (m³/s)']) || 0) * fatorHm3Reg(d)
        p[`Evap. (${res.reservatorio})`] = parseFloat(d['Evaporação (hm³)']) || 0
      }
    })
    return p
  })

  const totalPg = Math.ceil(dados.length / PAGE)
  const pagDados = dados.slice(page * PAGE, (page+1)*PAGE)
  const balZoom = useBoxZoom(serieData)

  const VCOLS_ALL = [
    { key:'Data',                           label:'Mês/Ano',     mono:true  },
    { key:'Vazão (m³/s)',                   label:'Vazão (m³/s)',mono:true  },
    { key:'Afluências (hm³/mês)',           label:'Afluência (hm³)',mono:true},
    { key:'Evaporação (hm³)',               label:'Evap. (hm³)', mono:true  },
    { key:'Armazenamento Inicial',          label:'Vol. Ini.',   mono:true  },
    { key:'Armazenamento Final',            label:'Vol. Fin.',   mono:true  },
    { key:'Demanda Solicitada (m³/s)',      label:'Dem. Sol.',   mono:true  },
    { key:'Demanda Atendida (m³/s)',        label:'Dem. At.',    mono:true  },
    { key:'Retirada Total (m³/s)',          label:'Ret. Total',  mono:true  },
    { key:'Transferência Recebida (m³/s)',  label:'Tr. Rec.',    mono:true  },
    { key:'Transferência Enviada (m³/s)',   label:'Tr. Env.',    mono:true  },
    { key:'Racionamento (%)',               label:'Rac.(%)',     mono:true  },
    { key:'Vertimento (hm³)',               label:'Vertimento',  mono:true  },
    { key:'Falha',                          label:'Falha',       align:'center'},
    { key:'Modo Operação',                  label:'Modo',        align:'center'},
  ]

  const VCOLS = modo==='Série' ? VCOLS_ALL : VCOLS_ALL.filter(c=>!c.key.includes('Transferência'))

  function fv(val,key){
    if(val===null||val===undefined||val==='') return '—'
    if(key==='Falha'||key==='Modo Operação'||key==='Data') return val
    const n=parseFloat(val); return isNaN(n)?val:n.toFixed(3)
  }

  return (
    <div style={{ display:'flex', flexDirection:'column', gap:12 }}>
      {resultados.length>1 && (
        <div style={{ display:'flex', gap:5, flexWrap:'wrap' }}>
          {resultados.map((res,i)=>(
            <button key={i} onClick={()=>{setSel(i);setPage(0)}}
              style={{ padding:'5px 13px', borderRadius:20, border:`1.5px solid ${sel===i?'var(--orange)':'var(--border)'}`, background:sel===i?'var(--orange-pale)':'var(--card)', color:sel===i?'var(--orange-deep)':'var(--text-light)', fontSize:11.5, fontWeight:700, cursor:'pointer', transition:'all 0.15s' }}>
              {res.reservatorio}
            </button>
          ))}
        </div>
      )}

      <ChartCard title="Balanço Hídrico Mensal" subtitle="Afluência, evaporação e demanda atendida (hm³/mês)">
        <ZoomReset zoom={balZoom}/>
        <div style={{ height:220 }}>
          <ResponsiveContainer>
            <BarChart data={balZoom.data} margin={{top:4,right:20,left:0,bottom:0}} {...balZoom.props}>
              <CartesianGrid strokeDasharray={"3 3"} stroke="var(--grade)"/>
              <XAxis dataKey="data" tickFormatter={tickFmt} interval="preserveStartEnd" minTickGap={36} tick={{fontSize:10,fill:'var(--text-light)'}}/>
              <YAxis tick={{fontSize:10,fill:'var(--text-light)'}} label={{value:'hm³',angle:-90,position:'insideLeft',fill:'var(--text-light)',fontSize:10}}/>
              <Tooltip content={<CTip/>}/><Legend wrapperStyle={{fontSize:10}}/>
              {resultados.map((res,i)=>[
                <Bar key={`af${i}`} dataKey={`Afluência (${res.reservatorio})`} fill="var(--teal)" fillOpacity={0.65} radius={[3,3,0,0]}/>,
                <Bar key={`da${i}`} dataKey={`Demanda Atendida (${res.reservatorio})`} fill="var(--yellow)" fillOpacity={0.7} radius={[3,3,0,0]}/>,
                <Bar key={`ev${i}`} dataKey={`Evap. (${res.reservatorio})`} fill="var(--serie-2)" fillOpacity={0.65} radius={[3,3,0,0]}/>,
              ])}
              {balZoom.area}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </ChartCard>

      <Card style={{ overflow:'hidden' }}>
        <div style={{ padding:'11px 16px', borderBottom:'1.5px solid var(--border)', display:'flex', alignItems:'center', justifyContent:'space-between', background:'var(--bg)' }}>
          <div>
            <span style={{ fontSize:13, fontWeight:800, color:'var(--text)' }}>{r.reservatorio}</span>
            <span style={{ fontSize:10.5, color:'var(--text-light)', marginLeft:10 }}>{dados.length} registros mensais</span>
          </div>
        </div>
        <div style={{ overflowX:'auto' }}>
          <table style={{ width:'100%', borderCollapse:'collapse', fontSize:11 }}>
            <thead>
              <tr style={{ background:'var(--bg)' }}>
                {VCOLS.map(c=>(
                  <th key={c.key} style={{ padding:'7px 10px', textAlign:c.align||'right', fontSize:9.5, fontWeight:700, textTransform:'uppercase', letterSpacing:'0.05em', color:'var(--text-light)', borderBottom:'1.5px solid var(--border)', whiteSpace:'nowrap' }}>{c.label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {pagDados.map((d,ri)=>{
                const isFail = d['Falha']==='Sim'
                const hasRac = parseFloat(d['Racionamento (%)'])>0
                return (
                  <tr key={ri} className="sim-tr" style={{ background:isFail?'rgba(217,64,64,0.04)':'transparent' }}>
                    {VCOLS.map(c=>{
                      const val = fv(d[c.key],c.key)
                      let col='var(--text-mid)', fw=400
                      if(c.key==='Armazenamento Inicial'){col='var(--blue-light)';fw=600}
                      if(c.key==='Armazenamento Final'){col='var(--blue)';fw=700}
                      if(c.key==='Falha'){col=val==='Sim'?'var(--red)':'var(--teal)';fw=700}
                      if(c.key==='Racionamento (%)'&&hasRac){col='var(--yellow)';fw=600}
                      if(c.key==='Data'){col='var(--text)';fw=600}
                      if(c.key==='Vazão (m³/s)'){col='var(--blue-light)';fw=600}
                      return (
                        <td key={c.key} style={{ padding:'6px 10px', textAlign:c.align||'right', borderBottom:'1px solid var(--border-light)', fontFamily:c.mono?'Fira Code':'Fira Sans', color:col, fontWeight:fw, whiteSpace:'nowrap' }}>
                          {c.key==='Falha'
                            ? <span style={{ display:'inline-flex', padding:'1px 6px', borderRadius:20, background:val==='Sim'?'var(--red-pale)':'var(--teal-pale)', fontSize:10 }}>{val==='Sim'?'✗ Sim':'✓ Não'}</span>
                            : c.key==='Modo Operação'
                              ? <span style={{ display:'inline-flex', padding:'1px 6px', borderRadius:20, background:val==='Normal'?'var(--blue-pale)':val?.includes('FALHA')?'var(--red-pale)':'var(--yellow-pale)', color:val==='Normal'?'var(--blue)':val?.includes('FALHA')?'var(--red)':'var(--yellow)', fontSize:10, fontWeight:600 }}>{val}</span>
                              : val}
                        </td>
                      )
                    })}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        {totalPg>1 && (
          <div style={{ padding:'9px 16px', borderTop:'1.5px solid var(--border)', display:'flex', alignItems:'center', justifyContent:'space-between' }}>
            <span style={{ fontSize:10.5, color:'var(--text-light)' }}>Pág. {page+1}/{totalPg} · {dados.length} registros</span>
            <div style={{ display:'flex', gap:5 }}>
              <button onClick={()=>setPage(p=>Math.max(0,p-1))} disabled={page===0} className="sim-ghost" style={{ opacity:page===0?0.4:1 }}><ChevronLeft size={10}/> Ant.</button>
              <button onClick={()=>setPage(p=>Math.min(totalPg-1,p+1))} disabled={page>=totalPg-1} className="sim-ghost" style={{ opacity:page>=totalPg-1?0.4:1 }}>Próx. <ChevronRight size={10}/></button>
            </div>
          </div>
        )}
      </Card>
    </div>
  )
}

function GarantiaAnalise({ resultados, modo, vazaoConjunta, params }) {
  if (!resultados?.length) return null

  const nomeFaixaGarantia = valor => valor === 'Acima do Teto' ? 'Normal' : (valor || 'Normal')
  const ordemFaixaGarantia = valor => ({
    normal: 0,
    alerta: 1,
    seca: 2,
    'seca severa': 3,
  })[nomeFaixaGarantia(valor).trim().toLocaleLowerCase('pt-BR')] ?? 99

  const totalMeses = resultados[0].dados.length
  const dfs = resultados.map(r => r.dados)

  const vazoesSystem = new Array(totalMeses).fill(0)
  dfs.forEach(df => df.forEach((d,t) => { vazoesSystem[t] += parseFloat(d['Demanda Atendida (m³/s)'])||0 }))

  // Correção: para o cálculo de garantia, a falha acontece se QUALQUER
  // reservatório não atingiu sua meta individual ou conjunta
  const falhasGarantia = Array.from({length:totalMeses}, (_,t) =>
    resultados.some(r=>r.dados[t]?.['Falha']==='Sim')
  )

  const numFalhas  = falhasGarantia.filter(Boolean).length
  const garantiaSistema = ((totalMeses - numFalhas) / totalMeses * 100)

  const vazoesSemFalha  = vazoesSystem.filter((_,t) => !falhasGarantia[t])
  const vazaoMedia   = vazoesSemFalha.length ? vazoesSemFalha.reduce((a,b)=>a+b,0)/vazoesSemFalha.length : 0
  const vazaoMaxima  = vazoesSemFalha.length ? Math.max(...vazoesSemFalha) : 0
  const vazaoMinima  = vazoesSemFalha.length ? Math.min(...vazoesSemFalha) : 0
  const demNominal = (params||[]).reduce((s,p)=>s+(p?.demanda_nominal||0),0) + (modo==='Paralelo'?(vazaoConjunta||0):0)

  const grouped = {}
  vazoesSystem.forEach((v,t) => {
    if (!falhasGarantia[t]) {
      const k = parseFloat(v.toFixed(3))
      grouped[k] = (grouped[k]||0)+1
    }
  })
  const sortedKeys = Object.keys(grouped).map(Number).sort((a,b)=>b-a)
  let cumFreq = 0
  const resumo = sortedKeys.map(k => {
    const perm = grouped[k]
    const freq = (perm/totalMeses*100)
    cumFreq += freq
    const atendimento = demNominal > 0 ? Math.max(0, Math.min(100, (k / demNominal) * 100)) : 0
    return { vazao:k, perm, freq:freq.toFixed(2), garantia:cumFreq.toFixed(2), atendimento: atendimento.toFixed(2) }
  })

  if (numFalhas>0) resumo.push({ vazao:'FALHA', perm:numFalhas, freq:(numFalhas/totalMeses*100).toFixed(2), garantia:'-', atendimento:'0.00' })

  const curvData = sortedKeys.map((k,i) => ({
    vazao: k,
    garantia: parseFloat(resumo[i].garantia),
    permanencia: parseFloat(resumo[i].freq),
  }))

  const garantiaZoom = useBoxZoom(curvData, 'garantia')

  return (
    <div style={{ display:'flex', flexDirection:'column', gap:14 }}>
      <div style={{ display:'grid', gridTemplateColumns:'repeat(auto-fill,minmax(150px,1fr))', gap:10 }}>
        <MCard label="Garantia Sistema"  value={`${garantiaSistema.toFixed(2)}%`} sub="Meses sem falha / total" variant={garantiaSistema>=95?'success':garantiaSistema>=80?'yellow':'danger'} icon={Shield}/>
        <MCard label="Meses Simulados"   value={totalMeses}  sub={`${numFalhas} com falha`}     variant="info"    icon={TrendingDown}/>
        <MCard label="Dem. Nominal Total" value={`${demNominal.toFixed(3)}`} sub="m³/s"        variant="default" icon={BarChart3}/>
        <MCard label="Vazão Média"        value={vazaoMedia.toFixed(3)}  sub="m³/s" variant="default" icon={Waves}/>
        <MCard label="Vazão Máxima"       value={vazaoMaxima.toFixed(3)} sub="m³/s" variant="success" icon={Waves}/>
        <MCard label="Vazão Mínima"       value={vazaoMinima.toFixed(3)} sub="m³/s" variant={vazaoMinima>0?'info':'danger'} icon={Waves}/>
      </div>

      {curvData.length>1 && (
        <ChartCard title="Curva de Permanência e Garantia" subtitle="Garantia acumulada (%) × Vazão total do sistema (m³/s)">
          <ZoomReset zoom={garantiaZoom}/>
          <div style={{ height:230 }}>
            <ResponsiveContainer>
              <AreaChart data={garantiaZoom.data} margin={{top:4,right:20,left:0,bottom:0}} {...garantiaZoom.props}>
                <CartesianGrid strokeDasharray={"3 3"} stroke="var(--grade)"/>
                <XAxis dataKey="garantia" type="number" domain={[0,100]} tick={{fontSize:10,fill:'var(--text-light)'}} label={{value:'Garantia Acumulada (%)',position:'insideBottom',offset:-2,fill:'var(--text-light)',fontSize:10}}/>
                <YAxis tick={{fontSize:10,fill:'var(--blue)'}} label={{value:'Vazão (m³/s)',angle:-90,position:'insideLeft',fill:'var(--blue)',fontSize:10}}/>
                <Tooltip content={<CTip/>}/>
                <Area type="monotone" dataKey="vazao" name="Vazão (m³/s)" stroke="var(--serie-1)" fill="var(--serie-1)" fillOpacity={0.15} strokeWidth={2} dot={false}/>
                {garantiaZoom.area}
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      )}

      <ChartCard
        title="Análise de Vazões Totais do Sistema"
        subtitle="Permanência, frequência e garantia acumulada"
        action={<ExportTableImageButton targetId="garantia-tabela-sistema" filename="analise_vazoes_totais_sistema"/>}
      >
        <div style={{ overflowX:'auto' }}>
          <table id="garantia-tabela-sistema" style={{ width:'100%', borderCollapse:'collapse', fontSize:11.5 }}>
            <thead>
              <tr style={{ background:'var(--bg)' }}>
                {['Vazão Total Sistema (m³/s)','Atendimento (%)','Permanência (meses)','Frequência (%)','Garantia Acumulada (%)'].map(h=>(
                  <th key={h} style={{ padding:'7px 12px', textAlign:'right', fontSize:10, fontWeight:700, textTransform:'uppercase', letterSpacing:'0.05em', color:'var(--text-light)', borderBottom:'1.5px solid var(--border)', whiteSpace:'nowrap' }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {resumo.map((row,i)=>(
                <tr key={i} className="sim-tr" style={{ background:row.vazao==='FALHA'?'var(--red-pale)':i%2===0?'transparent':'rgba(203,213,225,0.15)' }}>
                  <td style={{ padding:'6px 12px', textAlign:'right', borderBottom:'1px solid var(--border-light)', fontFamily:'Fira Code', fontWeight:row.vazao==='FALHA'?700:400, color:row.vazao==='FALHA'?'var(--red)':'var(--text)' }}>{row.vazao==='FALHA'?'FALHA':parseFloat(row.vazao).toFixed(3)}</td>
                  <td style={{ padding:'6px 12px', textAlign:'right', borderBottom:'1px solid var(--border-light)', fontFamily:'Fira Code', color:row.vazao==='FALHA'?'var(--red)':'var(--teal)', fontWeight:600 }}>{row.vazao==='FALHA'?'0.00%':`${row.atendimento}%`}</td>
                  <td style={{ padding:'6px 12px', textAlign:'right', borderBottom:'1px solid var(--border-light)', fontFamily:'Fira Code' }}>{row.perm}</td>
                  <td style={{ padding:'6px 12px', textAlign:'right', borderBottom:'1px solid var(--border-light)', fontFamily:'Fira Code' }}>{row.freq}%</td>
                  <td style={{ padding:'6px 12px', textAlign:'right', borderBottom:'1px solid var(--border-light)', fontFamily:'Fira Code', color:row.garantia==='-'?'var(--text-light)':'var(--blue)', fontWeight:row.garantia==='-'?400:600 }}>{row.garantia === '-' ? '—' : `${row.garantia}%`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </ChartCard>

      <div style={{ fontSize:13, fontWeight:800, color:'var(--text)', marginTop:4, display:'flex', alignItems:'center', gap:8 }}>
        <Database size={14} color="var(--orange)"/>
        Detalhamento por Reservatório
      </div>

      {resultados.map((r, idx) => {
        const df    = r.dados
        const p     = params?.[idx]
        const demNom = p?.demanda_nominal || 0
        const demConj = modo==='Paralelo'&&idx===0 ? (vazaoConjunta||0) : 0
        const demTot = demNom + demConj

        const gruposVistos = new Set()
        const grupos = []
        df.forEach(d => {
          if (d['Falha'] === 'Sim') return
          const rac      = parseFloat(d['Racionamento (%)']) || 0
          const nome     = nomeFaixaGarantia(d['Modo Operação'])
          const chave    = `${nome}__${rac}`
          if (!gruposVistos.has(chave)) {
            gruposVistos.add(chave)
            grupos.push({ nome, rac, chave })
          }
        })

        grupos.sort((a,b) => ordemFaixaGarantia(a.nome) - ordemFaixaGarantia(b.nome) || a.rac - b.rac)

        let cumG = 0
        const tabelaRes = []

        grupos.forEach(({ nome, rac, chave }) => {
          const filtro = df.filter(d =>
            d['Falha'] === 'Não' &&
            (parseFloat(d['Racionamento (%)']) || 0) === rac &&
            nomeFaixaGarantia(d['Modo Operação']) === nome
          )
          if (!filtro.length) return
          const vazAlvo = demTot * (1 - rac / 100)
          const freq    = (filtro.length / totalMeses) * 100
          cumG += freq
          tabelaRes.push({ faixa:nome, rac:rac.toFixed(1), vazAlvo:vazAlvo.toFixed(3), count:filtro.length, freq:freq.toFixed(2), garantia:cumG.toFixed(2) })
        })

        const cntFalha = df.filter(d=>d['Falha']==='Sim').length
        if (cntFalha>0) tabelaRes.push({ faixa:'FALHA', rac:'FALHA', vazAlvo:'0.000', count:cntFalha, freq:(cntFalha/totalMeses*100).toFixed(2), garantia:'-' })

        return (
          <Card key={idx} style={{ overflow:'hidden' }}>
            <div style={{ padding:'11px 16px', background:'var(--bg)', borderBottom:'1.5px solid var(--border)', display:'flex', alignItems:'center', justifyContent:'space-between', flexWrap:'wrap', gap:6 }}>
              <div>
                <span style={{ fontSize:13, fontWeight:800, color:'var(--text)' }}>{r.reservatorio}</span>
                <span style={{ fontSize:11, color:'var(--text-light)', marginLeft:10 }}>Demanda Total: <strong style={{ fontFamily:'Fira Code' }}>{demTot.toFixed(3)} m³/s</strong></span>
              </div>
              <div style={{ display:'flex', alignItems:'center', gap:7, flexWrap:'wrap' }}>
                {demConj>0 && (
                  <span style={{ fontSize:10.5, background:'var(--blue-pale)', color:'var(--blue)', borderRadius:6, padding:'2px 9px', fontWeight:600 }}>
                    {demNom.toFixed(3)} (espec.) + {demConj.toFixed(3)} (conjunta) = {demTot.toFixed(3)} m³/s
                  </span>
                )}
                <ExportTableImageButton targetId={`garantia-tabela-res-${idx}`} filename={`garantia_${r.reservatorio}`}/>
              </div>
            </div>
            <div style={{ overflowX:'auto' }}>
              <table id={`garantia-tabela-res-${idx}`} style={{ width:'100%', borderCollapse:'collapse', fontSize:11.5 }}>
                <thead>
                  <tr style={{ background:'var(--bg)' }}>
                    {['Nível Meta','Racionamento (%)','Vazão Total (m³/s)','Meses Responsável','Frequência (%)','Garantia (%)'].map(h=>(
                      <th key={h} style={{ padding:'7px 12px', textAlign:'right', fontSize:10, fontWeight:700, textTransform:'uppercase', letterSpacing:'0.05em', color:'var(--text-light)', borderBottom:'1.5px solid var(--border)', whiteSpace:'nowrap' }}>
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {tabelaRes.map((row,i)=>(
                    <tr key={i} className="sim-tr" style={{ background:row.faixa.includes('FALHA')?'var(--red-pale)':i%2===0?'transparent':'rgba(203,213,225,0.15)' }}>
                      <td style={{ padding:'6px 12px', textAlign:'left', borderBottom:'1px solid var(--border-light)', fontWeight:600, color:row.faixa.includes('FALHA')?'var(--red)':'var(--text-mid)' }}>{row.faixa}</td>
                      <td style={{ padding:'6px 12px', textAlign:'right', borderBottom:'1px solid var(--border-light)', fontFamily:'Fira Code', color:row.rac==='FALHA'?'var(--red)':parseFloat(row.rac)>0?'var(--yellow)':'var(--teal)' }}>{row.rac==='FALHA'?'—':`${row.rac}%`}</td>
                      <td style={{ padding:'6px 12px', textAlign:'right', borderBottom:'1px solid var(--border-light)', fontFamily:'Fira Code' }}>{row.vazAlvo}</td>
                      <td style={{ padding:'6px 12px', textAlign:'right', borderBottom:'1px solid var(--border-light)', fontFamily:'Fira Code', fontWeight:600 }}>{row.count}</td>
                      <td style={{ padding:'6px 12px', textAlign:'right', borderBottom:'1px solid var(--border-light)', fontFamily:'Fira Code' }}>{row.freq}%</td>
                      <td style={{ padding:'6px 12px', textAlign:'right', borderBottom:'1px solid var(--border-light)', fontFamily:'Fira Code', color:row.garantia==='-'?'var(--text-light)':'var(--blue)', fontWeight:row.garantia==='-'?400:700 }}>{row.garantia==='-'?'—':`${row.garantia}%`}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        )
      })}
    </div>
  )
}

const RCOLS_BASE = [
  {key:'Data',label:'Data',align:'left'},{key:'Armazenamento Inicial',label:'Vol. Ini (hm³)',mono:true},{key:'Afluências (hm³/mês)',label:'Afluência (hm³)',mono:true},{key:'Evaporação (hm³)',label:'Evap. (hm³)',mono:true},{key:'Demanda Solicitada (m³/s)',label:'Dem. Sol.',mono:true},{key:'Demanda Atendida (m³/s)',label:'Dem. At.',mono:true},{key:'Retirada Total (m³/s)',label:'Ret. Total',mono:true},{key:'Transferência Recebida (m³/s)',label:'Tr. Rec.',mono:true},{key:'Transferência Enviada (m³/s)',label:'Tr. Env.',mono:true},{key:'Racionamento (%)',label:'Rac.(%)',mono:true},{key:'Vertimento (hm³)',label:'Vertimento',mono:true},{key:'Armazenamento Final',label:'Vol. Fin.',mono:true},{key:'Falha',label:'Falha',align:'center'},{key:'Modo Operação',label:'Modo',align:'center'},
]

function getRCols(modo) {
  if (modo === 'Série') return RCOLS_BASE
  return RCOLS_BASE.filter(c => !c.key.includes('Transferência'))
}

const PG=15

function fmtR(v,k){if(v===null||v===undefined||v==='')return'—';if(k==='Falha'||k==='Modo Operação'||k==='Data')return v;const n=parseFloat(v);return isNaN(n)?v:n.toFixed(2)}

function ResultsTable({ resultados, modo }) {
  const [sel,setSel]=useState(0)
  const [pg,setPg]=useState(0)
  if(!resultados?.length) return null
  const RCOLS = getRCols(modo)
  const r=resultados[sel]
  const totalPg=Math.ceil(r.dados.length/PG)
  const pagD=r.dados.slice(pg*PG,(pg+1)*PG)
  return (
    <div>
      {resultados.length>1&&(
        <div style={{display:'flex',gap:5,marginBottom:10,flexWrap:'wrap'}}>
          {resultados.map((x,i)=>(
            <button key={i} onClick={()=>{setSel(i);setPg(0)}} style={{padding:'5px 12px',borderRadius:20,border:`1.5px solid ${sel===i?'var(--orange)':'var(--border)'}`,background:sel===i?'var(--orange-pale)':'var(--card)',color:sel===i?'var(--orange-deep)':'var(--text-light)',fontSize:11.5,fontWeight:700,cursor:'pointer',transition:'all 0.15s'}}>{x.reservatorio}</button>
          ))}
        </div>
      )}
      <Card style={{overflow:'hidden'}}>
        <div style={{padding:'11px 16px',borderBottom:'1.5px solid var(--border)',display:'flex',alignItems:'center',justifyContent:'space-between',background:'var(--bg)'}}>
          <div><span style={{fontSize:13,fontWeight:800,color:'var(--text)'}}>{r.reservatorio}</span><span style={{fontSize:10.5,color:'var(--text-light)',marginLeft:10}}>{r.dados.length} registros</span></div>
        </div>
        <div style={{overflowX:'auto'}}>
          <table style={{width:'100%',borderCollapse:'collapse',fontSize:11}}>
            <thead><tr style={{background:'var(--bg)'}}>
              {RCOLS.map(c=><th key={c.key} style={{padding:'7px 10px',textAlign:c.align||'right',fontSize:9.5,fontWeight:700,textTransform:'uppercase',letterSpacing:'0.05em',color:'var(--text-light)',borderBottom:'1.5px solid var(--border)',whiteSpace:'nowrap'}}>{c.label}</th>)}
            </tr></thead>
            <tbody>
              {pagD.map((d,ri)=>{
                const fail=d['Falha']==='Sim',rac=parseFloat(d['Racionamento (%)'])>0
                return(
                  <tr key={ri} className="sim-tr" style={{background:fail?'rgba(217,64,64,0.04)':'transparent'}}>
                    {RCOLS.map(c=>{
                      const v=fmtR(d[c.key],c.key)
                      let col='var(--text-mid)',fw=400
                      if(c.key==='Armazenamento Inicial'){col='var(--blue-light)';fw=600}
                      if(c.key==='Armazenamento Final'){col='var(--blue)';fw=700}
                      if(c.key==='Falha'){col=v==='Sim'?'var(--red)':'var(--teal)';fw=700}
                      if(c.key==='Racionamento (%)'&&rac){col='var(--yellow)';fw=600}
                      if(c.key==='Data'){col='var(--text)';fw=600}
                      return(
                        <td key={c.key} style={{padding:'6px 10px',textAlign:c.align||'right',borderBottom:'1px solid var(--border-light)',fontFamily:c.mono?'Fira Code':'Fira Sans',color:col,fontWeight:fw,whiteSpace:'nowrap'}}>
                          {c.key==='Falha'?<span style={{display:'inline-flex',padding:'1px 6px',borderRadius:20,background:v==='Sim'?'var(--red-pale)':'var(--teal-pale)',fontSize:10}}>{v==='Sim'?'✗ Sim':'✓ Não'}</span>
                          :c.key==='Modo Operação'?<span style={{display:'inline-flex',padding:'1px 6px',borderRadius:20,background:v==='Normal'?'var(--blue-pale)':v?.includes('FALHA')?'var(--red-pale)':'var(--yellow-pale)',color:v==='Normal'?'var(--blue)':v?.includes('FALHA')?'var(--red)':'var(--yellow)',fontSize:10,fontWeight:600}}>{v}</span>
                          :v}
                        </td>
                      )
                    })}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        {totalPg>1&&(
          <div style={{padding:'9px 16px',borderTop:'1.5px solid var(--border)',display:'flex',alignItems:'center',justifyContent:'space-between'}}>
            <span style={{fontSize:10.5,color:'var(--text-light)'}}>Pág. {pg+1}/{totalPg}</span>
            <div style={{display:'flex',gap:5}}>
              <button onClick={()=>setPg(p=>Math.max(0,p-1))} disabled={pg===0} className="sim-ghost" style={{opacity:pg===0?0.4:1}}><ChevronLeft size={10}/> Ant.</button>
              <button onClick={()=>setPg(p=>Math.min(totalPg-1,p+1))} disabled={pg>=totalPg-1} className="sim-ghost" style={{opacity:pg>=totalPg-1?0.4:1}}>Próx. <ChevronRight size={10}/></button>
            </div>
          </div>
        )}
      </Card>
    </div>
  )
}

const PGPS_PERMANENCIAS = [
  {estado:'Normal',meta:90,color:'var(--teal)'},
  {estado:'Alerta',meta:5,color:'var(--yellow)'},
  {estado:'Seca',meta:3,color:'var(--faixa-seca)'},
  {estado:'Seca Severa',meta:2,color:'var(--red)'},
]

function PgpsValidation({ resultados }) {
  const controlador = resultados.find(r=>String(r.reservatorio).toLowerCase()==='fogareiro')
  const dados = controlador?.dados||[]
  if(!dados.length) return null
  const contagens = dados.reduce((acc,row)=>{
    const estado=row['Modo Operação']||'Normal'
    acc[estado]=(acc[estado]||0)+1
    return acc
  },{})

  return (
    <Card style={{padding:0,overflow:'hidden'}}>
      <div style={{padding:'13px 16px 10px',borderBottom:'1px solid var(--border-light)'}}>
        <div style={{fontSize:13.5,fontWeight:800,color:'var(--text)'}}>Validação do Cenário 1 (PGPS)</div>
        <div style={{fontSize:10.5,color:'var(--text-light)',marginTop:2}}>Permanência do hidrossistema definida pelo volume mensal do Fogareiro.</div>
      </div>
      <div style={{overflowX:'auto'}}>
        <table style={{width:'100%',borderCollapse:'collapse',fontSize:11.5}}>
          <thead><tr style={{background:'var(--bg)',color:'var(--text-light)'}}>
            {['Estado','Meta do plano','Obtida','Meses','Diferença'].map(h=><th key={h} style={{padding:'8px 12px',textAlign:h==='Estado'?'left':'right',fontWeight:700,borderBottom:'1px solid var(--border)'}}>{h}</th>)}
          </tr></thead>
          <tbody>{PGPS_PERMANENCIAS.map(item=>{
            const meses=contagens[item.estado]||0
            const obtida=meses/dados.length*100
            const diferenca=obtida-item.meta
            return <tr key={item.estado} style={{borderBottom:'1px solid var(--border-light)'}}>
              <td style={{padding:'8px 12px',fontWeight:700,color:item.color}}>{item.estado}</td>
              <td style={{padding:'8px 12px',textAlign:'right'}}>{item.meta.toFixed(1)}%</td>
              <td style={{padding:'8px 12px',textAlign:'right',fontWeight:700}}>{obtida.toFixed(2)}%</td>
              <td style={{padding:'8px 12px',textAlign:'right',fontFamily:'Fira Code, monospace'}}>{meses}</td>
              <td style={{padding:'8px 12px',textAlign:'right',color:Math.abs(diferenca)<=0.5?'var(--teal)':'var(--text-mid)'}}>{diferenca>=0?'+':''}{diferenca.toFixed(2)} p.p.</td>
            </tr>
          })}</tbody>
        </table>
      </div>
    </Card>
  )
}

const FAIXAS_COR = {
  'Acima do Teto':{bg:'var(--teal-pale)',t:'var(--teal)'},
  'Normal':{bg:'var(--blue-pale)',t:'var(--blue)'},
  'Atenção':{bg:'var(--yellow-pale)',t:'var(--yellow)'},
  'Alerta':{bg:'var(--orange-pale)',t:'var(--orange-deep)'},
  'Emergência':{bg:'var(--red-pale)',t:'var(--red)'},
}

// =============================================================================
// CORRIGIDO: PlanoSecasPanel agora recebe onFaixasChange e chama ao salvar sessão
// =============================================================================
function PlanoSecasPanel({ api, reservatorios, onFaixasChange, faixasSessao, onOpenOtimizador }) {
  const [faixas,setFaixas]=useState(null)
  const [faixasOriginal,setFaixasOriginal]=useState(null)
  const [loading,setLoading]=useState(false)
  const [msg,setMsg]=useState(null)

  const [selRes, setSelRes] = useState(0)
  const reservatorio = reservatorios?.[selRes] || null

  const resKey = useMemo(
    ()=>(reservatorios||[]).map(r=>r.cod).join(','),
    [reservatorios]
  )

  useEffect(()=>{
    setSelRes(0)
    setFaixas(null)
    setFaixasOriginal(null)
    setMsg(null)
  },[resKey])

  useEffect(()=>{
    if(!reservatorio?.cod) return
    setFaixas(null); setFaixasOriginal(null)
    setLoading(true); setMsg(null)
    api.fetchPlanoSecas(reservatorio.cod)
      .then(d=>{
        const faixasAtivas = faixasSessao?.[reservatorio.cod] || faixasSessao?.[reservatorio.nome]
        setFaixas(JSON.parse(JSON.stringify(faixasAtivas || d)))
        setFaixasOriginal(JSON.parse(JSON.stringify(d)))
        if (faixasAtivas) setMsg({type:'session',text:'Curvas carregadas na sessão para este reservatório.'})
      })
      .catch(e=>{
        setFaixas([]); setFaixasOriginal([])
        setMsg({type:'error',text:`Não foi possível carregar os níveis meta da base de dados: ${e.message}`})
      })
      .finally(()=>setLoading(false))
  },[reservatorio?.cod, reservatorio?.nome, faixasSessao])

  const set=(idx,f,v)=>setFaixas(p=>p.map((x,i)=>i===idx?{...x,[f]:v}:x))
  const add=()=>setFaixas(p=>[...(p||[]),{Faixa:'Novo Nível',Racionamento:0,...Object.fromEntries(MESES.map(m=>[m,100]))}])
  const del=(idx)=>setFaixas(p=>p.filter((_,i)=>i!==idx))

  const revert=()=>{
    if(!faixasOriginal) return
    setFaixas(JSON.parse(JSON.stringify(faixasOriginal)))
    // ao reverter, notifica o pai para remover as faixas customizadas desse reservatório
    onFaixasChange && onFaixasChange(reservatorio.cod, null)
    setMsg({type:'info',text:'Revertido para o estado salvo na base de dados.'})
  }

  // CORRIGIDO: saveSession agora propaga as faixas editadas para o componente pai
  const saveSession=()=>{
    // converte os valores de string para número antes de mandar pro pai
    const faixasNormalizadas = (faixas || []).map(f => ({
      ...f,
      Racionamento: parseFloat(f.Racionamento) || 0,
      ...Object.fromEntries(MESES.map(m => [m, parseFloat(f[m]) || 0]))
    }))
    onFaixasChange && onFaixasChange(reservatorio.cod, faixasNormalizadas)
    setMsg({type:'session',text:'Aplicado na sessão. As alterações serão usadas na próxima simulação.'})
  }

  const hasChanges = faixasOriginal !== null && JSON.stringify(faixas) !== JSON.stringify(faixasOriginal)
  const isSessionOnly = hasChanges

  if(!reservatorios?.length || !reservatorio?.cod) return (
    <Card style={{padding:'32px 24px',textAlign:'center'}}>
      <Shield size={28} color="var(--text-light)" style={{marginBottom:10,opacity:0.35}}/>
      <div style={{fontSize:12.5,color:'var(--text-light)'}}>Selecione um reservatório na aba <strong>Configuração</strong>.</div>
    </Card>
  )

  return (
    <div style={{display:'flex',flexDirection:'column',gap:12}}>
      <Card style={{padding:'14px 18px'}}>
        <div style={{display:'flex',alignItems:'center',justifyContent:'space-between',flexWrap:'wrap',gap:10}}>
          <div>
            <div style={{fontSize:13.5,fontWeight:800,color:'var(--text)',display:'flex',alignItems:'center',gap:8}}><Shield size={15} color="var(--orange)"/>Níveis Meta</div>
            {reservatorios?.length>1&&(
              <div style={{display:'flex',gap:4,flexWrap:'wrap',marginTop:6}}>
                {reservatorios.map((r,i)=>(
                  <button key={i} onClick={()=>setSelRes(i)}
                    style={{padding:'3px 10px',borderRadius:20,border:`1.5px solid ${selRes===i?'var(--orange)':'var(--border)'}`,background:selRes===i?'var(--orange-pale)':'none',color:selRes===i?'var(--orange-deep)':'var(--text-light)',fontSize:11,fontWeight:700,cursor:'pointer',transition:'all 0.15s'}}>
                    {r.nome||`Res. ${i+1}`}
                  </button>
                ))}
              </div>
            )}
            <div style={{fontSize:11,color:'var(--text-light)',marginTop:4}}>
              <strong>{reservatorio.nome}</strong> · Cod: <span style={{fontFamily:'Fira Code'}}>{reservatorio.cod}</span>
            </div>
          </div>

          <div style={{display:'flex',gap:6,flexWrap:'wrap',alignItems:'center'}}>
            {isSessionOnly && (
              <span style={{fontSize:10,background:'var(--yellow-pale)',color:'var(--yellow)',borderRadius:20,padding:'2px 8px',fontWeight:700,border:'1px solid var(--yellow)'}}>
                Não salvo na base
              </span>
            )}
            <button className="sim-ghost" onClick={add}><Plus size={11}/> Faixa</button>
            {hasChanges && (
              <button className="sim-ghost" onClick={revert}
                style={{borderColor:'var(--red)',color:'var(--red)'}}>
                <RefreshCw size={11}/> Reverter
              </button>
            )}
            {hasChanges && (
              <button className="sim-ghost" onClick={saveSession}
                style={{borderColor:'var(--teal)',color:'var(--teal)'}}>
                <Save size={11}/> Aplicar na Sessão
              </button>
            )}
          </div>
        </div>
      </Card>

      <div style={{display:'flex',gap:8,padding:'9px 13px',background:'var(--blue-pale)',borderRadius:'var(--radius-sm)',alignItems:'flex-start'}}>
        <Info size={13} color="var(--blue)" style={{flexShrink:0,marginTop:1}}/>
        <div style={{fontSize:11,color:'var(--blue)',lineHeight:1.6}}>Os valores <strong>JAN…DEZ</strong> são o limite máximo de volume (% da capacidade) que ativa o nível nesse mês. <strong>Racionamento</strong> = (%) de redução na demanda. Clique em <strong>Aplicar na Sessão</strong> para usar nas simulações. Para persistir permanentemente edite o arquivo <strong>banco_site.db</strong>.</div>
      </div>

      {faixas && faixas.length > 0 && <NiveisMeta faixas={faixas}/>}

      {loading?<Card style={{padding:'36px',textAlign:'center'}}><RefreshCw size={26} color="var(--orange)" className="sim-spin" style={{marginBottom:9}}/><div style={{fontSize:11.5,color:'var(--text-light)'}}>Carregando…</div></Card>
      :faixas&&faixas.length>0?(
        <Card style={{overflow:'hidden'}}>
          <div style={{overflowX:'auto'}}>
            <table style={{width:'100%',borderCollapse:'collapse',fontSize:11}}>
              <thead><tr style={{background:'var(--bg)'}}>
                <th style={{padding:'7px 10px',textAlign:'left',fontSize:9.5,fontWeight:700,textTransform:'uppercase',letterSpacing:'0.05em',color:'var(--text-light)',borderBottom:'1.5px solid var(--border)',whiteSpace:'nowrap'}}>Nível</th>
                <th style={{padding:'7px 8px',textAlign:'center',fontSize:9.5,fontWeight:700,textTransform:'uppercase',letterSpacing:'0.05em',color:'var(--text-light)',borderBottom:'1.5px solid var(--border)',whiteSpace:'nowrap'}}>Rac.(%)</th>
                {MESES.map(m=><th key={m} style={{padding:'7px 5px',textAlign:'center',fontSize:9.5,fontWeight:700,textTransform:'uppercase',letterSpacing:'0.05em',color:'var(--text-light)',borderBottom:'1.5px solid var(--border)',whiteSpace:'nowrap'}}>{m}</th>)}
                <th style={{padding:'7px 8px',borderBottom:'1.5px solid var(--border)'}}/>
              </tr></thead>
              <tbody>
                {faixas.map((f,i)=>{
                  const c=FAIXAS_COR[f.Faixa]||{bg:'var(--border-light)',t:'var(--text-mid)'}
                  return(
                    <tr key={i} style={{background:i%2===0?'transparent':'rgba(203,213,225,0.12)'}}>
                      <td style={{padding:'6px 8px',borderBottom:'1px solid var(--border-light)'}}>
                        <input className="sim-plano-inp" value={f.Faixa} onChange={e=>set(i,'Faixa',e.target.value)} style={{textAlign:'left',fontFamily:'Fira Sans',fontWeight:700,color:c.t,background:c.bg,borderRadius:5,padding:'3px 8px',width:'100%',border:'1.5px solid transparent'}} onFocus={e=>e.target.style.borderColor='var(--orange)'} onBlur={e=>e.target.style.borderColor='transparent'}/>
                      </td>
                      <td style={{padding:'6px 5px',borderBottom:'1px solid var(--border-light)'}}>
                        <input type="number" className="sim-plano-inp" min="0" max="100" step="1" value={f.Racionamento} onChange={e=>set(i,'Racionamento',e.target.value)}/>
                      </td>
                      {MESES.map(m=>(
                        <td key={m} style={{padding:'6px 3px',borderBottom:'1px solid var(--border-light)'}}>
                          <input type="number" className="sim-plano-inp" min="0" max="100" step="0.1" value={f[m]} onChange={e=>set(i,m,e.target.value)}/>
                        </td>
                      ))}
                      <td style={{padding:'6px 8px',borderBottom:'1px solid var(--border-light)',textAlign:'center'}}>
                        <button onClick={()=>del(i)} aria-label={`Remover faixa ${f.Faixa || i + 1}`} style={{background:'none',border:'none',cursor:'pointer',color:'var(--text-light)',padding:6,borderRadius:4,transition:'color 0.15s'}} onMouseEnter={e=>e.currentTarget.style.color='var(--red)'} onMouseLeave={e=>e.currentTarget.style.color='var(--text-light)'}><Trash2 size={13} aria-hidden="true"/></button>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Card>
      ):(
        <Card style={{padding:'28px',textAlign:'center'}}>
          <Shield size={24} color="var(--text-light)" style={{opacity:0.35,marginBottom:10}}/>
          <div style={{fontSize:12,color:'var(--text-light)',lineHeight:1.6,marginBottom:12}}>
            Este reservatório ainda não possui níveis meta no banco de dados.
          </div>
          <div style={{display:'flex',gap:8,justifyContent:'center',flexWrap:'wrap'}}>
            {onOpenOtimizador && (
              <button className="sim-ghost" onClick={onOpenOtimizador} style={{borderColor:'var(--orange)',color:'var(--orange-deep)'}}>
                <Activity size={12}/> Abrir Otimizador
              </button>
            )}
            <button className="sim-ghost" onClick={add}>
              <Plus size={11}/> Criar Faixa Manual
            </button>
          </div>
        </Card>
      )}

      {msg&&<div style={{marginTop:9,padding:'7px 11px',borderRadius:'var(--radius-xs)',
        background:msg.type==='success'?'var(--teal-pale)':msg.type==='info'?'var(--blue-pale)':msg.type==='session'?'var(--yellow-pale)':'var(--red-pale)',
        color:msg.type==='success'?'var(--teal)':msg.type==='info'?'var(--blue)':msg.type==='session'?'var(--yellow)':'var(--red)',
        fontSize:11.5,fontWeight:600,lineHeight:1.5}}>
        {msg.type==='success'?'✓':msg.type==='session'?'⚡':msg.type==='info'?'ℹ':'✗'} {msg.text}
      </div>}
    </div>
  )
}

function nivelColor(idx, total) {
  if (total <= 1) return 'var(--faixa-normal)'
  const t = idx / (total - 1)
  const stops = [
    [42,157,143],
    [212,160,23],
    [224,123,42],
    [217,64,64],
  ]
  const seg  = (stops.length - 1) * t
  const lo   = Math.floor(seg)
  const hi   = Math.min(lo + 1, stops.length - 1)
  const frac = seg - lo
  const r = Math.round(stops[lo][0] + (stops[hi][0]-stops[lo][0]) * frac)
  const g = Math.round(stops[lo][1] + (stops[hi][1]-stops[lo][1]) * frac)
  const b = Math.round(stops[lo][2] + (stops[hi][2]-stops[lo][2]) * frac)
  return `rgb(${r},${g},${b})`
}

function NiveisMeta({ faixas }) {
  const nomeFaixaNormal = faixas.find(f => f.NomeFaixaNormal)?.NomeFaixaNormal || 'Normal'
  const faixasOrdenadas = [...faixas].sort((a, b) => {
    const ma = MESES.reduce((s,m) => s+(parseFloat(a[m])||0), 0)
    const mb = MESES.reduce((s,m) => s+(parseFloat(b[m])||0), 0)
    return mb - ma
  })

  // A faixa Normal ocupa sempre o restante entre o maior limite e 100%.
  const faixasRestritas = faixasOrdenadas.filter(f => (
    f._tipoFaixa === 'restrita' || String(f.Faixa || '').trim().toLowerCase() !== 'normal'
  ))
  const n = faixasRestritas.length

  const cores = faixasRestritas.map((f, i) => {
    if (f._cor) return f._cor
    const nome = String(f.Faixa || '').toLowerCase()
    if (nome.includes('alerta') || nome.includes('atenção') || nome.includes('atencao')) return 'var(--faixa-alerta)'
    if (nome.includes('severa') || nome.includes('emergência') || nome.includes('emergencia') || nome.includes('crítico') || nome.includes('critico')) return 'var(--faixa-severa)'
    if (nome.includes('seca')) return 'var(--faixa-seca)'
    return nivelColor(i, n)
  })

  const bandasGrafico = [
    ...faixasRestritas.map((faixa, i) => ({
      faixa,
      chave: `faixa_${i + 1}`,
      nome: faixa.Faixa || `Faixa ${i + 1}`,
      cor: cores[i],
    })).reverse(),
    { chave: 'faixa_0', nome: nomeFaixaNormal, cor: 'var(--faixa-normal)' },
  ]

  const data = MESES.map(mes => {
    const linha = { mes }
    let limiteAnterior = 0
    bandasGrafico.slice(0, -1).forEach(banda => {
      const limite = parseFloat(banda.faixa[mes]) || 0
      linha[banda.chave] = Math.max(0, limite - limiteAnterior)
      limiteAnterior = limite
    })
    linha.faixa_0 = Math.max(0, 100 - limiteAnterior)
    return linha
  })
  const metaZoom = useBoxZoom(data, 'mes')

  const Tip = ({ active, payload, label }) => {
    if (!active || !payload?.length) return null
    return (
      <div style={{ background:'var(--card)', border:'1.5px solid var(--border)', borderRadius:10, padding:'9px 13px', boxShadow:'var(--shadow)', fontSize:11 }}>
        <div style={{ fontWeight:700, marginBottom:6, color:'var(--text)' }}>{label}</div>
        {faixasRestritas.map((f, i) => (
          <div key={i} style={{ display:'flex', gap:7, alignItems:'center', marginBottom:2 }}>
            <div style={{ width:7, height:7, borderRadius:'50%', background:cores[i] }}/>
            <span style={{ color:'var(--text-mid)' }}>{f.Faixa}:</span>
            <span style={{ fontWeight:600, fontFamily:'Fira Code', color:'var(--text)' }}>≤ {parseFloat(f[label])||0}%</span>
          </div>
        ))}
      </div>
    )
  }

  return (
    <Card className="sim-fade" style={{ padding:'16px 18px' }}>
      <div style={{ marginBottom:14 }}>
        <div style={{ fontSize:13, fontWeight:800, color:'var(--text)' }}>Limites de Ativação por Mês</div>
        <div style={{ fontSize:11, color:'var(--text-light)', marginTop:2 }}>
          Bandas de volume: verde = zona segura · vermelho = nível crítico ativo
        </div>
      </div>
      <ZoomReset zoom={metaZoom}/>
      <div style={{ height:260 }}>
        <ResponsiveContainer>
          <AreaChart data={metaZoom.data} margin={{top:4,right:20,left:0,bottom:4}} {...metaZoom.props}>
            <CartesianGrid strokeDasharray={"3 3"} stroke="var(--grade)"/>
            <XAxis dataKey="mes" tick={{fontSize:10,fill:'var(--text-light)'}}/>
            <YAxis domain={[0,100]} tick={{fontSize:10,fill:'var(--text-light)'}}
              label={{value:'% Cap.',angle:-90,position:'insideLeft',fill:'var(--text-light)',fontSize:10}}/>
            <Tooltip content={<Tip/>}/>
            {bandasGrafico.map(banda => (
              <Area key={banda.chave} type="linear" dataKey={banda.chave} stackId="meta" name={banda.nome} stroke={banda.cor} fill={banda.cor} fillOpacity={banda.chave === 'faixa_0' ? 0.45 : 0.52} dot={false} activeDot={false}/>
            ))}
            {metaZoom.area}
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div style={{ display:'flex', gap:8, flexWrap:'wrap', marginTop:12 }}>
        {faixasRestritas.map((f, i) => {
          const cor = cores[i]
          const rac = parseFloat(f.Racionamento) || 0
          const racTexto = Number.isInteger(rac) ? String(rac) : rac.toFixed(2)
          return (
            <span key={i} style={{ display:'inline-flex', alignItems:'center', gap:6, fontSize:10.5, borderRadius:20, padding:'3px 11px', fontWeight:600, background:`${cor}22`, color:cor, border:`1.5px solid ${cor}66` }}>
              <span style={{ width:8, height:8, borderRadius:'50%', background:cor, display:'inline-block', flexShrink:0 }}/>
              {f.Faixa}{rac > 0 ? ` — ${racTexto}% de Racionamento` : ' — Sem Racionamento'}
            </span>
          )
        })}
        <span style={{ display:'inline-flex', alignItems:'center', gap:6, fontSize:10.5, borderRadius:20, padding:'3px 11px', fontWeight:600, background:'#e8e0d422', color:'var(--text-light)', border:'1.5px solid #e8e0d466' }}>
          <span style={{ width:8, height:8, borderRadius:'50%', background:'#a3b1bf', display:'inline-block', flexShrink:0 }}/>
          {nomeFaixaNormal} — Sem restrição
        </span>
      </div>
    </Card>
  )
}

function ResSearch({ resList, value, onChange }) {
  const [query, setQuery] = useState(value || '')
  const [open,  setOpen]  = useState(false)
  const [ativo, setAtivo] = useState(-1)
  const ref = React.useRef(null)
  const listaId = React.useId()

  useEffect(() => { setQuery(value || '') }, [value])

  useEffect(() => {
    const handler = e => { if (ref.current && !ref.current.contains(e.target)) setOpen(false) }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [])

  const filtered = resList.filter(r =>
    r.CORPO.toLowerCase().includes(query.toLowerCase())
  ).slice(0, 50)

  const select = (nome) => {
    setQuery(nome)
    setOpen(false)
    onChange(nome)
  }

  const onKeyDown = e => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault()
      if (!open) { setOpen(true); return }
      const passo = e.key === 'ArrowDown' ? 1 : -1
      setAtivo(i => Math.max(0, Math.min(filtered.length - 1, i + passo)))
    } else if (e.key === 'Enter' && open && filtered[ativo]) {
      e.preventDefault()
      select(filtered[ativo].CORPO)
    } else if (e.key === 'Escape') {
      setOpen(false)
    }
  }

  return (
    <div ref={ref} style={{position:'relative'}}>
      <input
        value={query}
        onChange={e=>{ setQuery(e.target.value); setOpen(true); setAtivo(-1); if(!e.target.value) onChange('') }}
        onFocus={()=>setOpen(true)}
        onKeyDown={onKeyDown}
        placeholder="Digite para buscar…"
        aria-label="Buscar reservatório"
        role="combobox" aria-expanded={open && filtered.length > 0} aria-autocomplete="list"
        aria-controls={listaId}
        aria-activedescendant={open && filtered[ativo] ? `${listaId}-${ativo}` : undefined}
        style={{width:'100%',padding:'7px 10px',border:'1.5px solid var(--border)',borderRadius:'var(--radius-xs)',background:'var(--card)',color:'var(--text)',fontSize:12.5,outline:'none',transition:'border-color 0.15s'}}
        onMouseEnter={e=>e.target.style.borderColor='var(--orange)'}
        onMouseLeave={e=>{ if(document.activeElement!==e.target) e.target.style.borderColor='var(--border)' }}
        onFocusCapture={e=>e.target.style.borderColor='var(--orange)'}
        onBlurCapture={e=>e.target.style.borderColor='var(--border)'}
      />
      {open && filtered.length > 0 && (
        <div id={listaId} role="listbox" aria-label="Reservatórios encontrados" style={{position:'absolute',top:'100%',left:0,right:0,background:'var(--card)',border:'1.5px solid var(--border)',borderRadius:'var(--radius-xs)',boxShadow:'var(--shadow)',zIndex:999,maxHeight:200,overflowY:'auto',marginTop:2}}>
          {filtered.map((r,i)=>(
            <div key={r.COD} id={`${listaId}-${i}`} role="option" aria-selected={i===ativo}
              onMouseDown={()=>select(r.CORPO)}
              style={{padding:'7px 11px',fontSize:12,cursor:'pointer',borderBottom:'1px solid var(--border-light)',transition:'background 0.1s',background:i===ativo?'var(--orange-pale)':'var(--card)'}}
              onMouseEnter={()=>setAtivo(i)}>
              <span style={{fontWeight:600,color:'var(--text)'}}>{r.CORPO}</span>
              <span style={{fontSize:10,color:'var(--text-light)',marginLeft:8,fontFamily:'"Fira Sans", sans-serif'}}>{r.COD}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function ResCard({ res, index, resList, estacoesEvap = [], onChange, onRemove, modoLocked, modo, cenarioHidrossistema, erros = {} }) {
  const [open,setOpen]=useState(true)
  const isPgpsFq = cenarioHidrossistema==='pgps_fogareiro_quixeramobim_cenario_1'
  const showGatilho = modo !== 'Individual' && (isPgpsFq ? String(res.cod)==='16' : index===0)
  const isPersonalizado = Array.isArray(res.serie_personalizada) && res.serie_personalizada.length > 0
  return (
    <div style={{background:'var(--bg)',border:'1.5px solid var(--border)',borderRadius:'var(--radius-sm)',marginBottom:6,overflow:'hidden'}}>
      <div role="button" tabIndex={0} aria-expanded={open} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setOpen(!open)}}} style={{display:'flex',alignItems:'center',justifyContent:'space-between',padding:'8px 10px',cursor:'pointer',borderBottom:open?'1.5px solid var(--border-light)':'none'}} onClick={()=>setOpen(!open)}>
        <div style={{display:'flex',alignItems:'center',gap:7,minWidth:0}}>
          <div style={{width:19,height:19,borderRadius:'50%',background:'var(--orange-pale)',border:'1.5px solid var(--orange-light)',display:'flex',alignItems:'center',justifyContent:'center',fontSize:9,fontWeight:800,color:'var(--orange-deep)',flexShrink:0}}>{index+1}</div>
          <span style={{fontSize:12,fontWeight:700,color:'var(--orange-deep)',overflow:'hidden',textOverflow:'ellipsis',whiteSpace:'nowrap'}}>{res.nome||`Reservatório ${index+1}`}</span>
          {isPersonalizado&&<span style={{fontSize:9,fontWeight:700,padding:'1px 6px',borderRadius:10,background:'var(--teal-pale)',color:'var(--teal)',flexShrink:0}}>Próprio</span>}
        </div>
        <div style={{display:'flex',alignItems:'center',gap:4}}>
          {(index>0||isPersonalizado)&&<button aria-label={`Remover ${res.nome||`reservatório ${index+1}`}`} title="Remover reservatório" onClick={e=>{e.stopPropagation();onRemove(index)}} style={{background:'none',border:'none',cursor:'pointer',color:'var(--text-light)',padding:3,borderRadius:4}} onMouseEnter={e=>e.currentTarget.style.color='var(--red)'} onMouseLeave={e=>e.currentTarget.style.color='var(--text-light)'}><Trash2 size={11}/></button>}
          <ChevronDown size={12} color="var(--text-light)" style={{transform:open?'rotate(180deg)':'none',transition:'transform 0.2s'}}/>
        </div>
      </div>
      {open&&(
        <div style={{padding:'10px 10px 12px'}}>
          {isPersonalizado ? (
            <div style={{marginBottom:8,display:'flex',flexDirection:'column',gap:6}}>
              <div>
                <div style={{fontSize:10,color:'var(--text-light)',marginBottom:3,fontWeight:600}}>Nome do reservatório próprio</div>
                <FC type="text" value={res.nome} onChange={e=>onChange(index,{nome:e.target.value})}/>
              </div>
              <div style={{display:'grid',gridTemplateColumns:'1fr 1fr',gap:6}}>
                <div>
                  <div style={{fontSize:10,color:'var(--text-light)',marginBottom:3,fontWeight:600}}>Capacidade (hm³)</div>
                  <FC type="number" min="0.01" step="0.5" value={res.capacidade||10} onChange={e=>{const cap=Math.max(0.01,parseFloat(e.target.value)||0.01);onChange(index,{capacidade:cap,vol_inicial:cap*(res.volPct??50)/100})}}/>
                </div>
                <div>
                  <div style={{fontSize:10,color:'var(--text-light)',marginBottom:3,fontWeight:600}}>Evaporação</div>
                  <FC as="select" value={res.est_evap||''} disabled={Boolean(res.evaporacao_personalizada_mm)} onChange={e=>onChange(index,{est_evap:e.target.value})} style={{fontSize:11}}>
                    <option value="">{res.evaporacao_personalizada_mm?'Da planilha':'Sem evaporação'}</option>
                    {estacoesEvap.map(es=><option key={es.cod} value={es.cod}>{es.municipio}</option>)}
                  </FC>
                </div>
              </div>
              <div style={{fontSize:9.5,color:'var(--teal)',fontWeight:600}}>
                Série importada: {res.serie_personalizada.length} meses{res.cav_personalizada?` · CAV própria (${res.cav_personalizada.length} pts)`:' · área nula (sem CAV)'}
              </div>
            </div>
          ) : (
            <div style={{marginBottom:8}}>
              <div style={{fontSize:10,color:'var(--text-light)',marginBottom:3,fontWeight:600}}>Reservatório</div>
              <ResSearch resList={resList} value={res.nome} onChange={val=>{
                const s=resList.find(r=>r.CORPO===val)
                onChange(index,{nome:val,cod:s?.COD||'',capacidade:getCapacidadeHm3(s),est_evap:s?.['Est. Evap.']||'',volPct:50,vol_inicial:getCapacidadeHm3(s)*0.5})
              }}/>
              {res.capacidade>0&&<div style={{fontSize:9.5,color:'var(--text-light)',marginTop:2,fontFamily:'"Fira Sans", sans-serif'}}>Cap: {res.capacidade.toFixed(2)} hm³ · COD: {res.cod}</div>}
              <ErroCampo>{erros.nome}</ErroCampo>
            </div>
          )}
          <div style={{display:'grid',gridTemplateColumns:showGatilho?'1fr 1fr':'1fr 1fr',gap:6}}>
            <div>
              <div style={{fontSize:10,color:'var(--text-light)',marginBottom:3,fontWeight:600}}>Vol. Inicial (%)</div>
              <FC type="number" min="0" max="100" step="1" aria-label={`Volume inicial de ${res.nome||'reservatório'} (%)`} invalid={Boolean(erros.volPct)} value={res.volPct??50} onChange={e=>{const p=parseFloat(e.target.value);const v=Number.isFinite(p)?p:0;onChange(index,{volPct:v,vol_inicial:(res.capacidade*Math.max(0,Math.min(100,v)))/100})}}/>
              <ErroCampo>{erros.volPct}</ErroCampo>
              {res.capacidade>0&&<div style={{fontSize:9,color:'var(--text-light)',marginTop:2,fontFamily:'"Fira Sans", sans-serif'}}>= {((res.capacidade*(res.volPct??50))/100).toFixed(2)} hm³</div>}
            </div>
            <div>
              <div style={{fontSize:10,color:'var(--text-light)',marginBottom:3,fontWeight:600}}>Demanda (L/s)</div>
              <FC type="number" min="0" step="10" aria-label={`Demanda de ${res.nome||'reservatório'} (L/s)`} invalid={Boolean(erros.demanda)} value={m3sToLps(res.demanda1 ?? res.demanda ?? 0)} onChange={e=>{
                const bruto = parseFloat(e.target.value)
                const demanda1 = Number.isFinite(bruto) ? bruto / 1000 : 0
                onChange(index,{demanda1,demanda:demanda1})
              }}/>
              <ErroCampo>{erros.demanda}</ErroCampo>
            </div>
            {showGatilho&&(
              <div>
                <div style={{fontSize:10,color:'var(--text-light)',marginBottom:3,fontWeight:600}}>Gatilho Transf. (%)</div>
                <FC type="number" min="0" max="100" step="1" aria-label="Gatilho de transferência (% da capacidade)" invalid={Boolean(erros.gatilho)} value={isPgpsFq?30:res.gatilho} disabled={isPgpsFq} onChange={e=>{const g=parseFloat(e.target.value);onChange(index,{gatilho:Number.isFinite(g)?g:0})}}/>
                <ErroCampo>{erros.gatilho}</ErroCampo>
              </div>
            )}
          </div>
          <details style={{marginTop:8,borderTop:'1px dashed var(--border)',paddingTop:6}}>
            <summary style={{fontSize:10,fontWeight:700,color:'var(--text-light)',cursor:'pointer',userSelect:'none'}}>
              Fonte complementar {(res.fonteComplementarLps||0)>0 ? `(${res.fonteComplementarLps} L/s)` : '(opcional)'}
            </summary>
            <div style={{display:'grid',gridTemplateColumns:'1fr 1fr',gap:6,marginTop:6}}>
              <div>
                <div style={{fontSize:9.5,color:'var(--text-light)',marginBottom:2,fontWeight:600}}>Vazão auxiliar (L/s)</div>
                <FC type="number" min="0" step="5" value={res.fonteComplementarLps??0} onChange={e=>{const v=Math.max(0,parseFloat(e.target.value)||0);onChange(index,{fonteComplementarLps:v})}}/>
              </div>
              <div>
                <div style={{fontSize:9.5,color:'var(--text-light)',marginBottom:2,fontWeight:600}}>Ativação</div>
                <FC as="select" value={res.fonteComplementarModo||'falha'} onChange={e=>onChange(index,{fonteComplementarModo:e.target.value})} style={{fontSize:11}}>
                  <option value="falha">Cobrir déficit</option>
                  <option value="racionamento">Em racionamento</option>
                  <option value="sempre">Contínua</option>
                </FC>
              </div>
            </div>
            <div style={{marginTop:8}}>
              <div style={{fontSize:9.5,color:'var(--text-light)',marginBottom:2,fontWeight:600}}>Volume mínimo operacional (%)</div>
              <FC type="number" min="0" max="100" step="1" aria-label={`Volume mínimo operacional de ${res.nome||'reservatório'} (%)`} invalid={Boolean(erros.volumeMinimo)} value={res.volumeMinimoPct??0} onChange={e=>{const v=parseFloat(e.target.value);onChange(index,{volumeMinimoPct:Number.isFinite(v)?Math.max(0,Math.min(100,v)):0})}}/>
              <ErroCampo>{erros.volumeMinimo}</ErroCampo>
              {res.capacidade>0&&<div style={{fontSize:9,color:'var(--text-light)',marginTop:2}}>= {((res.capacidade*(parseFloat(res.volumeMinimoPct)||0))/100).toFixed(2)} hm³ (impede retiradas abaixo deste limite)</div>}
            </div>
          </details>
        </div>
      )}
    </div>
  )
}

// -----------------------------------------------------------------------------
// Indicadores de desempenho (Hashimoto et al., 1982) calculados pela API
// -----------------------------------------------------------------------------
const fmtNum = (v, casas = 1) => (v === null || v === undefined || Number.isNaN(Number(v))) ? '—' : Number(v).toLocaleString('pt-BR', { minimumFractionDigits: casas, maximumFractionDigits: casas })

const LINHAS_INDICADORES = [
  { grupo: 'regra', chave: 'confiabilidade_percent', rotulo: 'Confiabilidade — regra (%)', casas: 1, dica: 'Fração dos meses com demanda autorizada atendida.' },
  { grupo: 'regra', chave: 'resiliencia_percent', rotulo: 'Resiliência — regra (%)', casas: 1, dica: 'Probabilidade de sair da falha na regra no mês seguinte (100% por convenção quando não há falha).' },
  { grupo: 'regra', chave: 'vulnerabilidade_percent', rotulo: 'Vulnerabilidade — regra (%)', casas: 1, dica: 'Média, entre eventos de falha na regra, do maior déficit não planejado relativo.' },
  { grupo: 'regra', chave: 'meses_falha', rotulo: 'Meses com falha na regra', casas: 0 },
  { grupo: 'regra', chave: 'eventos_falha', rotulo: 'Eventos de falha na regra', casas: 0 },
  { grupo: 'regra', chave: 'duracao_maxima_falha_meses', rotulo: 'Maior evento na regra (meses)', casas: 0 },
  { grupo: 'regra', chave: 'atendimento_autorizada_percent', fallback: 'atendimento_demanda_aplicada_percent', rotulo: 'Atendimento da demanda autorizada (%)', casas: 2 },
  { grupo: 'servico', chave: 'atendimento_nominal_percent', fallback: 'atendimento_demanda_solicitada_percent', rotulo: 'Atendimento da demanda nominal (%)', casas: 2 },
  { grupo: 'servico', chave: 'meses_racionamento_planejado', fallback: 'meses_racionamento', rotulo: 'Meses com racionamento planejado', casas: 0 },
  { grupo: 'servico', chave: 'deficit_planejado_hm3', rotulo: 'Déficit planejado (D − A) (hm³)', casas: 2 },
  { grupo: 'servico', chave: 'deficit_nao_planejado_hm3', fallback: 'deficit_acumulado_hm3', rotulo: 'Déficit não planejado (A − R) (hm³)', casas: 2 },
  { grupo: 'servico', chave: 'deficit_total_hm3', rotulo: 'Déficit total (D − R) (hm³)', casas: 2 },
  { grupo: 'servico', chave: 'fonte_complementar_total_hm3', rotulo: 'Fonte complementar utilizada (hm³)', casas: 2 },
]

const valorIndicador = (ind, l) => ind?.[l.chave] ?? (l.fallback ? ind?.[l.fallback] : undefined)

const formatarColapso = (ind) => {
  const c = ind?.colapso_operacional
  if (!c?.definido) return 'Não definido'
  return `${fmtNum(c.meses_colapso, 0)} m (${fmtNum(c.episodios_colapso, 0)} ep., máx. ${fmtNum(c.maior_duracao_colapso_meses, 0)} m)`
}

function linhasSistema(sistema) {
  if (!sistema) return []
  const linhas = []
  if (sistema.modo !== 'individual') {
    const aval = sistema.meses_avaliaveis_sistema ?? sistema.meses
    linhas.push(['Meses com falha em ao menos 1 unidade', `${fmtNum(sistema.meses_falha_qualquer_unidade, 0)} / ${fmtNum(aval, 0)}`])
    if (sistema.garantia_qualquer_unidade_percent !== undefined) {
      linhas.push(['Garantia (nenhuma unidade em falha)', `${fmtNum(sistema.garantia_qualquer_unidade_percent, 2)}%`])
    }
    linhas.push(['Meses com falha simultânea (unidades c/ demanda)', `${fmtNum(sistema.meses_falha_simultanea, 0)} / ${fmtNum(aval, 0)}`])
  }
  if (sistema.modo === 'paralelo') {
    linhas.push(['Meses com falha na demanda conjunta (ponto de atendimento)', fmtNum(sistema.meses_falha_demanda_conjunta, 0)])
    linhas.push(['Atendimento da demanda conjunta (%)', fmtNum(sistema.atendimento_demanda_conjunta_percent, 2)])
    linhas.push(['Mudanças de unidade responsável', fmtNum(sistema.mudancas_de_responsavel, 0)])
  }
  if (sistema.modo === 'serie') {
    linhas.push(['Meses com transferência', fmtNum(sistema.meses_com_transferencia, 0)])
    linhas.push(['Acionamentos da transferência', fmtNum(sistema.acionamentos_transferencia, 0)])
    linhas.push(['Volume transferido (hm³)', fmtNum(sistema.volume_transferido_hm3, 2)])
  }
  return linhas
}

function IndicadoresDesempenho({ resultados, sistema }) {
  if (!resultados?.length || !resultados[0].indicadores) return null
  const cel = { padding:'6px 10px', borderBottom:'1px solid var(--border-light)', textAlign:'right', fontFamily:'Fira Code', fontSize:11.5 }
  const secCel = { padding:'7px 10px', background:'var(--bg)', borderBottom:'1px solid var(--border)', textAlign:'left', fontFamily:'Fira Sans', fontSize:10, fontWeight:800, color:'var(--text-light)', textTransform:'uppercase', letterSpacing:'0.05em' }
  const sis = linhasSistema(sistema)
  const temConvencao = resultados.some(r => r.indicadores?.resiliencia_por_convencao)
  const linhasRegra = LINHAS_INDICADORES.filter(l => l.grupo === 'regra')
  const linhasServico = LINHAS_INDICADORES.filter(l => l.grupo === 'servico')
  const cols = resultados.length + 1
  return (
    <Card className="sim-fade" style={{ padding:'16px 20px' }}>
      <div style={{ fontSize:13, fontWeight:800, color:'var(--text)', marginBottom:4, display:'flex', alignItems:'center', gap:8 }}>
        <Shield size={15} color="var(--orange)"/> Indicadores de Desempenho
      </div>
      <div style={{ fontSize:10.5, color:'var(--text-light)', marginBottom:10 }}>Perspectivas separadas: cumprimento da regra (demanda autorizada), serviço nominal (demanda agregada) e colapso operacional (Hashimoto, Stedinger e Loucks, 1982).</div>
      <div style={{ overflowX:'auto' }}>
        <table style={{ width:'100%', borderCollapse:'collapse', fontSize:11.5 }}>
          <thead>
            <tr>
              <th scope="col" style={{ ...cel, textAlign:'left', fontFamily:'Fira Sans', color:'var(--text-light)', fontSize:10.5 }}>Indicador</th>
              {resultados.map((r,i)=><th scope="col" key={i} style={{ ...cel, fontFamily:'Fira Sans', color:COLORS[i%4].stroke, fontSize:10.5 }}>{r.reservatorio}</th>)}
            </tr>
          </thead>
          <tbody>
            <tr><td colSpan={cols} style={secCel}>Cumprimento da regra (demanda autorizada A)</td></tr>
            {linhasRegra.map(l=>(
              <tr key={l.chave} className="sim-tr">
                <th scope="row" title={l.dica} style={{ ...cel, textAlign:'left', fontFamily:'Fira Sans', fontWeight:600, color:'var(--text-mid)' }}>{l.rotulo}</th>
                {resultados.map((r,i)=><td key={i} style={cel}>{fmtNum(valorIndicador(r.indicadores, l), l.casas)}</td>)}
              </tr>
            ))}
            <tr><td colSpan={cols} style={secCel}>Serviço nominal e déficits (demanda nominal agregada D)</td></tr>
            {linhasServico.map(l=>(
              <tr key={l.chave} className="sim-tr">
                <th scope="row" title={l.dica} style={{ ...cel, textAlign:'left', fontFamily:'Fira Sans', fontWeight:600, color:'var(--text-mid)' }}>{l.rotulo}</th>
                {resultados.map((r,i)=><td key={i} style={cel}>{fmtNum(valorIndicador(r.indicadores, l), l.casas)}</td>)}
              </tr>
            ))}
            <tr className="sim-tr">
              <th scope="row" title="Limiar configurável sobre a demanda nominal agregada." style={{ ...cel, textAlign:'left', fontFamily:'Fira Sans', fontWeight:600, color:'var(--text-mid)' }}>Colapso operacional (demanda agregada)</th>
              {resultados.map((r,i)=><td key={i} style={{ ...cel, fontFamily:'Fira Sans', fontSize:11 }}>{formatarColapso(r.indicadores)}</td>)}
            </tr>
          </tbody>
        </table>
      </div>
      {temConvencao && (
        <div style={{ fontSize:10, color:'var(--text-light)', marginTop:8, lineHeight:1.4 }}>
          Nota: resiliência de 100% em períodos sem falha decorre de convenção adotada e não representa recuperação observada.
        </div>
      )}
      {sis.length>0&&(
        <div style={{ display:'grid', gridTemplateColumns:'repeat(auto-fill,minmax(200px,1fr))', gap:8, marginTop:12 }}>
          {sis.map(([rotulo, valor])=>(
            <div key={rotulo} style={{ background:'var(--bg)', border:'1.5px solid var(--border)', borderRadius:'var(--radius-sm)', padding:'9px 12px' }}>
              <div style={{ fontSize:9.5, fontWeight:700, color:'var(--text-light)', textTransform:'uppercase', letterSpacing:'0.05em' }}>{rotulo}</div>
              <div style={{ fontSize:16, fontWeight:800, color:'var(--text)', fontFamily:'Fira Code', marginTop:3 }}>{valor}</div>
            </div>
          ))}
        </div>
      )}
    </Card>
  )
}

// -----------------------------------------------------------------------------
// Comparação de cenários: cenário fixado (A) × simulação atual (B)
// -----------------------------------------------------------------------------
function descreverCenario(meta) {
  if (!meta) return ''
  const partes = [meta.modo]
  partes.push(meta.usarNiveisMeta ? 'com níveis meta' : 'sem níveis meta')
  if (meta.cenarioHidrologicoNome) partes.push(meta.cenarioHidrologicoNome)
  if (meta.periodo) partes.push(meta.periodo)
  if (meta.demandas) partes.push(`demandas ${meta.demandas}`)
  return partes.join(' · ')
}

function ComparacaoCenarios({ cenarioA, resultados, simMeta }) {
  const nomesA = cenarioA.resultados.map(r => r.reservatorio)
  const comuns = resultados.map(r => r.reservatorio).filter(n => nomesA.includes(n))
  const [sel, setSel] = useState(comuns[0] || null)
  if (!comuns.length) {
    return (
      <Card style={{ padding:'18px 20px', fontSize:12, color:'var(--text-mid)' }}>
        Os dois cenários não têm reservatórios em comum. Simule os mesmos reservatórios para comparar.
      </Card>
    )
  }
  const nomeSel = comuns.includes(sel) ? sel : comuns[0]
  const rA = cenarioA.resultados.find(r => r.reservatorio === nomeSel)
  const rB = resultados.find(r => r.reservatorio === nomeSel)
  const capA = cenarioA.simMeta?.params?.[cenarioA.resultados.indexOf(rA)]?.capacidade || 1
  const capB = simMeta?.params?.[resultados.indexOf(rB)]?.capacidade || 1
  const porData = new Map()
  rA.dados.forEach(d => porData.set(d.Data, { data: d.Data, 'Cenário A': +((parseFloat(d['Armazenamento Final'])||0) / capA * 100).toFixed(1) }))
  rB.dados.forEach(d => {
    const p = porData.get(d.Data) || { data: d.Data }
    p['Cenário B (atual)'] = +((parseFloat(d['Armazenamento Final'])||0) / capB * 100).toFixed(1)
    porData.set(d.Data, p)
  })
  const serie = [...porData.values()].sort((a,b)=>a.data.localeCompare(b.data))
  const iv = Math.max(0, Math.floor(serie.length/12)-1)

  const volMin = (r, cap) => Math.min(...r.dados.map(d => parseFloat(d['Armazenamento Final'])||0)) / cap * 100
  const soma = (r, chave) => r.dados.reduce((acc, d) => acc + (parseFloat(d[chave])||0), 0)
  const linhas = [
    ...LINHAS_INDICADORES.map(l => ({
      rotulo: l.rotulo,
      a: valorIndicador(rA.indicadores, l),
      b: valorIndicador(rB.indicadores, l),
      casas: l.casas,
      melhorMaior: !['vulnerabilidade_percent','meses_falha','eventos_falha','duracao_maxima_falha_meses','deficit_planejado_hm3','deficit_nao_planejado_hm3','deficit_total_hm3','meses_racionamento_planejado'].includes(l.chave),
    })),
    { rotulo: 'Volume mínimo (% cap.)', a: volMin(rA, capA), b: volMin(rB, capB), casas: 1, melhorMaior: true },
    { rotulo: 'Vertimento total (hm³)', a: soma(rA, 'Vertimento (hm³)'), b: soma(rB, 'Vertimento (hm³)'), casas: 1 },
    { rotulo: 'Evaporação total (hm³)', a: soma(rA, 'Evaporação (hm³)'), b: soma(rB, 'Evaporação (hm³)'), casas: 1 },
  ]
  const cel = { padding:'6px 10px', borderBottom:'1px solid var(--border-light)', textAlign:'right', fontFamily:'Fira Code', fontSize:11.5 }
  const corDif = (l) => {
    const d = (Number(l.b) || 0) - (Number(l.a) || 0)
    if (Math.abs(d) < 1e-9 || l.melhorMaior === undefined) return 'var(--text-mid)'
    return (d > 0) === l.melhorMaior ? 'var(--teal)' : 'var(--red)'
  }
  const sisA = linhasSistema(cenarioA.simMeta?.indicadoresSistema)
  const sisB = linhasSistema(simMeta?.indicadoresSistema)

  return (
    <div style={{ display:'flex', flexDirection:'column', gap:12 }}>
      <Card className="sim-fade" style={{ padding:'16px 20px' }}>
        <div style={{ fontSize:13, fontWeight:800, color:'var(--text)', marginBottom:8, display:'flex', alignItems:'center', gap:8 }}>
          <ArrowLeftRight size={15} color="var(--orange)"/> Comparação de Cenários
        </div>
        <div style={{ display:'grid', gridTemplateColumns:'repeat(auto-fit,minmax(240px,1fr))', gap:8, marginBottom:12 }}>
          <div style={{ background:'var(--blue-pale)', borderRadius:'var(--radius-sm)', padding:'8px 12px', fontSize:11, color:'var(--text-mid)' }}>
            <strong style={{ color:'var(--blue)' }}>Cenário A (fixado)</strong><br/>{descreverCenario(cenarioA.simMeta)}
          </div>
          <div style={{ background:'var(--orange-pale)', borderRadius:'var(--radius-sm)', padding:'8px 12px', fontSize:11, color:'var(--text-mid)' }}>
            <strong style={{ color:'var(--orange-deep)' }}>Cenário B (atual)</strong><br/>{descreverCenario(simMeta)}
          </div>
        </div>
        {comuns.length>1&&(
          <div style={{ display:'flex', gap:4, flexWrap:'wrap', marginBottom:10 }}>
            {comuns.map(n=>(
              <button key={n} className={`sim-tab ${n===nomeSel?'on':'off'}`} onClick={()=>setSel(n)}>{n}</button>
            ))}
          </div>
        )}
        <div style={{ overflowX:'auto' }}>
          <table style={{ width:'100%', borderCollapse:'collapse', fontSize:11.5 }}>
            <thead>
              <tr>
                <th scope="col" style={{ ...cel, textAlign:'left', fontFamily:'Fira Sans', color:'var(--text-light)', fontSize:10.5 }}>{nomeSel}</th>
                <th scope="col" style={{ ...cel, fontFamily:'Fira Sans', color:'var(--blue)', fontSize:10.5 }}>Cenário A</th>
                <th scope="col" style={{ ...cel, fontFamily:'Fira Sans', color:'var(--orange-deep)', fontSize:10.5 }}>Cenário B</th>
                <th scope="col" style={{ ...cel, fontFamily:'Fira Sans', color:'var(--text-light)', fontSize:10.5 }}>Diferença (B − A)</th>
              </tr>
            </thead>
            <tbody>
              {linhas.map(l=>(
                <tr key={l.rotulo} className="sim-tr">
                  <th scope="row" style={{ ...cel, textAlign:'left', fontFamily:'Fira Sans', fontWeight:600, color:'var(--text-mid)' }}>{l.rotulo}</th>
                  <td style={cel}>{fmtNum(l.a, l.casas)}</td>
                  <td style={cel}>{fmtNum(l.b, l.casas)}</td>
                  <td style={{ ...cel, color:corDif(l), fontWeight:700 }}>{(Number(l.b)||0)-(Number(l.a)||0) > 0 ? '+' : ''}{fmtNum((Number(l.b)||0)-(Number(l.a)||0), l.casas)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {(sisA.length>0||sisB.length>0)&&(
          <div style={{ display:'grid', gridTemplateColumns:'repeat(auto-fit,minmax(240px,1fr))', gap:8, marginTop:12, fontSize:11 }}>
            {[['Sistema – cenário A', sisA, 'var(--blue)'], ['Sistema – cenário B', sisB, 'var(--orange-deep)']].map(([titulo, itens, cor])=>(
              <div key={titulo} style={{ border:'1.5px solid var(--border)', borderRadius:'var(--radius-sm)', padding:'8px 12px' }}>
                <div style={{ fontWeight:800, color:cor, marginBottom:4 }}>{titulo}</div>
                {itens.length ? itens.map(([r,v])=><div key={r} style={{ display:'flex', justifyContent:'space-between', gap:8, color:'var(--text-mid)' }}><span>{r}</span><strong style={{ fontFamily:'Fira Code' }}>{v}</strong></div>) : <span style={{ color:'var(--text-light)' }}>Modo individual.</span>}
              </div>
            ))}
          </div>
        )}
      </Card>
      <ChartCard title={`Volume armazenado – ${nomeSel}`} subtitle="% da capacidade nos dois cenários">
        <div style={{ height:250 }}>
          <ResponsiveContainer>
            <LineChart data={serie} margin={{top:4,right:20,left:0,bottom:0}}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--grade)"/>
              <XAxis dataKey="data" tickFormatter={tickFmt} interval="preserveStartEnd" minTickGap={36} tick={{fontSize:10,fill:'var(--text-light)'}}/>
              <YAxis domain={[0,100]} tick={{fontSize:10,fill:'var(--text-light)'}}/>
              <Tooltip content={<CTip/>}/><Legend wrapperStyle={{fontSize:10}}/>
              <Line type="monotone" dataKey="Cenário A" stroke="var(--serie-1)" strokeWidth={1.8} dot={false}/>
              <Line type="monotone" dataKey="Cenário B (atual)" stroke="var(--serie-2)" strokeWidth={1.8} dot={false}/>
            </LineChart>
          </ResponsiveContainer>
        </div>
      </ChartCard>
    </div>
  )
}

const ITEM_VAZIO = {nome:'',cod:'',capacidade:0,est_evap:'',volPct:50,vol_inicial:0,demanda1:0.5,demanda:0.5,gatilho:30,volumeMinimoPct:0,fonteComplementarLps:0,fonteComplementarModo:'falha'}
const TIPO_ARQUIVO_CONFIG = 'ssd-reservatorios-configuracao'

function ConfigPanel({ resList, presets, estacoesEvap = [], onImportPersonalizado, onSimulate, loading, onResChange, onReset, onPresetApply, appliedCurvas, acudeInicial, obterExtrasConfig, onAbrirConfig }) {
  const [items,setItems]=useState([{nome:'',cod:'',capacidade:0,est_evap:'',volPct:50,vol_inicial:0,demanda1:0,demanda:0,gatilho:10,volumeMinimoPct:0,fonteComplementarLps:0,fonteComplementarModo:'falha'}])
  const [modo,setModo]=useState('Individual')
  const [modoLocked,setModoLocked]=useState(false)
  const [vazaoConj,setVazaoConj]=useState(0)
  const [atendimentoTransferencia,setAtendimentoTransferencia]=useState(100)
  const [divisaoParcialParalelo,setDivisaoParcialParalelo]=useState(false)
  const [usarVazaoIncremental,setUsarVazaoIncremental]=useState(false)
  const [propagarVertimentoSerie,setPropagarVertimentoSerie]=useState(false)
  const [calendarioMeses,setCalendarioMeses]=useState('padrao_30')
  const [limiteColapso,setLimiteColapso]=useState('')
  const [cenarioHidrologico,setCenarioHidrologico]=useState('historico')
  const [fatorAfluencia,setFatorAfluencia]=useState(100)
  const [secaAnoIni,setSecaAnoIni]=useState(2012)
  const [secaAnoFim,setSecaAnoFim]=useState(2017)
  const [semente,setSemente]=useState(1)
  const [mesIni,setMesIni]=useState('JAN'),[anoIni,setAnoIni]=useState(1911)
  const [mesFim,setMesFim]=useState('DEZ'),[anoFim,setAnoFim]=useState(2017)
  const [presetSel,setPresetSel]=useState('')
  const [cenarioHidrossistema,setCenarioHidrossistema]=useState(null)
  const [tentouEnviar,setTentouEnviar]=useState(false)
  const [avisoArquivo,setAvisoArquivo]=useState(null)

  useEffect(() => {
    if (!appliedCurvas || !resList.length) return
    if (appliedCurvas.multi && appliedCurvas.reservatorios?.length) {
      const novos = appliedCurvas.reservatorios.map(r => {
        const f = resList.find(x => String(x.COD) === String(r.cod) || x.CORPO === r.nome)
        const capacidade = getCapacidadeHm3(f) || Number(r.capacidade_hm3 || 0)
        const volPct = Number(r.vol_inicial_percent ?? 50)
        const demanda1 = Math.max(0, Number(r.demanda_m3s || 0))
        return {
          ...ITEM_VAZIO,
          nome: f?.CORPO || r.nome,
          cod: f?.COD || r.cod || r.nome,
          capacidade,
          est_evap: f?.['Est. Evap.'] || r.est_evap || '',
          volPct,
          vol_inicial: capacidade * volPct / 100,
          demanda1,
          demanda: demanda1,
          gatilho: Number(r.gatilho_percent ?? 0),
        }
      })
      setPresetSel('')
      setCenarioHidrossistema(null)
      setModo(appliedCurvas.modo || 'Série')
      setModoLocked(false)
      setVazaoConj(m3sToLps(appliedCurvas.vazao_conjunta ?? 0))
      setAtendimentoTransferencia(appliedCurvas.atendimento_transferencia ?? 100)
      setDivisaoParcialParalelo(Boolean(appliedCurvas.divisao_parcial_paralelo))
      if (appliedCurvas.periodo) {
        setMesIni(appliedCurvas.periodo.mes_inicial || 'JAN')
        setAnoIni(appliedCurvas.periodo.ano_inicial ?? 1911)
        setMesFim(appliedCurvas.periodo.mes_final || 'DEZ')
        setAnoFim(appliedCurvas.periodo.ano_final ?? 2021)
      }
      setItems(novos)
      onResChange && onResChange(novos)
      onReset && onReset({ keepCurvas: true })
      return
    }
    if (!appliedCurvas.reservatorio) return
    const f = resList.find(r => r.CORPO === appliedCurvas.reservatorio || String(r.COD) === String(appliedCurvas.reservatorio))
    const demanda1 = Math.max(0, Number(appliedCurvas.scenario?.durb || 0) + Number(appliedCurvas.scenario?.dsupl || 0))
    const item = {
      nome: f?.CORPO || appliedCurvas.reservatorio,
      cod: f?.COD || appliedCurvas.reservatorio,
      capacidade: getCapacidadeHm3(f),
      est_evap: f?.['Est. Evap.'] || '',
      volPct: 50,
      vol_inicial: getCapacidadeHm3(f) * 0.5,
      demanda1,
      demanda: demanda1,
      gatilho: 10,
    }
    setPresetSel('')
    setCenarioHidrossistema(null)
    setModo('Individual')
    setModoLocked(false)
    setItems([item])
    onResChange&&onResChange([item])
    onReset&&onReset({ keepCurvas: true })
  }, [appliedCurvas?.id, resList])

  // reservatório escolhido no mapa da tela inicial
  useEffect(() => {
    if (!acudeInicial?.cod || !resList.length) return
    const f = resList.find(r => String(r.COD) === String(acudeInicial.cod)) || resList.find(r => r.CORPO === acudeInicial.nome)
    if (!f) return
    const capacidade = getCapacidadeHm3(f)
    const item = { nome: f.CORPO, cod: f.COD, capacidade, est_evap: f['Est. Evap.'] || '', volPct: 50, vol_inicial: capacidade * 0.5, demanda1: 0, demanda: 0, gatilho: 10 }
    setPresetSel('')
    setCenarioHidrossistema(null)
    setModo('Individual')
    setModoLocked(false)
    setItems([item])
    onResChange&&onResChange([item])
  }, [acudeInicial?.id, resList])

  const validacao = useMemo(() => validarConfiguracao({
    items, modo, mesIni, anoIni, mesFim, anoFim, cenarioHidrologico, fatorAfluencia, secaAnoIni, secaAnoFim, limiteColapso,
  }), [items, modo, mesIni, anoIni, mesFim, anoFim, cenarioHidrologico, fatorAfluencia, secaAnoIni, secaAnoFim, limiteColapso])
  // os erros só aparecem depois da primeira tentativa de envio ou quando o campo já foi preenchido
  const eg = validacao.geral

  const atualizarItems=n=>{setItems(n);onResChange&&onResChange(n)}
  const change=(idx,patch)=>atualizarItems(items.map((it,i)=>i===idx?{...it,...patch}:it))

  const applyPreset=(nome)=>{
    const p=presets.find(x=>x.nome===nome)
    if(!p) return
    setModo(p.modo); setModoLocked(true)
    const ni=p.reservatorios.map(cod=>{
      const f=resList.find(r=>r.COD===cod||r.CORPO===cod)
      const defaults=p.defaults?.[String(cod)]||{}
      const capacidade=getCapacidadeHm3(f)
      const volPct=defaults.vol_inicial_percent??50
      const demanda1=lpsToM3s(defaults.demanda_lps??0)
      return {nome:f?.CORPO||cod,cod:f?.COD||cod,capacidade,est_evap:f?.['Est. Evap.']||'',volPct,vol_inicial:capacidade*volPct/100,demanda1,demanda:demanda1,gatilho:defaults.gatilho_percent??10}
    })
    setCenarioHidrossistema(p.cenario_hidrossistema||null)
    setVazaoConj(p.vazao_transferencia_lps??0)
    setAtendimentoTransferencia(p.atendimento_transferencia_percent??100)
    if(p.periodo){
      setMesIni(p.periodo.mes_inicial);setAnoIni(p.periodo.ano_inicial)
      setMesFim(p.periodo.mes_final);setAnoFim(p.periodo.ano_final)
    }
    setItems(ni)
    onResChange&&onResChange(ni)
    onReset&&onReset()
    onPresetApply&&onPresetApply(p)
  }

  const clearPreset=()=>{
    setPresetSel('')
    setCenarioHidrossistema(null)
    setVazaoConj(0)
    setAtendimentoTransferencia(100)
    setModoLocked(false)
    const empty = [{...ITEM_VAZIO}]
    setItems(empty)
    onResChange&&onResChange(empty)
    onReset&&onReset()
  }

  const submit=()=>{
    setTentouEnviar(true)
    if (validacao.temErro) return
    onSimulate({
      reservatorios:items.map(it=>({
        nome:String(it.nome||''),
        cod:String(it.cod||''),
        capacidade:parseFloat(it.capacidade)||0,
        est_evap:String(it.est_evap??''),
        vol_inicial:parseFloat(it.vol_inicial)||0,
        demanda:parseFloat(it.demanda1 ?? it.demanda)||0,
        demanda1:parseFloat(it.demanda1 ?? it.demanda)||0,
        gatilho:parseFloat(it.gatilho)||0,
        volume_minimo_percent:Math.max(0,Math.min(100,parseFloat(it.volumeMinimoPct)||0)),
        volume_minimo_hm3:((parseFloat(it.capacidade)||0)*Math.max(0,Math.min(100,parseFloat(it.volumeMinimoPct)||0)))/100,
        fonte_complementar:lpsToM3s(it.fonteComplementarLps||0),
        fonte_complementar_modo:String(it.fonteComplementarModo||'falha'),
        ...(it.serie_personalizada ? {
          serie_personalizada: it.serie_personalizada,
          cav_personalizada: it.cav_personalizada || null,
          evaporacao_personalizada_mm: it.evaporacao_personalizada_mm || null,
        } : {}),
      })),
      modo:String(modo),vazao_conjunta:modo==='Individual'?0:lpsToM3s(vazaoConj),
      atendimento_transferencia:modo==='Série'?Math.max(0,Math.min(100,parseFloat(atendimentoTransferencia)||0)):100,
      divisao_parcial_paralelo:modo==='Paralelo'?Boolean(divisaoParcialParalelo):false,
      usar_vazao_incremental:modo!=='Individual'?Boolean(usarVazaoIncremental):false,
      propagar_vertimento_serie:modo==='Série'?Boolean(propagarVertimentoSerie):false,
      calendario_meses:String(calendarioMeses||'padrao_30'),
      limite_colapso_deficit_percent:(limiteColapso===''||limiteColapso===null||limiteColapso===undefined)?null:parseFloat(limiteColapso),
      cenario_hidrologico:String(cenarioHidrologico),
      fator_afluencia_percent:parseFloat(fatorAfluencia)||0,
      seca_ano_inicial:cenarioHidrologico==='seca_repetida'?parseInt(secaAnoIni):null,
      seca_ano_final:cenarioHidrologico==='seca_repetida'?parseInt(secaAnoFim):null,
      semente:parseInt(semente)||1,
      cenario_hidrossistema:cenarioHidrossistema,
      mes_inicial:String(mesIni),ano_inicial:parseInt(anoIni),
      mes_final:String(mesFim),ano_final:parseInt(anoFim),
    })
  }

  // ---- salvar e abrir configuração (arquivo JSON) ----
  const salvarConfiguracao=()=>{
    const config = {
      tipo: TIPO_ARQUIVO_CONFIG, versao: 1, salvo_em: new Date().toISOString(),
      items, modo, modoLocked, presetSel, cenarioHidrossistema, vazaoConj, atendimentoTransferencia, divisaoParcialParalelo,
      usarVazaoIncremental, propagarVertimentoSerie, calendarioMeses, limiteColapso,
      cenarioHidrologico, fatorAfluencia, secaAnoIni, secaAnoFim, semente, mesIni, anoIni, mesFim, anoFim,
      ...(obterExtrasConfig ? obterExtrasConfig() : {}),
    }
    const nome = String(items[0]?.nome || 'simulacao').normalize('NFD').replace(/[̀-ͯ]/g,'').replace(/[^\w-]+/g,'_')
    const blob = new Blob([JSON.stringify(config, null, 2)], { type: 'application/json' })
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: `configuracao_${nome}.json` })
    document.body.appendChild(a); a.click(); a.remove()
    setAvisoArquivo({ tipo:'ok', texto:'Configuração salva.' })
  }

  const abrirConfiguracao=async(evento)=>{
    const arquivo = evento.target.files?.[0]
    evento.target.value = ''
    if (!arquivo) return
    try {
      const c = JSON.parse(await arquivo.text())
      if (c.tipo !== TIPO_ARQUIVO_CONFIG || !Array.isArray(c.items) || !c.items.length) throw new Error('o arquivo não é uma configuração do simulador.')
      const itensValidos = c.items.map(it => {
        const merged = { ...ITEM_VAZIO, ...it }
        if (it.volumeMinimoPct === undefined && (parseFloat(it.volumeMinimoHm3) || 0) > 0 && (parseFloat(it.capacidade) || 0) > 0) {
          merged.volumeMinimoPct = +(((parseFloat(it.volumeMinimoHm3) || 0) / parseFloat(it.capacidade)) * 100).toFixed(2)
        }
        return merged
      })
      setItems(itensValidos); onResChange&&onResChange(itensValidos)
      setModo(c.modo || 'Individual'); setModoLocked(Boolean(c.modoLocked))
      setPresetSel(c.presetSel || ''); setCenarioHidrossistema(c.cenarioHidrossistema || null)
      setVazaoConj(c.vazaoConj ?? 0); setAtendimentoTransferencia(c.atendimentoTransferencia ?? 100)
      setDivisaoParcialParalelo(Boolean(c.divisaoParcialParalelo))
      setUsarVazaoIncremental(Boolean(c.usarVazaoIncremental))
      setPropagarVertimentoSerie(Boolean(c.propagarVertimentoSerie))
      setCalendarioMeses(c.calendarioMeses || 'padrao_30')
      setLimiteColapso(c.limiteColapso ?? '')
      setCenarioHidrologico(c.cenarioHidrologico || 'historico'); setFatorAfluencia(c.fatorAfluencia ?? 100)
      setSecaAnoIni(c.secaAnoIni ?? 2012); setSecaAnoFim(c.secaAnoFim ?? 2017); setSemente(c.semente ?? 1)
      setMesIni(c.mesIni || 'JAN'); setAnoIni(c.anoIni ?? 1911); setMesFim(c.mesFim || 'DEZ'); setAnoFim(c.anoFim ?? 2017)
      onAbrirConfig && onAbrirConfig(c)
      setAvisoArquivo({ tipo:'ok', texto:`Configuração aberta: ${arquivo.name}` })
    } catch (erro) {
      setAvisoArquivo({ tipo:'erro', texto:`Não foi possível abrir a configuração: ${erro.message}` })
    }
  }

  const importarReservatorioProprio = async (evento) => {
    const arquivo = evento.target.files?.[0]
    evento.target.value = ''
    if (!arquivo || !onImportPersonalizado) return
    try {
      const bytes = new Uint8Array(await arquivo.arrayBuffer())
      let bin = ''
      for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
      const dados = await onImportPersonalizado(arquivo.name, btoa(bin))
      const cap = dados.capacidade_sugerida_hm3 || 10
      const novo = {
        ...ITEM_VAZIO,
        nome: dados.nome,
        cod: `custom_${Date.now()}`,
        capacidade: cap,
        est_evap: estacoesEvap[0]?.cod || '',
        volPct: 50,
        vol_inicial: cap * 0.5,
        demanda1: 0.05,
        demanda: 0.05,
        serie_personalizada: dados.serie,
        cav_personalizada: dados.cav,
        evaporacao_personalizada_mm: dados.evaporacao_mm,
      }
      const substituirPrimeiro = items.length === 1 && !items[0].nome
      const proximos = substituirPrimeiro ? [novo] : [...items, novo]
      atualizarItems(proximos)
      setPresetSel(''); setCenarioHidrossistema(null); setModoLocked(false)
      setMesIni(dados.mes_inicial); setAnoIni(dados.ano_inicial)
      setMesFim(dados.mes_final); setAnoFim(dados.ano_final)
      setAvisoArquivo({ tipo: 'ok', texto: `Série própria importada: ${dados.nome} (${dados.total_meses} meses).` })
    } catch (erro) {
      setAvisoArquivo({ tipo: 'erro', texto: `Erro ao importar série: ${erro.message}` })
    }
  }

  const baixarModeloCsv = () => {
    const linhas = ['Ano;Mes;Vazao (m3/s)']
    for (let ano = 2015; ano <= 2020; ano++) {
      MESES.forEach((m, i) => {
        const q = (i >= 1 && i <= 4) ? (0.8 + i * 0.25).toFixed(2) : '0.05'
        linhas.push(`${ano};${m};${q}`)
      })
    }
    const blob = new Blob([linhas.join('\n')], { type: 'text/csv;charset=utf-8' })
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: 'modelo_serie_reservatorio.csv' })
    document.body.appendChild(a); a.click(); a.remove()
  }

  const rotuloCampo = {fontSize:10,color:'var(--text-light)',marginBottom:3,fontWeight:600,textTransform:'uppercase',letterSpacing:'0.05em'}
  const bloqueado = loading || validacao.temErro && tentouEnviar

  return (
    <aside className="cfg-painel sim-config-card" style={{padding:'20px 18px 0'}}>
      <div className="cfg-cab">
        <div className="cfg-titulo">Configurar simulação</div>
        <div className="cfg-sub">Siga as etapas e gere a simulação. Açude: <strong>{items[0]?.nome||'nenhum selecionado'}</strong></div>
      </div>
      <div style={{display:'flex',gap:5,flexWrap:'wrap',marginBottom:4}}>
        <button type="button" className="sim-ghost" onClick={salvarConfiguracao} title="Salvar a configuração atual em um arquivo JSON"><Save size={12}/> Salvar</button>
        <label className="sim-ghost" style={{cursor:'pointer'}} title="Abrir uma configuração salva anteriormente">
          <FileSpreadsheet size={12}/> Abrir
          <input type="file" accept="application/json,.json" onChange={abrirConfiguracao} style={{display:'none'}} aria-label="Abrir arquivo de configuração"/>
        </label>
      </div>
      {avisoArquivo&&<div role="status" style={{fontSize:10.5,marginBottom:4,color:avisoArquivo.tipo==='erro'?'var(--red)':'var(--teal)',fontWeight:600}}>{avisoArquivo.texto}</div>}

      {presets.length>0&&(
        <>
          <Label icon={Zap}>Hidrossistema</Label>
          <div style={{display:'flex',gap:5}}>
            <FC as="select" aria-label="Hidrossistema pré-configurado" style={{flex:1}} value={presetSel} onChange={e=>{setPresetSel(e.target.value);applyPreset(e.target.value)}}>
              <option value="">Configuração manual…</option>
              {presets.map(p=><option key={p.nome} value={p.nome}>{p.nome}</option>)}
            </FC>
            {presetSel&&<button onClick={clearPreset} aria-label="Limpar hidrossistema" style={{background:'none',border:'1.5px solid var(--border)',borderRadius:'var(--radius-xs)',padding:'0 8px',cursor:'pointer',color:'var(--text-light)',fontSize:14,transition:'all 0.15s'}} title="Limpar preset" onMouseEnter={e=>e.currentTarget.style.color='var(--red)'} onMouseLeave={e=>e.currentTarget.style.color='var(--text-light)'}><X size={13}/></button>}
          </div>
          {presetSel&&<div style={{marginTop:5,fontSize:10.5,color:'var(--blue)',background:'var(--blue-pale)',borderRadius:5,padding:'3px 9px',display:'inline-flex',alignItems:'center',gap:5}}><Info size={11}/> Modo de operação: <strong>{modo}</strong></div>}
        </>
      )}

      <Label icon={Database}>Reservatórios</Label>
      {items.map((res,i)=>(
        <ResCard key={i} res={res} index={i} resList={resList} estacoesEvap={estacoesEvap} onChange={change} onRemove={idx=>{const rem=items.filter((_,j)=>j!==idx);atualizarItems(rem.length?rem:[{...ITEM_VAZIO}])}} modoLocked={modoLocked} modo={modo} cenarioHidrossistema={cenarioHidrossistema}
          erros={Object.fromEntries(Object.entries(validacao.itens[i]||{}).filter(([k])=>tentouEnviar || k!=='nome'))}/>
      ))}

      <div style={{display:'flex',gap:5,flexWrap:'wrap',marginBottom:2}}>
        <button onClick={()=>atualizarItems([...items,{...ITEM_VAZIO}])}
          style={{flex:1,padding:'6px',background:'none',border:'1.5px dashed var(--border)',borderRadius:'var(--radius-sm)',color:'var(--text-light)',fontSize:11,cursor:'pointer',transition:'all 0.15s'}}
          onMouseEnter={e=>{e.currentTarget.style.borderColor='var(--orange)';e.currentTarget.style.color='var(--orange)';e.currentTarget.style.background='var(--orange-pale)'}}
          onMouseLeave={e=>{e.currentTarget.style.borderColor='var(--border)';e.currentTarget.style.color='var(--text-light)';e.currentTarget.style.background='none'}}>
          <Plus size={10} style={{marginRight:4}}/> Adicionar Reservatório
        </button>
      </div>
      <div style={{display:'flex',gap:5,alignItems:'center',marginTop:5}}>
        <label className="sim-ghost" style={{flex:1,justifyContent:'center',cursor:'pointer',fontSize:10.5}} title="Importar série mensal (.csv ou .xlsx com abas opcionais CAV e Evaporacao)">
          <Upload size={11}/> Importar CSV/XLSX próprio
          <input type="file" accept=".csv,.xlsx,.xlsm,.txt" onChange={importarReservatorioProprio} style={{display:'none'}} aria-label="Importar série própria de reservatório"/>
        </label>
        <button type="button" className="sim-ghost" onClick={baixarModeloCsv} style={{fontSize:10.5}} title="Baixar arquivo CSV de exemplo">Modelo</button>
      </div>

      <Label icon={Settings2}>Modo de operação</Label>
      <div role="radiogroup" aria-label="Modo de operação" style={{display:'grid',gridTemplateColumns:'repeat(3,1fr)',gap:5,marginBottom:4}}>
        {['Individual','Série','Paralelo'].map(m=>(
          <button key={m} role="radio" aria-checked={modo===m} aria-disabled={modoLocked&&modo!==m} onClick={()=>!modoLocked&&setModo(m)}
            style={{padding:'7px 4px',border:`1.5px solid ${modo===m?'var(--orange)':'var(--border)'}`,borderRadius:'var(--radius-xs)',background:modo===m?'var(--orange-pale)':'none',color:modo===m?'var(--orange-deep)':'var(--text-light)',fontSize:11,fontWeight:700,cursor:modoLocked?'not-allowed':'pointer',transition:'all 0.15s',opacity:modoLocked&&modo!==m?0.4:1}}>
            {m}
          </button>
        ))}
      </div>

      {modo!=='Individual'&&(
        <div style={{marginTop:9}}>
          <div style={rotuloCampo}>{modo==='Série'?'Vazão de Transferência (L/s)':'Vazão Conjunta (L/s)'}</div>
          <FC type="number" min="0" step="10" aria-label={modo==='Série'?'Vazão de transferência (L/s)':'Vazão conjunta (L/s)'} value={vazaoConj} onChange={e=>setVazaoConj(Math.max(0, parseFloat(e.target.value)||0))}/>
          {modo==='Série'&&<div style={{marginTop:7}}>
            <div style={rotuloCampo}>Atendimento da Transferência (%)</div>
            <FC type="number" min="0" max="100" step="1" aria-label="Atendimento da transferência (%)" value={atendimentoTransferencia} onChange={e=>setAtendimentoTransferencia(Math.max(0,Math.min(100,parseFloat(e.target.value)||0)))}/>
            <label style={{display:'flex',alignItems:'flex-start',gap:7,marginTop:8,fontSize:11,color:'var(--text-mid)',cursor:'pointer',lineHeight:1.35}}>
              <input type="checkbox" checked={propagarVertimentoSerie} onChange={e=>setPropagarVertimentoSerie(e.target.checked)} style={{marginTop:2}}/>
              <span>Propagar vertimento de montante para jusante</span>
            </label>
          </div>}
          {modo==='Paralelo'&&<label style={{display:'flex',alignItems:'flex-start',gap:7,marginTop:8,fontSize:11,color:'var(--text-mid)',cursor:'pointer',lineHeight:1.35}}>
            <input type="checkbox" checked={divisaoParcialParalelo} onChange={e=>setDivisaoParcialParalelo(e.target.checked)} style={{marginTop:2}}/>
            <span>Permitir divisão parcial da demanda conjunta entre as unidades</span>
          </label>}
        </div>
      )}

      <Label icon={Activity}>Cenário hidrológico</Label>
      <FC as="select" aria-label="Cenário hidrológico" value={cenarioHidrologico} onChange={e=>setCenarioHidrologico(e.target.value)}>
        {CENARIOS_HIDROLOGICOS.map(c=><option key={c.id} value={c.id}>{c.label}</option>)}
      </FC>
      {modo!=='Individual'&&<label style={{display:'flex',alignItems:'flex-start',gap:7,marginTop:7,fontSize:11,color:'var(--text-mid)',cursor:'pointer',lineHeight:1.35}}>
        <input type="checkbox" checked={usarVazaoIncremental} onChange={e=>setUsarVazaoIncremental(e.target.checked)} style={{marginTop:2}}/>
        <span>Usar vazões incrementais (1910–2017)</span>
      </label>}
      {cenarioHidrologico==='fator_personalizado'&&(
        <div style={{marginTop:7}}>
          <div style={rotuloCampo}>Afluência (% da histórica)</div>
          <FC type="number" min="0" max="500" step="5" aria-label="Afluência em percentual da histórica" invalid={Boolean(eg.fator)} value={fatorAfluencia} onChange={e=>setFatorAfluencia(e.target.value)}/>
          <ErroCampo>{eg.fator}</ErroCampo>
        </div>
      )}
      {cenarioHidrologico==='seca_repetida'&&(
        <div style={{marginTop:7}}>
          <div style={rotuloCampo}>Anos da seca a repetir</div>
          <div style={{display:'grid',gridTemplateColumns:'1fr 1fr',gap:4}}>
            <FC type="number" min={ANO_MIN_SERIE} max={ANO_MAX_SERIE} aria-label="Ano inicial da seca" invalid={Boolean(eg.seca)} value={secaAnoIni} onChange={e=>setSecaAnoIni(e.target.value)}/>
            <FC type="number" min={ANO_MIN_SERIE} max={ANO_MAX_SERIE} aria-label="Ano final da seca" invalid={Boolean(eg.seca)} value={secaAnoFim} onChange={e=>setSecaAnoFim(e.target.value)}/>
          </div>
          <div style={{fontSize:9.5,color:'var(--text-light)',marginTop:2,lineHeight:1.35}}>Os anos escolhidos são repetidos em sequência ao longo de todo o período simulado.</div>
          <ErroCampo>{eg.seca}</ErroCampo>
        </div>
      )}
      {cenarioHidrologico==='reamostragem_anual'&&(
        <div style={{marginTop:7}}>
          <div style={rotuloCampo}>Semente do sorteio</div>
          <FC type="number" min="0" step="1" aria-label="Semente do sorteio" value={semente} onChange={e=>setSemente(e.target.value)}/>
          <div style={{fontSize:9.5,color:'var(--text-light)',marginTop:2,lineHeight:1.35}}>Cada ano simulado recebe um ano histórico sorteado. A mesma semente reproduz o mesmo sorteio.</div>
        </div>
      )}

      <Label icon={Calendar}>Período</Label>
      <div style={{display:'flex',flexDirection:'column',gap:7,marginBottom:14}}>
        <div>
          <div style={{fontSize:10,color:'var(--text-light)',marginBottom:3,fontWeight:600}}>Início</div>
          <div style={{display:'grid',gridTemplateColumns:'1fr 1fr',gap:6}}>
            <FC as="select" aria-label="Mês inicial" value={mesIni} onChange={e=>setMesIni(e.target.value)} style={{fontSize:11.5}}>{MESES.map(m=><option key={m}>{m}</option>)}</FC>
            <FC type="number" aria-label="Ano inicial" invalid={Boolean(eg.anoIni||eg.periodo)} value={anoIni} onChange={e=>setAnoIni(e.target.value)} min={ANO_MIN_SERIE} max={ANO_MAX_SERIE} style={{fontSize:11.5}} placeholder="Ano"/>
          </div>
          <ErroCampo>{eg.anoIni}</ErroCampo>
        </div>
        <div>
          <div style={{fontSize:10,color:'var(--text-light)',marginBottom:3,fontWeight:600}}>Fim</div>
          <div style={{display:'grid',gridTemplateColumns:'1fr 1fr',gap:6}}>
            <FC as="select" aria-label="Mês final" value={mesFim} onChange={e=>setMesFim(e.target.value)} style={{fontSize:11.5}}>{MESES.map(m=><option key={m}>{m}</option>)}</FC>
            <FC type="number" aria-label="Ano final" invalid={Boolean(eg.anoFim||eg.periodo)} value={anoFim} onChange={e=>setAnoFim(e.target.value)} min={ANO_MIN_SERIE} max={ANO_MAX_SERIE} style={{fontSize:11.5}} placeholder="Ano"/>
          </div>
          <ErroCampo>{eg.anoFim}</ErroCampo>
        </div>
      </div>
      <ErroCampo>{eg.periodo}</ErroCampo>

      <details style={{marginTop:4,marginBottom:8,borderTop:'1px dashed var(--border)',paddingTop:8}}>
        <summary style={{fontSize:11,fontWeight:700,color:'var(--text-mid)',cursor:'pointer',userSelect:'none'}}>
          Opções avançadas (calendário e colapso)
        </summary>
        <div style={{display:'flex',flexDirection:'column',gap:8,marginTop:8}}>
          <div>
            <div style={rotuloCampo}>Calendário mensal</div>
            <FC as="select" aria-label="Calendário mensal" value={calendarioMeses} onChange={e=>setCalendarioMeses(e.target.value)} style={{fontSize:11.5}}>
              <option value="padrao_30">Mês padronizado (30 dias)</option>
              <option value="civil_real">Calendário civil real (28/29/30/31 dias)</option>
            </FC>
          </div>
          <div>
            <div style={rotuloCampo}>Limite de colapso (% déficit nominal)</div>
            <FC type="number" min="0" max="100" step="1" placeholder="Não definido" aria-label="Limite de colapso operacional (% de déficit nominal)" invalid={Boolean(eg.limiteColapso)} value={limiteColapso} onChange={e=>setLimiteColapso(e.target.value)} style={{fontSize:11.5}}/>
            <ErroCampo>{eg.limiteColapso}</ErroCampo>
            <div style={{fontSize:9.5,color:'var(--text-light)',marginTop:2,lineHeight:1.35}}>
              {limiteColapso!=='' && Number.isFinite(parseFloat(limiteColapso))
                ? `Colapso quando atendimento ≤ ${(100 - parseFloat(limiteColapso)).toFixed(1)}% da demanda nominal agregada.`
                : 'Opcional. Quando vazio, o colapso é exibido como não definido.'}
            </div>
          </div>
        </div>
      </details>

      {tentouEnviar&&validacao.temErro&&(
        <div role="alert" style={{marginTop:12,fontSize:11,color:'var(--red)',background:'var(--red-pale)',borderRadius:'var(--radius-xs)',padding:'7px 10px',fontWeight:600}}>
          Corrija os campos destacados antes de simular.
        </div>
      )}

      <div className="cfg-rodape">
        <button className="cfg-acao" onClick={submit} disabled={bloqueado} aria-busy={loading}>
          {loading ? <RefreshCw size={15} className="sim-spin" aria-hidden="true"/> : <Play size={15} aria-hidden="true"/>}
          {loading?'Simulando…':'Gerar simulação'}
        </button>
      </div>
    </aside>
  )
}

function X({ size=14 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
      <line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>
    </svg>
  )
}

// =============================================================================
// CORRIGIDO: componente raiz agora gerencia planoSecasSession e injeta no payload
// =============================================================================
// Área de resultados. É memoizada para que digitar no painel de configuração
// não redesenhe os gráficos e tabelas a cada tecla.
// Cabeçalho dos resultados: o que foi simulado e acesso à configuração recolhida.
function ResumoSimulacao({ resultados, simMeta, configRecolhida, onAlternarConfig }) {
  const nomes = resultados.map(r => r.reservatorio).join(' + ')
  const dados = [
    ['Modo', simMeta?.modo || 'Individual'],
    ['Período', simMeta?.periodo],
    ['Demanda', simMeta?.demandas],
    ['Cenário', simMeta?.cenarioHidrologicoNome || 'Histórico'],
    ['Afluência', simMeta?.usarVazaoIncremental ? 'Incremental' : null],
    ['Propagação', simMeta?.propagarVertimentoSerie ? 'Vertimento montante→jusante' : null],
    ['Calendário', simMeta?.calendarioMeses === 'civil_real' ? 'Civil real' : null],
    ['Colapso', simMeta?.limiteColapso !== null && simMeta?.limiteColapso !== undefined ? `≥ ${simMeta.limiteColapso}% déficit` : null],
    ['Níveis meta', simMeta?.usarNiveisMeta ? 'aplicados' : 'não aplicados'],
  ].filter(([, v]) => v)
  return (
    <Card className="sim-resumo">
      <div style={{ minWidth: 0 }}>
        <div style={{ fontSize: 10.5, fontWeight: 700, letterSpacing: '0.08em', textTransform: 'uppercase', color: 'var(--orange)' }}>Resultado da simulação</div>
        <div className="sim-resumo-titulo">{nomes}</div>
        <div className="sim-resumo-dados">
          {dados.map(([k, v]) => <span key={k} className="sim-resumo-dado">{k}: <strong>{v}</strong></span>)}
        </div>
      </div>
      <button className="sim-ghost" onClick={onAlternarConfig} aria-expanded={!configRecolhida}>
        <SlidersHorizontal size={12}/> {configRecolhida ? 'Editar configuração' : 'Recolher configuração'}
      </button>
    </Card>
  )
}

const PainelResultados = React.memo(function PainelResultados({ resultados, simMeta, cenarioA, resultTab, onResultTab, configRecolhida, onAlternarConfig }) {
  const modo = simMeta?.modo || 'Individual'
  const abas = [
    {id:'indicadores', label:'Visão geral'},
    {id:'graficos',    label:'Séries mensais'},
    {id:'vazoes',      label:'Balanço Hídrico'},
    {id:'garantia',    label:'Garantia'},
    ...(cenarioA ? [{id:'comparar', label:'Comparar cenários'}] : []),
  ]
  return (
    <>
      <ResumoSimulacao resultados={resultados} simMeta={simMeta} configRecolhida={configRecolhida} onAlternarConfig={onAlternarConfig}/>
      <div role="tablist" aria-label="Resultados" style={{display:'flex',gap:3,background:'var(--card)',border:'1.5px solid var(--border)',borderRadius:'var(--radius-sm)',padding:3,width:'fit-content',maxWidth:'100%',boxShadow:'var(--shadow-sm)',flexWrap:'wrap'}}>
        {abas.map(t=><button key={t.id} role="tab" aria-selected={resultTab===t.id} className={`sim-tab ${resultTab===t.id?'on':'off'}`} onClick={()=>onResultTab(t.id)}>{t.label}</button>)}
      </div>

      <div key={resultTab} className="aba-transicao">
      {resultTab==='indicadores' && (<>
        <MetricsRow resultados={resultados} modo={modo} sistema={simMeta?.indicadoresSistema}/>
        <Charts resultados={resultados} params={simMeta?.params} modo={modo} usarNiveisMeta={simMeta?.usarNiveisMeta} soVolume/>
        <div className="sim-duas-col">
          <IndicadoresDesempenho resultados={resultados} sistema={simMeta?.indicadoresSistema}/>
          <div className="sim-pilha">
            <MesesAbastecidos resultados={resultados} modo={modo} params={simMeta?.params}/>
            <FailureDetail resultados={resultados} modo={modo}/>
          </div>
        </div>
        {simMeta?.cenarioHidrossistema==='pgps_fogareiro_quixeramobim_cenario_1'&&<PgpsValidation resultados={resultados}/>}
      </>)}
      {resultTab==='graficos'  && <Charts resultados={resultados} params={simMeta?.params} modo={modo} usarNiveisMeta={simMeta?.usarNiveisMeta}/>}
      {resultTab==='vazoes'    && <VazoesDetail resultados={resultados} modo={modo}/>}
      {resultTab==='garantia'  && simMeta && <GarantiaAnalise resultados={resultados} modo={simMeta.modo} vazaoConjunta={simMeta.vazaoConjunta} params={simMeta.params}/>}
      {resultTab==='comparar'  && cenarioA && <ComparacaoCenarios cenarioA={cenarioA} resultados={resultados} simMeta={simMeta}/>}
      </div>
    </>
  )
})

export default function SimuladorHidrico({ apiUrl, curvasOtimizadas, acudeInicial, darkMode = false, onOpenOtimizador }) {
  const api = useMemo(() => makeApi(apiUrl), [apiUrl])
  const [resList,setResList]=useState([])
  const [presets,setPresets]=useState([])
  const [resultados,setResultados]=useState(null)
  const [simMeta,setSimMeta]=useState(null)
  const [loading,setLoading]=useState(false)
  const [error,setError]=useState(null)
  const [apiError,setApiError]=useState(null)
  const [activeTab,setActiveTab]=useState('padrao')
  const [resultTab,setResultTab]=useState('indicadores')
  // depois de simular, o painel de configuração recolhe para os resultados ocuparem a largura toda
  const [configRecolhida,setConfigRecolhida]=useState(false)
  const alternarConfig=useCallback(()=>setConfigRecolhida(v=>!v),[])
  const [activeRes,setActiveRes]=useState([])
  const [cenarioA,setCenarioA]=useState(null)        // cenário fixado para comparação
  const [segundosSimulando,setSegundosSimulando]=useState(0)
  const [mostrarNiveis,setMostrarNiveis]=useState(false)   // painel de níveis meta após a simulação
  const [menuExportar,setMenuExportar]=useState(false)
  const refExportar=useRef(null)

  useEffect(()=>{
    if(!menuExportar) return
    const fechar=e=>{ if(!refExportar.current?.contains(e.target)) setMenuExportar(false) }
    const esc=e=>{ if(e.key==='Escape') setMenuExportar(false) }
    document.addEventListener('mousedown',fechar)
    document.addEventListener('keydown',esc)
    return ()=>{ document.removeEventListener('mousedown',fechar); document.removeEventListener('keydown',esc) }
  },[menuExportar])

  useEffect(() => {
    if (!loading) { setSegundosSimulando(0); return }
    const inicio = Date.now()
    const id = setInterval(() => setSegundosSimulando(Math.floor((Date.now() - inicio) / 1000)), 500)
    return () => clearInterval(id)
  }, [loading])

  // NOVO: armazena as faixas customizadas por código de reservatório
  // estrutura: { [cod]: FaixaCustom[] | null }
  // null = usar o banco; array = usar as faixas editadas na sessão
  const [planoSecasSession, setPlanoSecasSession] = useState({})

  useEffect(() => {
    if (!curvasOtimizadas) return
    if (curvasOtimizadas.multi && curvasOtimizadas.reservatorios?.length) {
      setPlanoSecasSession(prev => {
        const next = { ...prev }
        curvasOtimizadas.reservatorios.forEach(r => {
          if (r.faixas?.length) {
            if (r.cod) next[String(r.cod)] = r.faixas
            if (r.nome) next[r.nome] = r.faixas
          }
        })
        return next
      })
      setActiveTab('meta')
      return
    }
    if (!curvasOtimizadas.reservatorio || !curvasOtimizadas.faixas?.length) return
    setPlanoSecasSession(prev => ({
      ...prev,
      [curvasOtimizadas.reservatorio]: curvasOtimizadas.faixas,
    }))
    setActiveTab('meta')
  }, [curvasOtimizadas?.id])

  const [estacoesEvap,setEstacoesEvap]=useState([])
  const [gerandoPdf,setGerandoPdf]=useState(false)

  useEffect(()=>{
    Promise.all([api.fetchReservatorios(),api.fetchPresets(),api.fetchEstacoesEvap().catch(()=>[])])
      .then(([r,p,ev])=>{setResList(r);setPresets(p);setEstacoesEvap(ev||[])})
      .catch(e=>setApiError(e.message))
  },[api])

  const handleReset=(options={})=>{
    setResultados(null)
    setSimMeta(null)
    setError(null)
    setActiveTab(options.keepCurvas ? 'meta' : 'padrao')
    setResultTab('indicadores')
    // NOVO: limpa as faixas de sessão ao resetar o cenário
    if (!options.keepCurvas) setPlanoSecasSession({})
  }

  // NOVO: recebe a notificação do PlanoSecasPanel quando o usuário clica "Aplicar na Sessão"
  // faixas === null significa que foi revertido → volta a usar o banco
  const handleFaixasChange = (cod, faixas) => {
    setPlanoSecasSession(prev => ({ ...prev, [cod]: faixas }))
  }

  const handlePresetApply = (preset) => {
    if (!preset?.cenario_hidrossistema) return
    setActiveTab('meta')
    const niveis = preset.niveis_meta
    if (niveis?.reservatorio_cod && niveis?.faixas?.length) {
      setPlanoSecasSession(prev => ({
        ...prev,
        [String(niveis.reservatorio_cod)]: niveis.faixas,
      }))
    }
  }

  const handleSimulate=async(payload)=>{
    setLoading(true);setError(null)
    try{
      // CORRIGIDO: injeta plano_secas_custom em cada reservatório que tiver faixas na sessão
      const payloadComPlano = {
        ...payload,
        usar_niveis_meta: activeTab === 'meta',
        reservatorios: payload.reservatorios.map(r => ({
          ...r,
          plano_secas_custom: planoSecasSession[r.cod] || planoSecasSession[r.nome] || null,
        }))
      }

      const data=await api.runSimulacao(payloadComPlano)
      setResultados(data.resultados)
      setConfigRecolhida(true)
      setMostrarNiveis(false)
      setSimMeta({
        modo:payload.modo,
        vazaoConjunta:payload.vazao_conjunta,
        params:payload.reservatorios.map(r=>({demanda_nominal:r.demanda,capacidade:r.capacidade})),
        usarNiveisMeta: activeTab === 'meta',
        cenarioHidrossistema: payload.cenario_hidrossistema,
        indicadoresSistema: data.indicadores_sistema,
        cenarioHidrologicoNome: data.cenario_hidrologico?.nome,
        divisaoParcialParalelo: Boolean(payload.divisao_parcial_paralelo),
        usarVazaoIncremental: Boolean(data.usar_vazao_incremental),
        propagarVertimentoSerie: Boolean(data.propagar_vertimento_serie),
        calendarioMeses: data.calendario_meses || payload.calendario_meses || 'padrao_30',
        limiteColapso: data.limite_colapso_deficit_percent ?? payload.limite_colapso_deficit_percent ?? null,
        volumesMinimosResumo: payload.reservatorios
          .filter(r => (parseFloat(r.volume_minimo_hm3) || 0) > 0 || (parseFloat(r.volume_minimo_percent) || 0) > 0)
          .map(r => {
            const pct = r.volume_minimo_percent ?? (r.capacidade > 0 ? (100 * r.volume_minimo_hm3 / r.capacidade) : 0)
            const hm3 = parseFloat(r.volume_minimo_hm3) || 0
            return `${r.nome}: ${Number(pct).toLocaleString('pt-BR', { minimumFractionDigits: 1, maximumFractionDigits: 1 })}% (${hm3.toLocaleString('pt-BR', { minimumFractionDigits: 2, maximumFractionDigits: 2 })} hm³)`
          })
          .join('; '),
        periodo: `${payload.mes_inicial}/${payload.ano_inicial}–${payload.mes_final}/${payload.ano_final}`,
        demandas: payload.reservatorios.map(r=>`${m3sToLps(r.demanda)} L/s`).join(', '),
        geradoEm: new Date(),
      })
      setResultTab(t => t === 'comparar' && cenarioA ? 'comparar' : 'indicadores')
      setTimeout(()=>{
        const reduzido = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
        document.getElementById('sim-anchor')?.scrollIntoView({behavior:reduzido?'auto':'smooth',block:'start'})
      },200)
    }catch(e){setError(e.message)}
    finally{setLoading(false)}
  }

  const MAIN_TABS=[
    {id:'padrao', label:'Simulação Padrão'},
    {id:'meta',   label:'Simulação com Níveis Meta'},
  ]
  const fixarCenario = () => {
    if (!resultados) return
    setCenarioA({ resultados, simMeta })
  }

  // dados extras guardados no arquivo de configuração e restaurados ao abri-lo
  const obterExtrasConfig = () => ({ usarNiveisMeta: activeTab === 'meta', planoSecasSessao: planoSecasSession })
  const handleAbrirConfig = (config) => {
    setResultados(null); setSimMeta(null); setError(null); setResultTab('indicadores'); setConfigRecolhida(false)
    setPlanoSecasSession(config.planoSecasSessao || {})
    setActiveTab(config.usarNiveisMeta ? 'meta' : 'padrao')
  }

  const exportarPdf = async () => {
    if (!resultados || gerandoPdf) return
    setGerandoPdf(true)
    try {
      const graficos_png = []
      const alvoGrafico = document.querySelector('[data-chart-name]') || document.querySelector('.recharts-wrapper')
      if (alvoGrafico) {
        try {
          const { default: html2canvas } = await import('html2canvas')
          const canvas = await html2canvas(alvoGrafico, { backgroundColor: '#ffffff', scale: 1.5, logging: false })
          graficos_png.push({ titulo: 'Volume armazenado / gráfico principal', imagem_base64: canvas.toDataURL('image/png') })
        } catch { /* gera PDF mesmo sem captura do gráfico */ }
      }
      const blob = await api.gerarRelatorioPdf({
        meta: {
          titulo: resultados.map(r => r.reservatorio).join(' + '),
          modo: simMeta?.modo || 'Individual',
          periodo: simMeta?.periodo || '',
          cenario_hidrologico: simMeta?.cenarioHidrologicoNome || 'Série histórica',
          usar_niveis_meta: Boolean(simMeta?.usarNiveisMeta),
          vazao_conjunta_lps: simMeta?.vazaoConjunta ? m3sToLps(simMeta.vazaoConjunta) : 0,
          divisao_parcial_paralelo: Boolean(simMeta?.divisaoParcialParalelo),
          calendario_meses: simMeta?.calendarioMeses || 'padrao_30',
          limite_colapso_deficit_percent: simMeta?.limiteColapso ?? null,
          volumes_minimos_resumo: simMeta?.volumesMinimosResumo || '',
        },
        resultados,
        indicadores_sistema: simMeta?.indicadoresSistema || {},
        graficos_png,
      })
      const nome = (resultados[0]?.reservatorio || 'simulacao').replace(/\s+/g, '_')
      const url = URL.createObjectURL(blob)
      const a = Object.assign(document.createElement('a'), { href: url, download: `relatorio_${nome}.pdf` })
      document.body.appendChild(a); a.click(); a.remove()
      setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (e) {
      setError(`Não foi possível gerar o PDF: ${e.message}`)
    } finally {
      setGerandoPdf(false)
    }
  }

  // indica visualmente se há faixas customizadas ativas na sessão
  const temPlanoCustom = Object.values(planoSecasSession).some(v => v !== null && v !== undefined)
  const temCurvaOtimizada = Boolean(curvasOtimizadas?.reservatorio)

  return (
    <div className={`sim-root ${darkMode ? 'app-dark' : ''}`} style={{minHeight:'100vh'}}>
      <style>{CSS}</style>
      <style>{CSS_ESCURO}</style>

      <div className="sim-header mod-topo" style={{display:'flex',alignItems:'flex-start',justifyContent:'space-between',gap:12,flexWrap:'wrap'}}>
        <div>
          <div style={{display:'flex',alignItems:'center',gap:9,marginBottom:3}}>
            <Waves size={21} color="var(--orange)" strokeWidth={2} aria-hidden="true"/>
            <h1 style={{fontSize:19,fontWeight:800,color:'var(--text)',letterSpacing:'-0.01em',margin:0}}>Simulador de Balanço Hídrico</h1>
          </div>
          <p style={{fontSize:11.5,color:'var(--text-light)',margin:0}}>
            {resultados?.[0]?.reservatorio
              ? <>Cenário: <strong style={{color:'var(--orange-deep)'}}>{resultados[0].reservatorio}</strong> · Série histórica processada.</>
              : 'Configure os reservatórios e clique em Gerar simulação.'}
            {/* NOVO: badge indicando que há níveis meta customizados ativos */}
            {temPlanoCustom && (
              <span style={{marginLeft:8,fontSize:10,background:'var(--yellow-pale)',color:'var(--yellow)',borderRadius:20,padding:'1px 8px',fontWeight:700,border:'1px solid var(--yellow)'}}>
                ⚡ Níveis meta customizados ativos
              </span>
            )}
            {temCurvaOtimizada && (
              <span style={{marginLeft:8,fontSize:10,background:'var(--teal-pale)',color:'var(--teal)',borderRadius:20,padding:'1px 8px',fontWeight:700,border:'1px solid var(--teal)'}}>
                Curvas otimizadas: {curvasOtimizadas.reservatorio}
              </span>
            )}
          </p>
        </div>
        <div style={{display:'flex',gap:7,alignItems:'center',flexWrap:'wrap'}}>
          <div style={{display:'flex',gap:3,background:'var(--card)',border:'1.5px solid var(--border)',borderRadius:'var(--radius-sm)',padding:3,boxShadow:'var(--shadow-sm)'}}>
            {MAIN_TABS.map(t=><button key={t.id} className={`sim-tab ${activeTab===t.id?'on':'off'}`} onClick={()=>setActiveTab(t.id)}>{t.label}</button>)}
          </div>
          {resultados&&(
            <div style={{display:'flex',gap:6,flexWrap:'wrap',alignItems:'center'}}>
              <button className="sim-ghost" onClick={()=>{fixarCenario(); if(resultTab==='comparar') setResultTab('indicadores')}} title="Guarda esta simulação como cenário A para comparar com as próximas">
                <ArrowLeftRight size={12} aria-hidden="true"/> {cenarioA ? 'Substituir cenário A' : 'Fixar para comparar'}
              </button>
              {cenarioA&&<button className="sim-ghost" onClick={()=>{setCenarioA(null); if(resultTab==='comparar') setResultTab('indicadores')}} title="Remove o cenário fixado">
                <Trash2 size={12} aria-hidden="true"/> Remover cenário A
              </button>}
              <div className="exp-wrap" ref={refExportar}>
                <button className="sim-ghost" onClick={()=>setMenuExportar(v=>!v)} aria-expanded={menuExportar} aria-haspopup="menu">
                  <Download size={12} aria-hidden="true"/> Exportar <ChevronDown size={12} aria-hidden="true"/>
                </button>
                {menuExportar&&(
                  <div className="exp-menu" role="menu">
                    <button className="exp-item" role="menuitem" disabled={gerandoPdf} onClick={()=>{setMenuExportar(false); exportarPdf()}}>
                      <FileText size={13} aria-hidden="true"/> {gerandoPdf ? 'Gerando PDF…' : 'Relatório PDF'}
                    </button>
                    <button className="exp-item" role="menuitem" onClick={()=>{setMenuExportar(false); exportExcel(resultados, simMeta?.modo||'Individual')}}>
                      <FileSpreadsheet size={13} aria-hidden="true"/> Planilha Excel (.xlsx)
                    </button>
                    <button className="exp-item" role="menuitem" onClick={()=>{setMenuExportar(false); const b=new Blob([JSON.stringify(resultados,null,2)],{type:'application/json'}); const u=URL.createObjectURL(b); const a=Object.assign(document.createElement('a'),{href:u,download:'simulacao.json'}); a.click(); setTimeout(()=>URL.revokeObjectURL(u),1000)}}>
                      <Download size={13} aria-hidden="true"/> Dados brutos (.json)
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {apiError&&(
        <div className="sim-aviso-api" style={{margin:'12px 26px 0',padding:'10px 14px',background:'#fffbea',border:'1.5px solid #f5c842',borderRadius:'var(--radius-sm)',display:'flex',gap:9,alignItems:'flex-start'}}>
          <AlertTriangle size={13} color="#b48a0c" style={{marginTop:1}}/>
          <div style={{fontSize:11,color:'#7a5c00',lineHeight:1.6}}>
            <strong>API não encontrada.</strong> Configure <code style={{fontFamily:'Fira Code',background:'#fef3cd',padding:'1px 4px',borderRadius:3}}>VITE_API_URL</code> ou passe a prop <code style={{fontFamily:'Fira Code',background:'#fef3cd',padding:'1px 4px',borderRadius:3}}>apiUrl</code>.<br/>
            <span style={{fontSize:10,opacity:0.75}}>{apiError}</span>
          </div>
        </div>
      )}

      <div className={`sim-layout${configRecolhida && resultados && !loading ? ' recolhido' : ''}`}>

        <div className={`sim-config-wrap${configRecolhida && resultados && !loading ? ' oculto' : ''}`}>
        <ConfigPanel resList={resList} presets={presets} estacoesEvap={estacoesEvap} onImportPersonalizado={(nome_arquivo, conteudo_base64)=>api.analisarPersonalizado({nome_arquivo, conteudo_base64})} onSimulate={handleSimulate} loading={loading} onResChange={setActiveRes} onReset={handleReset} onPresetApply={handlePresetApply} appliedCurvas={curvasOtimizadas} acudeInicial={acudeInicial} obterExtrasConfig={obterExtrasConfig} onAbrirConfig={handleAbrirConfig}/>
        </div>

        <div className="cfg-conteudo">

          {(activeTab==='padrao' || activeTab==='meta')&&(
            <>
              {activeTab==='meta'&&resultados&&!loading&&(
                <Card style={{padding:'10px 16px',display:'flex',alignItems:'center',justifyContent:'space-between',gap:10,flexWrap:'wrap'}}>
                  <div style={{fontSize:12.5,fontWeight:800,color:'var(--text)',display:'flex',alignItems:'center',gap:8}}>
                    <Shield size={14} color="var(--orange)"/>Níveis Meta
                    <span style={{fontSize:11,fontWeight:500,color:'var(--text-light)'}}>usados nesta simulação</span>
                  </div>
                  <button className="sim-ghost" onClick={()=>setMostrarNiveis(v=>!v)} aria-expanded={mostrarNiveis} aria-controls="painel-niveis-meta">
                    <ChevronDown size={12} style={{transform:mostrarNiveis?'rotate(180deg)':'none',transition:'transform 0.2s'}}/>
                    {mostrarNiveis ? 'Ocultar níveis meta' : 'Ver níveis meta'}
                  </button>
                </Card>
              )}
              {activeTab==='meta'&&(
                // fica montado mesmo oculto, para não perder edições nem recarregar as faixas
                <div id="painel-niveis-meta" hidden={Boolean(resultados) && !mostrarNiveis}>
                  <PlanoSecasPanel
                    api={api}
                    reservatorios={activeRes}
                    onFaixasChange={handleFaixasChange}
                    faixasSessao={planoSecasSession}
                    onOpenOtimizador={onOpenOtimizador}
                  />
                </div>
              )}

              {error&&(
                <div role="alert" style={{background:'var(--red-pale)',border:'1.5px solid var(--red)',borderRadius:'var(--radius-sm)',padding:'10px 14px',display:'flex',alignItems:'center',gap:9}}>
                  <AlertTriangle size={13} color="var(--red)"/>
                  <span style={{flex:1,fontSize:11.5,color:'var(--red)',fontWeight:500}}>{error}</span>
                  <button onClick={()=>setError(null)} aria-label="Fechar mensagem de erro" style={{background:'none',border:'none',cursor:'pointer',color:'var(--red)',fontSize:16,lineHeight:1}}>×</button>
                </div>
              )}

              {loading&&(
                <Card style={{padding:'46px 20px',display:'flex',flexDirection:'column',alignItems:'center',gap:12}}>
                  <div role="status" aria-live="polite" style={{display:'flex',flexDirection:'column',alignItems:'center',gap:12}}>
                    <RefreshCw size={32} color="var(--orange)" className="sim-spin" aria-hidden="true"/>
                    <div style={{fontSize:13,fontWeight:700,color:'var(--text)'}}>Simulando… {segundosSimulando > 0 ? `${segundosSimulando} s` : ''}</div>
                    <div style={{fontSize:11,color:'var(--text-light)',textAlign:'center'}}>
                      Processando a série de vazões e calculando o balanço hídrico mês a mês.
                      {segundosSimulando >= 15 && <><br/>Períodos longos e vários reservatórios podem levar mais tempo. Se o servidor estiver em plano gratuito, a primeira requisição também pode demorar enquanto ele inicia.</>}
                    </div>
                  </div>
                </Card>
              )}

              {!loading&&!resultados&&!error&&(
                <Card style={{display:'flex',flexDirection:'column',alignItems:'center',justifyContent:'center',padding:'56px 20px',gap:13}}>
                  <div style={{width:64,height:64,borderRadius:'50%',background:'var(--orange-pale)',border:'2px solid var(--orange-light)',display:'flex',alignItems:'center',justifyContent:'center'}}>
                    <Waves size={28} color="var(--orange)" strokeWidth={1.5}/>
                  </div>
                  <div style={{textAlign:'center'}}>
                    <div style={{fontSize:14.5,fontWeight:800,color:'var(--text)',marginBottom:5}}>Pronto para simular</div>
                    <div style={{fontSize:11.5,color:'var(--text-light)',maxWidth:310}}>Configure os reservatórios, período e demandas no painel e clique em <strong>Gerar simulação</strong>.</div>
                  </div>
                </Card>
              )}

              {!loading&&resultados&&(
                <>
                  <div id="sim-anchor" style={{scrollMarginTop:'calc(var(--topo-h, 0px) + 14px)'}}/>
                  <PainelResultados resultados={resultados} simMeta={simMeta} cenarioA={cenarioA} resultTab={resultTab} onResultTab={setResultTab} configRecolhida={configRecolhida} onAlternarConfig={alternarConfig}/>
                </>
              )}
            </>
          )}

        </div>
      </div>
    </div>
  )
}
