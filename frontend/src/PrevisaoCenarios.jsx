import { useEffect, useMemo, useState } from 'react'
import {
  Area, CartesianGrid, ComposedChart, Legend, Line, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart,
  Tooltip, XAxis, YAxis, ZAxis,
} from 'recharts'
import { CloudRain, Droplets, Play, RefreshCw, Search, Shuffle } from 'lucide-react'
import { cssEscuro } from './tema'

const EMISSOES = [
  { mes: 10, rotulo: 'Outubro (ano anterior)' },
  { mes: 11, rotulo: 'Novembro (ano anterior)' },
  { mes: 12, rotulo: 'Dezembro (ano anterior)' },
  { mes: 1, rotulo: 'Janeiro' },
]
const NOMES_CONJUNTOS = {
  nino: 'Niño 3.4',
  atlantico: 'Gradiente do Atlântico (TNA − TSA)',
  ambos: 'Niño 3.4 + gradiente do Atlântico',
  ambos_quadra: 'Niño 3.4 + gradiente + quadra anterior',
}

const ESTILO = `.pc-root{--grade:#dbe3ea;--card-2:#fff;--campo:#f8fafc;--serie-1:#264fa3;--serie-2:#e07b2a;--serie-3:#2a9d8f;--bg:#f4f7fa;--orange:#0369a1;--orange-pale:#e0f2fe;--orange-deep:#075985;--teal:#2a9d8f;--teal-pale:#d4f5ef;--blue:#264fa3;--red:#d94040;--red-pale:#fde8e8;--text:#0f172a;--text-mid:#334155;--text-light:#5b6b7d;--border:#dbe3ea;--border-light:#edf1f5;--card:#fff;--shadow:0 2px 16px rgba(15,23,42,.10);--radius:14px;--radius-sm:9px;--radius-xs:6px;font-family:'Fira Sans',sans-serif;background:var(--bg);color:var(--text)}${cssEscuro('.pc-root.pc-dark')}.pc-dark .pc-btn{color:#082f49}.pc-table td{font-variant-numeric:tabular-nums}.pc-layout{display:grid;grid-template-columns:340px minmax(0,1fr);gap:0;align-items:start}.pc-btn{display:inline-flex;align-items:center;justify-content:center;gap:8px;border:0;border-radius:8px;min-height:44px;padding:10px 13px;font:700 13.5px 'Fira Sans',sans-serif;cursor:pointer;background:var(--orange);color:#fff;width:100%;transition:background .18s}.pc-btn:hover:not(:disabled){background:var(--orange-deep)}.pc-btn:disabled{cursor:not-allowed;opacity:.6}.pc-section{border-top:1.5px solid var(--border-light);padding-top:12px;margin-top:12px;display:flex;flex-direction:column;gap:10px}.pc-table{width:100%;border-collapse:collapse;font-size:12px}.pc-table th{background:var(--card);color:var(--text-light);text-align:left;padding:7px 8px;border-bottom:1.5px solid var(--border-light)}.pc-table td{padding:7px 8px;border-bottom:1px solid var(--border-light)}.pc-metricas{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}@keyframes pc-spin{to{transform:rotate(360deg)}}.pc-spin{animation:pc-spin 1s linear infinite}@media(max-width:920px){.pc-layout{grid-template-columns:1fr}}`

function apiBase(apiUrl) {
  return apiUrl || import.meta.env?.VITE_API_URL || 'http://127.0.0.1:8000'
}

function Card({ children, style }) {
  return <div style={{ background: 'var(--card)', border: '1.5px solid var(--border)', borderRadius: 'var(--radius)', boxShadow: 'var(--shadow)', ...style }}>{children}</div>
}

function Field({ label, children, dica }) {
  return (
    <label style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
      <span className="cfg-rotulo">{label}</span>
      {children}
      {dica && <span style={{ fontSize: 10.5, color: 'var(--text-light)' }}>{dica}</span>}
    </label>
  )
}

const estiloControle = {
  width: '100%', minHeight: 38, border: '1px solid var(--border)', borderRadius: 8, background: 'var(--campo)',
  color: 'var(--text)', padding: '8px 11px', font: "500 13px 'Fira Sans', sans-serif",
}

function Metrica({ rotulo, valor, sub }) {
  return (
    <Card style={{ padding: 14 }}>
      <div style={{ fontSize: 10.5, fontWeight: 900, color: 'var(--text-light)', textTransform: 'uppercase' }}>{rotulo}</div>
      <div style={{ fontSize: 21, fontWeight: 900, color: 'var(--orange-deep)', marginTop: 5 }}>{valor}</div>
      {sub && <div style={{ fontSize: 11, color: 'var(--text-light)', marginTop: 2 }}>{sub}</div>}
    </Card>
  )
}

function fmt(v, casas = 1) {
  return v === null || v === undefined || !Number.isFinite(Number(v)) ? '—' : Number(v).toLocaleString('pt-BR', { minimumFractionDigits: casas, maximumFractionDigits: casas })
}

function Dica({ active, payload, label }) {
  if (!active || !payload?.length) return null
  const d = payload[0].payload
  const linha = (nome, v, cor) => (
    <div style={{ display: 'flex', gap: 8, justifyContent: 'space-between' }}>
      <span style={{ color: cor, fontWeight: 800 }}>{nome}</span><span style={{ fontFamily: 'Fira Code' }}>{fmt(v, 2)}</span>
    </div>
  )
  return (
    <div style={{ background: 'var(--card)', border: '1.5px solid var(--border)', borderRadius: 8, padding: '8px 10px', boxShadow: 'var(--shadow)', fontSize: 11, minWidth: 190 }}>
      <div style={{ fontWeight: 900, marginBottom: 4 }}>{label} (hm³)</div>
      {linha('Previsão P10', d.faixa?.[0], 'var(--orange-deep)')}
      {linha('Previsão mediana', d.mediana, 'var(--orange-deep)')}
      {linha('Previsão P90', d.faixa?.[1], 'var(--orange-deep)')}
      {linha('Climatologia mediana', d.climMediana, 'var(--blue)')}
      {d.observado !== undefined && d.observado !== null && linha('Observado', d.observado, 'var(--teal)')}
    </div>
  )
}

function DicaVolume({ active, payload, label }) {
  if (!active || !payload?.length) return null
  const d = payload[0].payload
  const linha = (nome, v, cor) => (
    <div style={{ display: 'flex', gap: 8, justifyContent: 'space-between' }}>
      <span style={{ color: cor, fontWeight: 800 }}>{nome}</span><span style={{ fontFamily: 'Fira Code' }}>{fmt(v, 1)}%</span>
    </div>
  )
  return (
    <div style={{ background: 'var(--card)', border: '1.5px solid var(--border)', borderRadius: 8, padding: '8px 10px', boxShadow: 'var(--shadow)', fontSize: 11, minWidth: 190 }}>
      <div style={{ fontWeight: 900, marginBottom: 4 }}>{label} (% da capacidade)</div>
      {linha('Previsão P10', d.prevFaixa?.[0], 'var(--serie-2)')}
      {linha('Previsão mediana', d.prevMed, 'var(--serie-2)')}
      {linha('Previsão P90', d.prevFaixa?.[1], 'var(--serie-2)')}
      {linha('Climatologia mediana', d.climMed, 'var(--blue)')}
    </div>
  )
}

function DicaValidacao({ active, payload }) {
  if (!active || !payload?.length) return null
  const d = payload[0].payload
  return (
    <div style={{ background: 'var(--card)', border: '1.5px solid var(--border)', borderRadius: 8, padding: '8px 10px', boxShadow: 'var(--shadow)', fontSize: 11 }}>
      <div style={{ fontWeight: 900, marginBottom: 4 }}>Quadra de {d.ano}</div>
      <div>Observada: <b>{fmt(d.observado, 1)} hm³</b></div>
      <div>Prevista (média): <b>{fmt(d.previsto, 1)} hm³</b></div>
    </div>
  )
}

function qualidadeNse(v) {
  if (v === null || v === undefined) return 'sem variação para calcular'
  if (v <= 0) return 'não supera a média histórica'
  return 'melhor que a média histórica'
}

function Desempenho({ d }) {
  const maximo = Math.ceil(Math.max(...d.pontos.map(p => Math.max(p.observado, p.previsto))) / 10) * 10
  return (
    <Card style={{ padding: 16 }}>
      <div style={{ fontSize: 13, fontWeight: 900 }}>Desempenho na validação</div>
      <div style={{ fontSize: 11, color: 'var(--text-light)', marginTop: 2, marginBottom: 12 }}>
        Cada um dos {d.n_anos} anos do histórico foi previsto com os demais (k = {d.k}), com as mesmas opções desta previsão.
        A previsão pontual é a média ponderada das quadras dos anos vizinhos.
      </div>
      <div className="pc-metricas" style={{ marginBottom: 12 }}>
        <Metrica rotulo="Nash-Sutcliffe (NSE)" valor={fmt(d.nse, 2)} sub={qualidadeNse(d.nse)} />
        <Metrica rotulo="R²" valor={fmt(d.r2, 2)} sub="quadrado da correlação entre previsto e observado" />
        <Metrica rotulo="CRPSS" valor={fmt(d.crpss, 2)} sub="ganho da distribuição prevista sobre a climatologia" />
      </div>
      <div style={{ height: 300 }}>
        <ResponsiveContainer>
          <ScatterChart margin={{ top: 6, right: 16, left: 0, bottom: 14 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--grade)" />
            <XAxis type="number" dataKey="observado" name="Observado" domain={[0, maximo]} tick={{ fontSize: 10, fill: 'var(--text-light)' }}
              label={{ value: 'Quadra observada (hm³)', position: 'insideBottom', offset: -8, fill: 'var(--text-light)', fontSize: 10 }} />
            <YAxis type="number" dataKey="previsto" name="Previsto" domain={[0, maximo]} tick={{ fontSize: 10, fill: 'var(--text-light)' }}
              label={{ value: 'Prevista (hm³)', angle: -90, position: 'insideLeft', fill: 'var(--text-light)', fontSize: 10 }} />
            <ZAxis range={[28, 28]} />
            <Tooltip content={<DicaValidacao />} />
            <ReferenceLine segment={[{ x: 0, y: 0 }, { x: maximo, y: maximo }]} stroke="var(--text-light)" strokeDasharray="5 4" />
            <Scatter data={d.pontos} fill="var(--orange)" fillOpacity={0.75} isAnimationActive={false} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <div style={{ fontSize: 10.5, color: 'var(--text-light)', marginTop: 4 }}>
        Linha tracejada: previsão igual ao observado. NSE igual a 1 é previsão perfeita; NSE igual ou menor que 0 indica que a média histórica prevê tão bem quanto o modelo.
      </div>
    </Card>
  )
}

function CenariosKnn({ apiUrl, acudeInicial }) {
  const base = apiBase(apiUrl)
  const [reservatorios, setReservatorios] = useState([])
  const [busca, setBusca] = useState('')
  const [listaRes, setListaRes] = useState([])
  const [reservatorio, setReservatorio] = useState('')
  const [mesEmissao, setMesEmissao] = useState(12)
  const [anoAlvo, setAnoAlvo] = useState('')
  const [k, setK] = useState('')
  const [calibrar, setCalibrar] = useState(false)
  const [conjunto, setConjunto] = useState('ambos')
  const [nCenarios, setNCenarios] = useState(1000)
  const [semente, setSemente] = useState(1)
  const [resultado, setResultado] = useState(null)
  const [carregando, setCarregando] = useState(false)
  const [erro, setErro] = useState('')
  const [volInicialPct, setVolInicialPct] = useState(50)
  const [demandaLps, setDemandaLps] = useState(100)
  const [volumePortal, setVolumePortal] = useState(null)
  const [buscandoVol, setBuscandoVol] = useState(false)
  const [simCenarios, setSimCenarios] = useState(null)
  const [simulandoCenarios, setSimulandoCenarios] = useState(false)
  const [erroSim, setErroSim] = useState('')

  useEffect(() => {
    fetch(`${base}/api/reservatorios`)
      .then(r => r.json())
      .then(lista => {
        setListaRes(lista)
        const nomes = [...new Set(lista.map(r => r.CORPO))].sort((a, b) => a.localeCompare(b, 'pt-BR'))
        setReservatorios(nomes)
        const inicial = nomes.includes(acudeInicial?.nome) ? acudeInicial.nome : (nomes.includes('Carnaubal') ? 'Carnaubal' : nomes[0])
        setReservatorio(inicial || '')
        setBusca(inicial || '')
      })
      .catch(() => setErro('Não foi possível carregar a lista de reservatórios.'))
  }, [base, acudeInicial])

  const resAtual = useMemo(() => listaRes.find(r => r.CORPO === reservatorio) || null, [listaRes, reservatorio])

  const filtrados = useMemo(() => reservatorios.filter(n => n.toLowerCase().includes(busca.toLowerCase())).slice(0, 40), [reservatorios, busca])

  async function prever() {
    setCarregando(true)
    setErro('')
    setSimCenarios(null)
    setErroSim('')
    try {
      const corpo = {
        reservatorio, mes_emissao: Number(mesEmissao), conjunto,
        n_cenarios: Number(nCenarios) || 1000, semente: Number(semente) || 1,
        incluir_cenarios: false, calibrar,
      }
      if (anoAlvo !== '') corpo.ano_alvo = Number(anoAlvo)
      if (!calibrar && k !== '') corpo.k = Number(k)
      const r = await fetch(`${base}/api/previsao-knn/cenarios`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(corpo),
      })
      const dados = await r.json().catch(() => ({}))
      if (!r.ok) {
        const det = dados.detail
        throw new Error(typeof det === 'string' ? det : (Array.isArray(det) ? det.map(d => d.msg).join(' ') : 'Falha na previsão.'))
      }
      setResultado(dados)
    } catch (e) {
      setResultado(null)
      setErro(e.message)
    } finally {
      setCarregando(false)
    }
  }

  async function buscarVolumeAtual() {
    if (!resAtual?.COD) return
    setBuscandoVol(true)
    setErroSim('')
    try {
      const r = await fetch(`${base}/api/previsao-knn/volume-atual/${encodeURIComponent(resAtual.COD)}`)
      const dados = await r.json().catch(() => ({}))
      if (!r.ok) throw new Error(dados.detail || 'Não foi possível obter o volume atual.')
      setVolumePortal(dados)
      if (dados.volume_percent !== null && dados.volume_percent !== undefined) {
        setVolInicialPct(Math.max(0, Math.min(100, Number(dados.volume_percent))))
      }
    } catch (e) {
      setErroSim(e.message)
    } finally {
      setBuscandoVol(false)
    }
  }

  async function simularNoAcude() {
    if (!resAtual || !resultado) return
    setSimulandoCenarios(true)
    setErroSim('')
    try {
      const cap = Number(resAtual.capacidade_hm3 || resAtual['CAPAC (m³)'] || 0)
      const pct = Math.max(0, Math.min(100, Number(volInicialPct) || 0))
      const corpo = {
        reservatorio,
        mes_emissao: Number(mesEmissao),
        conjunto,
        n_cenarios: Number(nCenarios) || 1000,
        semente: Number(semente) || 1,
        calibrar,
        reservatorios: [{
          nome: resAtual.CORPO,
          cod: String(resAtual.COD),
          capacidade: cap,
          est_evap: String(resAtual['Est. Evap.'] || ''),
          vol_inicial: cap * pct / 100,
          demanda: Math.max(0, Number(demandaLps) || 0) / 1000,
          gatilho: 0,
        }],
      }
      if (anoAlvo !== '') corpo.ano_alvo = Number(anoAlvo)
      if (!calibrar && k !== '') corpo.k = Number(k)
      const r = await fetch(`${base}/api/previsao-knn/simular`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(corpo),
      })
      const dados = await r.json().catch(() => ({}))
      if (!r.ok) throw new Error(typeof dados.detail === 'string' ? dados.detail : 'Falha ao simular cenários no reservatório.')
      setSimCenarios(dados.simulacao)
    } catch (e) {
      setErroSim(e.message)
    } finally {
      setSimulandoCenarios(false)
    }
  }

  const grafico = useMemo(() => {
    if (!resultado) return []
    const q = resultado.quantis_mensais
    const c = resultado.climatologia.quantis_mensais
    return resultado.meses.map((mes, i) => ({
      mes,
      faixa: [q.p10[i], q.p90[i]],
      mediana: q.p50[i],
      climFaixa: [c.p10[i], c.p90[i]],
      climMediana: c.p50[i],
      observado: resultado.observado ? resultado.observado[i] : null,
    }))
  }, [resultado])

  const quadra = resultado?.quantis_quadra
  const quadraClim = resultado?.climatologia?.quantis_quadra

  return (
    <div className="pc-layout">
      <aside className="cfg-painel" style={{ padding: '20px 18px 0' }}>
        <div className="cfg-cab">
          <div className="cfg-titulo">Configurar previsão</div>
          <div className="cfg-sub">Escolha o reservatório, o mês de emissão e os preditores, e gere os cenários da quadra chuvosa.</div>
        </div>
        <Field label="Reservatório">
          <div style={{ position: 'relative' }}>
            <Search size={13} aria-hidden="true" style={{ position: 'absolute', left: 10, top: 11, color: 'var(--text-light)' }} />
            <input value={busca} onChange={e => setBusca(e.target.value)} placeholder="Digite para buscar…" style={{ ...estiloControle, paddingLeft: 30 }} />
            {busca && busca !== reservatorio && filtrados.length > 0 && (
              <div style={{ position: 'absolute', zIndex: 20, left: 0, right: 0, top: 'calc(100% + 4px)', maxHeight: 220, overflow: 'auto', background: 'var(--card)', border: '1.5px solid var(--border)', borderRadius: 'var(--radius-xs)', boxShadow: 'var(--shadow)', padding: 4 }}>
                {filtrados.map(nome => (
                  <button key={nome} type="button" onClick={() => { setReservatorio(nome); setBusca(nome); setResultado(null); setVolumePortal(null); setSimCenarios(null) }}
                    style={{ display: 'block', width: '100%', textAlign: 'left', border: 0, background: 'transparent', color: 'var(--text)', padding: '7px 9px', borderRadius: 6, cursor: 'pointer', fontWeight: 800 }}>
                    {nome}
                  </button>
                ))}
              </div>
            )}
          </div>
        </Field>

        <div className="pc-section">
          <Field label="Mês de emissão" dica="Os preditores são as médias dos três meses anteriores à emissão.">
            <select value={mesEmissao} onChange={e => setMesEmissao(Number(e.target.value))} style={{ ...estiloControle, cursor: 'pointer' }}>
              {EMISSOES.map(o => <option key={o.mes} value={o.mes}>{o.rotulo}</option>)}
            </select>
          </Field>
          <Field label="Ano-alvo (quadra)" dica="Vazio: o ano mais recente com todos os preditores. Se o ano já está no histórico, ele é retirado antes da previsão.">
            <input type="number" value={anoAlvo} onChange={e => setAnoAlvo(e.target.value)} placeholder="automático" style={estiloControle} />
          </Field>
          <Field label="Preditores">
            <select value={conjunto} onChange={e => setConjunto(e.target.value)} style={{ ...estiloControle, cursor: 'pointer' }}>
              {Object.entries(NOMES_CONJUNTOS).map(([id, nome]) => <option key={id} value={id}>{nome}</option>)}
            </select>
          </Field>
        </div>

        <div className="pc-section">
          <label style={{ display: 'flex', alignItems: 'flex-start', gap: 8, fontSize: 12, color: 'var(--text-mid)', cursor: 'pointer', lineHeight: 1.4 }}>
            <input type="checkbox" checked={calibrar} onChange={e => setCalibrar(e.target.checked)} style={{ marginTop: 2 }} />
            <span><strong>Calibração automática (LOO-CV)</strong> — ajusta k, kernel e peso dos preditores para maximizar o CRPSS</span>
          </label>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 8 }}>
            <Field label="k">
              <input type="number" min="1" value={k} disabled={calibrar} onChange={e => setK(e.target.value)} placeholder={calibrar ? 'auto' : '√n'} style={{ ...estiloControle, opacity: calibrar ? 0.55 : 1 }} />
            </Field>
            <Field label="Cenários">
              <input type="number" min="10" max="10000" value={nCenarios} onChange={e => setNCenarios(e.target.value)} style={estiloControle} />
            </Field>
            <Field label="Semente">
              <input type="number" value={semente} onChange={e => setSemente(e.target.value)} style={estiloControle} />
            </Field>
          </div>
        </div>

        <div style={{ marginTop: 12, fontSize: 10.5, lineHeight: 1.45, color: 'var(--text-light)' }}>
          Reamostragem dos k anos mais parecidos (Lall e Sharma, 1996), com pesos 1/j. Cada cenário é a sequência mensal observada de um ano sorteado.
        </div>
        <div className="cfg-rodape">
          <button className="pc-btn" onClick={prever} disabled={carregando || !reservatorio}>
            {carregando ? <RefreshCw size={14} className="pc-spin" aria-hidden="true" /> : <Shuffle size={14} aria-hidden="true" />}
            {carregando ? 'Calculando…' : 'Gerar cenários'}
          </button>
        </div>
      </aside>

      <div className="cfg-conteudo" style={{ gap: 14 }}>
        {erro && <div role="alert" style={{ padding: '9px 13px', borderRadius: 'var(--radius-sm)', fontSize: 12, fontWeight: 800, background: 'var(--red-pale)', color: 'var(--red)' }}>{erro}</div>}
        {resultado?.aviso && <div style={{ padding: '9px 13px', borderRadius: 'var(--radius-sm)', fontSize: 12, fontWeight: 700, background: 'var(--orange-pale)', color: 'var(--orange-deep)' }}>{resultado.aviso}</div>}

        {!resultado && !erro && (
          <Card style={{ padding: 28, textAlign: 'center', color: 'var(--text-light)', fontSize: 12.5 }}>
            Escolha o reservatório, o mês de emissão e os preditores e clique em Gerar cenários.
          </Card>
        )}

        {resultado && (
          <>
            <div className="pc-metricas">
              <Metrica rotulo={`Quadra ${resultado.ano_alvo} prevista`} valor={`${fmt(quadra?.p50)} hm³`} sub={`P10–P90: ${fmt(quadra?.p10)} a ${fmt(quadra?.p90)} hm³`} />
              <Metrica rotulo="Climatologia da quadra" valor={`${fmt(quadraClim?.p50)} hm³`} sub={`P10–P90: ${fmt(quadraClim?.p10)} a ${fmt(quadraClim?.p90)} hm³`} />
              {resultado.quadra_observada !== null && <Metrica rotulo="Quadra observada" valor={`${fmt(resultado.quadra_observada)} hm³`} sub="ano retirado do histórico" />}
              <Metrica rotulo="Histórico" valor={`${resultado.historico.anos_usados} anos`} sub={`${resultado.historico.primeiro_ano}–${resultado.historico.ultimo_ano}; k = ${resultado.k}${resultado.pesos ? ` (${resultado.pesos})` : ''}${resultado.ponderar_preditores ? '; preditores ponderados' : ''}`} />
            </div>

            <Card style={{ padding: 16 }}>
              <div style={{ fontSize: 13, fontWeight: 900 }}>Afluência mensal prevista — {resultado.reservatorio}, emissão em {resultado.emissao}</div>
              <div style={{ fontSize: 11, color: 'var(--text-light)', marginTop: 2, marginBottom: 10 }}>
                Faixa laranja: 10% a 90% dos cenários, linha laranja: mediana. Azul: climatologia (todos os anos com o mesmo peso).
              </div>
              <div style={{ height: 330 }}>
                <ResponsiveContainer>
                  <ComposedChart data={grafico} margin={{ top: 6, right: 16, left: 0, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--grade)" />
                    <XAxis dataKey="mes" tick={{ fontSize: 10, fill: 'var(--text-light)' }} />
                    <YAxis tick={{ fontSize: 10, fill: 'var(--text-light)' }} label={{ value: 'hm³', angle: -90, position: 'insideLeft', fill: 'var(--text-light)', fontSize: 10 }} />
                    <Tooltip content={<Dica />} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Area type="linear" dataKey="climFaixa" name="Climatologia P10–P90" stroke="none" fill="var(--blue)" fillOpacity={0.12} isAnimationActive={false} />
                    <Area type="linear" dataKey="faixa" name="Previsão P10–P90" stroke="none" fill="var(--serie-2)" fillOpacity={0.28} isAnimationActive={false} />
                    <Line type="linear" dataKey="climMediana" name="Climatologia mediana" stroke="var(--blue)" strokeDasharray="5 4" strokeWidth={1.8} dot={false} isAnimationActive={false} />
                    <Line type="linear" dataKey="mediana" name="Previsão mediana" stroke="var(--serie-2)" strokeWidth={2.4} dot={{ r: 2.5 }} isAnimationActive={false} />
                    {resultado.observado && <Line type="linear" dataKey="observado" name="Observado" stroke="var(--teal)" strokeWidth={2} dot={{ r: 2.5 }} isAnimationActive={false} />}
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card style={{ padding: 16 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 10 }}>
                <div>
                  <div style={{ fontSize: 13, fontWeight: 900 }}>Projeção de volume no reservatório</div>
                  <div style={{ fontSize: 11, color: 'var(--text-light)' }}>
                    Simula o balanço hídrico com os {resultado.n_cenarios} cenários previstos a partir do volume inicial escolhido.
                  </div>
                </div>
                <button type="button" onClick={buscarVolumeAtual} disabled={buscandoVol || !resAtual?.COD}
                  style={{ display: 'inline-flex', alignItems: 'center', gap: 6, padding: '7px 11px', borderRadius: 8, border: '1.5px solid var(--border)', background: 'var(--card)', color: 'var(--orange-deep)', fontSize: 11.5, fontWeight: 700, cursor: 'pointer' }}>
                  <Droplets size={13} aria-hidden="true" /> {buscandoVol ? 'Consultando…' : 'Usar volume atual (Portal Hidrológico)'}
                </button>
              </div>
              {volumePortal && (
                <div role="status" aria-live="polite" style={{ fontSize: 11, color: 'var(--teal)', fontWeight: 700, marginBottom: 8 }}>
                  Leitura mais recente ({volumePortal.data}): {fmt(volumePortal.volume_percent, 2)}% ({fmt(volumePortal.volume_hm3, 2)} hm³ / {fmt(volumePortal.capacidade_hm3, 2)} hm³).
                </div>
              )}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 10, alignItems: 'end' }}>
                <Field label="Volume inicial (%)">
                  <input type="number" min="0" max="100" step="0.5" value={volInicialPct} onChange={e => setVolInicialPct(e.target.value)} style={estiloControle} />
                </Field>
                <Field label="Demanda (L/s)">
                  <input type="number" min="0" step="10" value={demandaLps} onChange={e => setDemandaLps(e.target.value)} style={estiloControle} />
                </Field>
                <button type="button" className="pc-btn" onClick={simularNoAcude} disabled={simulandoCenarios} style={{ minHeight: 38, padding: '0 16px', fontSize: 12.5 }}>
                  <Play size={13} aria-hidden="true" /> {simulandoCenarios ? 'Simulando…' : 'Simular cenários'}
                </button>
              </div>
              {erroSim && <div role="alert" style={{ marginTop: 8, fontSize: 11.5, color: 'var(--red)', fontWeight: 700 }}>{erroSim}</div>}
              {simCenarios?.previsao?.[0] && (() => {
                const sp = simCenarios.previsao[0]
                const sc = simCenarios.climatologia[0]
                const dadosVol = resultado.meses.map((mes, i) => ({
                  mes,
                  prevFaixa: [sp.quantis_volume_percentual.p10[i], sp.quantis_volume_percentual.p90[i]],
                  prevMed: sp.quantis_volume_percentual.p50[i],
                  climMed: sc.quantis_volume_percentual.p50[i],
                }))
                return (
                  <div style={{ marginTop: 14 }}>
                    <div className="pc-metricas" style={{ marginBottom: 12 }}>
                      <Metrica rotulo="Volume final previsto (P50)" valor={`${fmt(sp.quantis_volume_percentual.p50.at(-1), 1)}%`} sub={`P10–P90: ${fmt(sp.quantis_volume_percentual.p10.at(-1), 1)}% a ${fmt(sp.quantis_volume_percentual.p90.at(-1), 1)}%`} />
                      <Metrica rotulo="Probabilidade de falha" valor={`${fmt(sp.probabilidade_de_falha * 100, 1)}%`} sub={`Climatologia: ${fmt(sc.probabilidade_de_falha * 100, 1)}%`} />
                      <Metrica rotulo="Garantia média" valor={`${fmt(sp.garantia.media * 100, 1)}%`} sub={`Climatologia: ${fmt(sc.garantia.media * 100, 1)}%`} />
                    </div>
                    <div style={{ height: 240 }}>
                      <ResponsiveContainer>
                        <ComposedChart data={dadosVol} margin={{ top: 6, right: 16, left: 0, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="var(--grade)" />
                          <XAxis dataKey="mes" tick={{ fontSize: 10, fill: 'var(--text-light)' }} />
                          <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: 'var(--text-light)' }} label={{ value: '%', angle: -90, position: 'insideLeft', fill: 'var(--text-light)', fontSize: 10 }} />
                          <Tooltip content={<DicaVolume />} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Area type="linear" dataKey="prevFaixa" name="Volume previsto P10–P90 (%)" stroke="none" fill="var(--serie-2)" fillOpacity={0.25} isAnimationActive={false} />
                          <Line type="linear" dataKey="climMed" name="Climatologia P50 (%)" stroke="var(--blue)" strokeDasharray="5 4" strokeWidth={1.8} dot={false} isAnimationActive={false} />
                          <Line type="linear" dataKey="prevMed" name="Previsão P50 (%)" stroke="var(--serie-2)" strokeWidth={2.4} dot={{ r: 2.5 }} isAnimationActive={false} />
                        </ComposedChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )
              })()}
            </Card>

            {resultado.desempenho ? <Desempenho d={resultado.desempenho} /> : (
              <Card style={{ padding: 14, fontSize: 12, color: 'var(--text-mid)' }}>
                <b>Indicadores de desempenho indisponíveis.</b>{' '}
                {'desempenho' in resultado
                  ? (resultado.desempenho_erro || 'A validação não pôde ser calculada para esse histórico.')
                  : 'A API em uso não calcula os indicadores (NSE, R² e CRPSS): ela roda uma versão anterior do código. Reinicie o servidor da API (uvicorn) a partir da versão atual do repositório.'}
              </Card>
            )}

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: 14 }}>
              <Card style={{ padding: 16 }}>
                <div style={{ fontSize: 13, fontWeight: 900, marginBottom: 8 }}>Anos vizinhos</div>
                <table className="pc-table">
                  <thead><tr><th>Ordem</th><th>Ano</th><th>Distância</th><th>Peso</th></tr></thead>
                  <tbody>
                    {resultado.vizinhos.map((v, i) => (
                      <tr key={v.ano}><td>{i + 1}</td><td style={{ fontWeight: 800 }}>{v.ano}</td><td>{fmt(v.distancia, 2)}</td><td>{fmt(v.peso * 100, 1)}%</td></tr>
                    ))}
                  </tbody>
                </table>
              </Card>
              <Card style={{ padding: 16 }}>
                <div style={{ fontSize: 13, fontWeight: 900, marginBottom: 8 }}>Estado no mês de emissão</div>
                <table className="pc-table">
                  <thead><tr><th>Preditor</th><th>Valor</th><th>Padronizado</th></tr></thead>
                  <tbody>
                    {resultado.preditores.map(p => (
                      <tr key={p.nome}><td title={p.descricao}>{p.descricao}</td><td>{fmt(p.valor_atual, 2)}</td><td>{fmt(p.padronizado, 2)}</td></tr>
                    ))}
                  </tbody>
                </table>
                <div style={{ fontSize: 10.5, color: 'var(--text-light)', marginTop: 8 }}>
                  Índices calculados da ERSST v5 (NOAA), anomalias em relação a 1991–2020.
                </div>
              </Card>
            </div>
          </>
        )}
      </div>
    </div>
  )
}

export default function PainelPrevisao({ apiUrl, acudeInicial, darkMode = false }) {
  return (
    <div className={`pc-root ${darkMode ? 'pc-dark' : ''}`} style={{ minHeight: '100vh' }}>
      <style>{ESTILO}</style>
      <div className="mod-topo">
        <div style={{ display: 'flex', alignItems: 'center', gap: 9, marginBottom: 4 }}>
          <CloudRain size={22} color="var(--orange)" aria-hidden="true" />
          <h1 style={{ margin: 0, fontSize: 19, fontWeight: 900 }}>Cenários de afluência da quadra chuvosa</h1>
        </div>
        <p style={{ margin: 0, color: 'var(--text-light)', fontSize: 11.5 }}>
          Previsão por reamostragem dos anos com estado climático mais parecido, com a climatologia como referência.
        </p>
      </div>
      <CenariosKnn apiUrl={apiUrl} acudeInicial={acudeInicial} />
    </div>
  )
}
