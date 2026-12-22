import { Suspense, lazy, useEffect, useRef, useState } from 'react'
import { CloudRain, Droplets, Map as MapaIcone, Moon, SlidersHorizontal, Sun, Waves } from 'lucide-react'
import Inicio from './Inicio'
import ChartExportMenu from './components/ChartExportMenu'
import { CSS_CONFIG, VARS_ESCURO } from './tema'

const SimuladorHidrico = lazy(() => import('./Simulador'))
const OtimizadorMeta = lazy(() => import('./OtimizadorMeta'))
const PrevisaoVazoes = lazy(() => import('./PrevisaoVazoes'))
const PainelPrevisao = lazy(() => import('./PrevisaoCenarios'))

// Módulos da barra lateral, na ordem de uso.
const MODULOS = [
  { id: 'inicio', rotulo: 'Início', desc: 'Mapa dos 155 açudes', Icone: MapaIcone },
  { id: 'simulador', rotulo: 'Simulador', desc: 'Balanço hídrico mensal', Icone: Waves },
  { id: 'otimizador', rotulo: 'Otimizador', desc: 'Curvas-guia (níveis meta)', Icone: SlidersHorizontal },
  { id: 'vazoes', rotulo: 'Vazões', desc: 'Vazões de garantia', Icone: Droplets },
  { id: 'previsao', rotulo: 'Previsão', desc: 'Cenários da quadra chuvosa', Icone: CloudRain },
]

const ESTILO_APP = `
.app-shell{--bg:#f4f7fa;--orange:#0369a1;--orange-pale:#e0f2fe;--orange-deep:#075985;--text:#0f172a;--text-light:#5b6b7d;--border:#dbe3ea;--card:#ffffff;
  --lateral:#0b2a45;--lateral-2:#123a5c;--lateral-texto:#c9d8e6;--lateral-fraco:#8aa4bc;--lateral-ativo:rgba(56,189,248,.16);--lateral-acento:#38bdf8;
  display:flex;min-height:100vh;background:var(--bg);color:var(--text);font-family:'Fira Sans',sans-serif}
.app-shell.app-dark{${VARS_ESCURO};--lateral:#08111f;--lateral-2:#13203a;--lateral-texto:#c3cfdc;--lateral-fraco:#7f91a8;--lateral-ativo:rgba(56,189,248,.14);--lateral-acento:#38bdf8}
.app-lateral{position:sticky;top:0;height:100vh;width:236px;flex:0 0 236px;display:flex;flex-direction:column;gap:6px;padding:18px 12px 14px;background:var(--lateral);color:var(--lateral-texto);border-right:1px solid rgba(255,255,255,.06);z-index:30}
.app-marca{display:flex;align-items:center;gap:10px;padding:2px 6px 16px;border-bottom:1px solid rgba(255,255,255,.08);margin-bottom:8px}
.brand-icon{width:38px;height:38px;border-radius:10px;display:flex;align-items:center;justify-content:center;background:#f0f9ff;flex:0 0 auto}
.app-nome{font-size:15px;font-weight:800;color:#fff;letter-spacing:.2px}
.app-subtitulo{font-size:11px;color:var(--lateral-fraco);margin-top:2px}
.app-secao{font-size:10.5px;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;color:var(--lateral-fraco);padding:6px 10px 4px}
.app-nav{display:flex;flex-direction:column;gap:3px}
.app-item{position:relative;display:flex;align-items:center;gap:11px;width:100%;min-height:48px;padding:8px 10px;border:0;border-radius:8px;background:transparent;color:var(--lateral-texto);text-align:left;cursor:pointer;transition:background .18s,color .18s}
.app-item:hover{background:var(--lateral-2);color:#fff}
.app-item.ativo{background:var(--lateral-ativo);color:#fff}
.app-item.ativo::before{content:'';position:absolute;left:-12px;top:10px;bottom:10px;width:3px;border-radius:0 3px 3px 0;background:var(--lateral-acento)}
.app-item.ativo svg{color:var(--lateral-acento)}
.app-item-texto{display:flex;flex-direction:column;min-width:0}
.app-item-rotulo{font-size:13.5px;font-weight:700}
.app-item-desc{font-size:11px;color:var(--lateral-fraco);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.app-item.ativo .app-item-desc{color:#a9cbe4}
.app-rodape{margin-top:auto;display:flex;flex-direction:column;gap:10px;padding:12px 4px 0;border-top:1px solid rgba(255,255,255,.08)}
.theme-btn{display:inline-flex;align-items:center;justify-content:center;gap:8px;width:100%;min-height:40px;border:1px solid rgba(255,255,255,.16);border-radius:8px;background:transparent;color:var(--lateral-texto);font-size:12.5px;font-weight:700;cursor:pointer;transition:background .18s,color .18s}
.theme-btn:hover{background:var(--lateral-2);color:#fff}
.app-conteudo{flex:1 1 auto;min-width:0}
.app-shell button:focus-visible{outline:2px solid var(--lateral-acento);outline-offset:2px}
@media (max-width:860px){
  .app-shell{flex-direction:column}
  .app-lateral{position:sticky;top:0;height:auto;width:100%;flex:0 0 auto;flex-direction:row;align-items:center;gap:6px;padding:6px 8px}
  .app-marca{border:0;margin:0;padding:0}.app-nome,.app-subtitulo,.app-secao,.app-item-desc{display:none}
  .app-nav{flex-direction:row;flex:1 1 auto;min-width:0;overflow-x:auto;scrollbar-width:none;-ms-overflow-style:none;gap:2px}
  .app-nav::-webkit-scrollbar{display:none}
  .app-item{min-height:40px;width:auto;flex:0 0 auto;padding:6px 9px;gap:5px}
  .app-item.ativo::before{left:6px;right:6px;top:auto;bottom:0;width:auto;height:3px;border-radius:3px 3px 0 0}
  .app-rodape{margin:0;padding:0;border:0}.theme-btn{width:38px;min-height:38px;padding:0}.theme-rotulo{display:none}
}
@media (max-width:560px){
  .app-marca{display:none}
  .app-item{flex:1 1 0;flex-direction:column;justify-content:center;align-items:center;gap:2px;padding:5px 2px;min-height:44px}
  .app-item-rotulo{font-size:10.5px;line-height:1.1;text-align:center}
}`

// Campos em que o valor é selecionado ao receber o foco, para que o usuário
// digite o novo valor sem precisar apagar o anterior.
const TIPOS_SELECIONAVEIS = new Set(['text', 'number', 'search', 'email', 'tel', 'url'])

export default function App() {
  const [view, setView] = useState('inicio')
  // reservatório escolhido no mapa da tela inicial, pré-selecionado no módulo aberto
  const [acudeInicial, setAcudeInicial] = useState(null)
  const [curvasOtimizadas, setCurvasOtimizadas] = useState(null)
  const [darkMode, setDarkMode] = useState(() => {
    try { return localStorage.getItem('ssd_dark_mode') === '1' } catch { return false }
  })

  useEffect(() => {
    document.documentElement.style.colorScheme = darkMode ? 'dark' : 'light'
    const meta = document.querySelector('meta[name="theme-color"]')
    if (meta) meta.setAttribute('content', darkMode ? '#0b1220' : '#f4f7fa')
    try { localStorage.setItem('ssd_dark_mode', darkMode ? '1' : '0') } catch { /* ignore */ }
  }, [darkMode])
  // na versão desktop a interface e a API ficam no mesmo endereço
  const apiUrl = import.meta.env.MODE === 'desktop' ? '.' : import.meta.env.VITE_API_URL
  const campoSelecionado = useRef(null)

  const selecionarAoFocar = e => {
    const el = e.target
    if (el.tagName !== 'INPUT' || !TIPOS_SELECIONAVEIS.has(el.type) || el.readOnly) return
    el.select()
    campoSelecionado.current = el
  }
  // o clique que deu o foco terminaria desfazendo a seleção ao soltar o botão
  const manterSelecao = e => {
    if (campoSelecionado.current !== e.target) return
    e.preventDefault()
    campoSelecionado.current = null
  }
  const liberarSelecao = () => { campoSelecionado.current = null }

  // altura do cabeçalho fixo do módulo ativo, usada pelos painéis que também ficam fixos
  useEffect(() => {
    const raiz = document.documentElement
    let obsResize = null
    let obsMut = null
    let alvoAtual = null
    const medir = () => {
      const el = document.querySelector('.mod-topo')
      const fixo = el && getComputedStyle(el).position === 'sticky'
      raiz.style.setProperty('--topo-h', fixo ? `${el.offsetHeight}px` : '0px')
      if (el && el !== alvoAtual && 'ResizeObserver' in window) {
        obsResize?.disconnect()
        obsResize = new ResizeObserver(medir)
        obsResize.observe(el)
        alvoAtual = el
      }
    }
    const quadro = requestAnimationFrame(medir)
    const conteudo = document.querySelector('.app-conteudo')
    if (conteudo && 'MutationObserver' in window) {
      obsMut = new MutationObserver(medir)
      obsMut.observe(conteudo, { childList: true, subtree: true })
    }
    window.addEventListener('resize', medir)
    return () => {
      cancelAnimationFrame(quadro)
      obsResize?.disconnect()
      obsMut?.disconnect()
      window.removeEventListener('resize', medir)
    }
  }, [view])

  return (
    <div className={`app-shell ${darkMode ? 'app-dark' : ''}`}
      onFocus={selecionarAoFocar} onMouseUp={manterSelecao} onKeyDown={liberarSelecao} onBlur={liberarSelecao}>
      <a href="#conteudo" className="skip-link">Pular para o conteúdo principal</a>
      <style>{ESTILO_APP + CSS_CONFIG}</style>
      <aside className="app-lateral" aria-label="Navegação principal">
        <div className="app-marca">
          <span className="brand-icon">
            <img src="/favicon.svg" alt="" aria-hidden="true" style={{ width: 26, height: 26, display: 'block' }} />
          </span>
          <div style={{ minWidth: 0 }}>
            <div className="app-nome">SSD Reservatórios</div>
            <div className="app-subtitulo">Operação de açudes · CE</div>
          </div>
        </div>
        <div className="app-secao">Módulos</div>
        <nav aria-label="Módulos do sistema" className="app-nav">
          {MODULOS.map(({ id, rotulo, desc, Icone }) => (
            <button
              key={id}
              className={`app-item${view === id ? ' ativo' : ''}`}
              aria-current={view === id ? 'page' : undefined}
              onClick={() => { setAcudeInicial(null); setView(id) }}
            >
              <Icone size={18} aria-hidden="true" />
              <span className="app-item-texto">
                <span className="app-item-rotulo">{rotulo}</span>
                <span className="app-item-desc">{desc}</span>
              </span>
            </button>
          ))}
        </nav>
        <div className="app-rodape">
          <button className="theme-btn" aria-pressed={darkMode} aria-label={darkMode ? 'Modo Claro' : 'Modo Escuro'} onClick={() => setDarkMode(v => !v)}>
            {darkMode ? <Sun size={15} aria-hidden="true" /> : <Moon size={15} aria-hidden="true" />}
            <span className="theme-rotulo">{darkMode ? 'Modo Claro' : 'Modo Escuro'}</span>
          </button>
        </div>
      </aside>
      <main id="conteudo" className="app-conteudo">

      <div key={view} className="app-transicao">
      <Suspense fallback={<div style={{ padding: '48px 26px', color: 'var(--text-light)', fontSize: 13 }}>Carregando módulo…</div>}>
      {view === 'inicio' ? (
        <Inicio
          apiUrl={apiUrl}
          darkMode={darkMode}
          onAbrirModulo={(modulo, acude) => {
            setAcudeInicial({ ...acude, id: Date.now() })
            setView(modulo)
          }}
        />
      ) : view === 'simulador' ? (
        <SimuladorHidrico
          apiUrl={apiUrl}
          acudeInicial={acudeInicial}
          curvasOtimizadas={curvasOtimizadas}
          darkMode={darkMode}
          onOpenOtimizador={() => setView('otimizador')}
        />
      ) : view === 'otimizador' ? (
        <OtimizadorMeta
          apiUrl={apiUrl}
          acudeInicial={acudeInicial}
          darkMode={darkMode}
          onApplyCurvas={(payload) => {
            setAcudeInicial(null)
            setCurvasOtimizadas(payload)
            setView('simulador')
          }}
        />
      ) : view === 'vazoes' ? (
        <PrevisaoVazoes apiUrl={apiUrl} acudeInicial={acudeInicial} darkMode={darkMode} mode="qxx" />
      ) : (
        <PainelPrevisao apiUrl={apiUrl} acudeInicial={acudeInicial} darkMode={darkMode} />
      )}
      </Suspense>
      </div>
      </main>
      <ChartExportMenu />
    </div>
  )
}
