// Cores do modo escuro, compartilhadas por todas as telas.
//
// Em vez de preto puro, o fundo usa camadas de azul-ardósia: página, cartão e
// campos têm tons próprios, o que separa as áreas sem depender de bordas fortes.
// As cores das séries dos gráficos foram escolhidas para fundo escuro: são
// distinguíveis entre si (inclusive com daltonismo) e têm contraste ≥ 3:1 sobre
// o cartão. Os estados de seca mantêm o significado do modo claro.
export const VARS_ESCURO = [
  'color-scheme:dark',
  '--bg:#0b1220', '--card:#111a2b', '--card-2:#172236', '--campo:#0e1626',
  '--text:#e6edf5', '--text-mid:#c3cfdc', '--text-light:#93a4b8',
  '--border:#26344a', '--border-light:#1b2638', '--grade:#223047',
  '--orange:#38bdf8', '--orange-light:#7dd3fc', '--orange-deep:#7dd3fc',
  '--orange-pale:#0c2a40', '--orange-glow:rgba(56,189,248,.22)',
  '--teal:#35bfa9', '--teal-pale:#12302b',
  '--blue:#71a9f2', '--blue-light:#93bdf5', '--blue-pale:#172840',
  '--red:#f07170', '--red-pale:#3b1c1c',
  '--yellow:#f2bd3a', '--yellow-pale:#372c12',
  '--serie-1:#3987e5', '--serie-2:#d95926', '--serie-3:#199e70', '--serie-4:#9085e9',
  '--faixa-normal:#35bfa9', '--faixa-alerta:#f2bd3a', '--faixa-seca:#ec835a', '--faixa-severa:#ea5f5e', '--faixa-colapso:#c23c3c',
  '--sucesso:#3ccf8e', '--erro:#f07170',
  '--shadow-sm:0 1px 3px rgba(0,0,0,.45)', '--shadow:0 6px 24px rgba(0,0,0,.40)',
].join(';')

// Regras comuns do modo escuro para uma raiz de tela (ex.: '.sim-root.app-dark').
export function cssEscuro(raiz) {
  return `${raiz}{${VARS_ESCURO}}
${raiz} input,${raiz} select,${raiz} textarea{background:var(--campo)!important;color:var(--text)!important;border-color:var(--border)!important}
${raiz} input::placeholder{color:#7c8aa0}
${raiz} option{background:var(--card);color:var(--text)}
${raiz} .recharts-default-tooltip{background:var(--card-2)!important;border-color:var(--border)!important;color:var(--text)!important;box-shadow:var(--shadow)}
${raiz} ::-webkit-scrollbar-thumb{background:#33445c}`
}

// Painéis de configuração: aparência comum às abas (cabeçalho, rótulos,
// campos e botão principal). Injetado uma vez pelo App.
export const CSS_CONFIG = `
.cfg-cab{margin:0 0 14px;padding-bottom:12px;border-bottom:1px solid var(--border)}
.cfg-titulo{font-size:15.5px;font-weight:800;color:var(--text)}
.cfg-sub{font-size:11.5px;color:var(--text-light);margin-top:3px;line-height:1.45}
.cfg-sub strong{color:var(--orange-deep)}
.cfg-rotulo{font-size:12px;font-weight:600;color:var(--text-mid);letter-spacing:0;text-transform:none}
.cfg-campo{width:100%;min-height:38px;border:1px solid var(--border);border-radius:8px;background:var(--campo);color:var(--text);padding:8px 11px;font:500 13px 'Fira Sans',sans-serif;outline:none;transition:border-color .15s,box-shadow .15s}
.cfg-campo:focus{border-color:var(--orange);box-shadow:0 0 0 3px rgba(3,105,161,.16)}
.cfg-acao{display:inline-flex;align-items:center;justify-content:center;gap:8px;width:100%;min-height:44px;border:0;border-radius:8px;background:var(--orange);color:#fff;font:700 13.5px 'Fira Sans',sans-serif;cursor:pointer;transition:background .18s}
.cfg-acao:hover:not(:disabled){background:var(--orange-deep)}
.cfg-acao:disabled{background:var(--border);color:var(--text-light);cursor:not-allowed}
.app-dark .cfg-acao:not(:disabled){color:#082f49}
.app-shell{--campo:#f8fafc}
/* cabeçalho de cada módulo fixo no topo ao rolar (no computador); a altura vai para --topo-h */
.mod-topo{position:sticky;top:0;z-index:16;margin:0;padding:16px 26px 12px;background:var(--bg);border-bottom:1px solid var(--border)}
.sim-header.mod-topo{margin:0;padding:16px 26px 12px}
/* painel lateral de configuração acoplado do cabeçalho até a base da janela */
.cfg-painel{position:sticky;top:var(--topo-h,0px);height:calc(100vh - var(--topo-h,0px));max-height:calc(100vh - var(--topo-h,0px));display:flex;flex-direction:column;background:var(--card);border:0;border-right:1px solid var(--border);border-radius:0;box-shadow:none;overflow-y:auto;overscroll-behavior:contain}
.cfg-painel>*{flex-shrink:0}
.cfg-conteudo{padding:16px 26px 48px;display:flex;flex-direction:column;gap:12px;min-width:0}
@media (max-width:920px){.cfg-painel{position:static;height:auto;max-height:none;overflow:visible;border-right:0;border-bottom:1px solid var(--border)}.cfg-conteudo{padding:14px 12px 36px}}
@media (max-width:860px){.mod-topo{position:static;border-bottom:0}}
/* transições curtas: só opacidade e deslocamento, que o navegador anima sem recalcular o layout.
   fill-mode backwards: ao terminar, nenhum transform fica aplicado (não interfere em elementos fixos). */
@keyframes cfgEntrar{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
@keyframes cfgSurgir{from{opacity:0}to{opacity:1}}
.app-transicao{animation:cfgEntrar .2s cubic-bezier(.2,.7,.3,1) backwards}
.aba-transicao{display:flex;flex-direction:column;gap:12px;min-width:0;animation:cfgSurgir .15s ease-out backwards}
/* rodapé com o botão de executar: fica sempre visível na base do painel lateral */
.cfg-rodape{position:sticky;bottom:0;z-index:3;margin:auto -18px 0;padding:12px 18px 16px;background:var(--card);border-top:1px solid var(--border);border-radius:0}
.cfg-painel>*:has(+.cfg-rodape){margin-bottom:16px}
.exp-wrap{position:relative;display:inline-flex}
.exp-menu{position:absolute;right:0;top:calc(100% + 5px);min-width:190px;z-index:40;background:var(--card);border:1.5px solid var(--border);border-radius:10px;padding:5px;box-shadow:var(--shadow-lg,0 8px 28px rgba(15,23,42,.18));display:flex;flex-direction:column;gap:2px}
.exp-item{display:flex;align-items:center;gap:8px;width:100%;padding:8px 10px;border:0;border-radius:7px;background:transparent;color:var(--text);font-size:12px;font-weight:600;text-align:left;cursor:pointer;transition:background-color .14s,color .14s}
.exp-item:hover:not(:disabled){background:var(--orange-pale);color:var(--orange)}
.exp-item:disabled{opacity:.5;cursor:not-allowed}
`
