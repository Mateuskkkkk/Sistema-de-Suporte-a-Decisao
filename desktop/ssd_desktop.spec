# Especificação do PyInstaller para a versão desktop.
# Uso (na raiz do repositório):  pyinstaller desktop/ssd_desktop.spec --noconfirm
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

raiz = Path(SPECPATH).parent

datas = [
    (str(raiz / "frontend" / "dist"), "frontend/dist"),
    (str(raiz / "backend" / "banco_site.db"), "backend"),
    (str(raiz / "backend" / "data" / "coordenadas_acudes.csv"), "backend/data"),
]
binaries = []
hiddenimports = [
    "main", "simulador", "optimizer_engine", "otimizador_pareto", "otimizador_multi",
    "previsao_knn", "previsao_knn_api", "importacao_personalizada", "relatorio_pdf",
    "uvicorn.logging",
    "uvicorn.loops", "uvicorn.loops.auto", "uvicorn.loops.asyncio",
    "uvicorn.protocols", "uvicorn.protocols.http", "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets", "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan", "uvicorn.lifespan.on", "uvicorn.lifespan.off",
]

# pacotes com bibliotecas nativas, metadados ou arquivos de dados que precisam ir inteiros
for pacote in ["pyswarms", "pymoo", "moocore", "webview"]:
    d, b, h = collect_all(pacote)
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    [str(raiz / "desktop" / "ssd_desktop.py")],
    pathex=[str(raiz / "backend")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "IPython", "pytest", "notebook", "jupyter"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SSD-Reservatorios",
    console=sys.platform.startswith("linux"),  # sem janela de terminal no Windows e macOS
    icon=str(raiz / "desktop" / "icone.ico") if (raiz / "desktop" / "icone.ico").exists() else None,
)

# pasta única (onedir): abre bem mais rápido que um .exe único, que precisaria
# extrair todas as bibliotecas a cada execução
coll = COLLECT(exe, a.binaries, a.datas, name="SSD-Reservatorios")

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="SSD-Reservatorios.app",
        icon=str(raiz / "desktop" / "icone.icns") if (raiz / "desktop" / "icone.icns").exists() else None,
        bundle_identifier="br.ufc.ssd-reservatorios",
    )
