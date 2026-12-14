# Sistema de Suporte à Decisão

Sistema web para simulação de balanço hídrico e otimização de níveis meta de reservatórios. A aplicação reúne, em uma única interface, o simulador histórico e o otimizador por séries históricas, permitindo calcular curvas de operação e aplicá-las diretamente no simulador.

## Funcionalidades

- Simulação mensal de reservatórios com afluência, evaporação, demanda, vertimento e falhas.
- Carregamento de hidrossistemas pré-configurados.
- Operação individual, em série ou em paralelo.
- Otimização de níveis meta com curvas de Alerta, Seca e Seca Severa.
- Dois métodos de otimização: PSO (atinge as garantias requeridas de cada nível) e NSGA-II multiobjetivo (fronteira de Pareto entre segurança, em meses sem falha, e água entregue).
- Aplicação das curvas otimizadas diretamente no simulador.
- Gráficos com faixas de criticidade hídrica.
- Tabelas de permanência, volumes históricos e resultados mensais.
- Exportação dos resultados da otimização em CSV e planilha Excel.
- Modo claro e modo escuro no topo da aplicação.
- Indicadores de desempenho de confiabilidade, resiliência e vulnerabilidade (Hashimoto, Stedinger e Loucks, 1982).
- Indicadores do sistema: falha da demanda conjunta (modo Paralelo) e meses/volume transferido (modo Série).
- Cenários hidrológicos: série histórica, fatores fixos ou personalizados de afluência, seca repetida e reamostragem anual com semente.
- Comparação lado a lado de dois cenários (fixe um resultado e simule outro).
- Salvar e abrir a configuração da simulação em arquivo JSON.
- Marcação dos meses com falha e dos períodos com racionamento no gráfico de volume.
- Validação dos campos com mensagens em português, no formulário e na API.
- Cenários de afluência da quadra chuvosa (fevereiro a maio) por reamostragem k-NN condicionada a índices climáticos, com climatologia de referência e simulação do reservatório com os cenários.

As opções novas vêm desligadas por padrão: com os valores padrão, o simulador reproduz exatamente os resultados da versão usada no TCC.

## Estrutura do Projeto

```text
Sistema-Hidrico-Unificado/
├── backend/
│   ├── main.py               # API (FastAPI) e acesso ao banco
│   ├── simulador.py          # motor de balanço hídrico e indicadores
│   ├── optimizer_engine.py   # otimizador de níveis meta (PSO)
│   ├── otimizador_pareto.py  # otimização multiobjetivo (NSGA-II)
│   ├── previsao_knn.py       # previsão k-NN (funções puras, só NumPy)
│   ├── previsao_knn_api.py   # rotas /api/previsao-knn
│   ├── scripts/              # índices climáticos e validação da previsão
│   ├── resultados/           # saídas dos scripts de validação
│   ├── banco_site.db         # séries de vazões, evaporação e CAV
│   ├── test_*.py             # testes automatizados
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── public/
│   │   └── favicon.svg
│   ├── src/
│   └── package.json
├── LICENSE
└── README.md
```

## Como Usar

### Simulador

1. Abra a aplicação no navegador.
2. Entre na aba **Simulador**.
3. Escolha um hidrossistema pré-configurado ou selecione reservatórios manualmente.
4. Ajuste volume inicial, demanda, período e modo de operação.
5. Clique em **Gerar Simulação**.
6. Analise os gráficos, tabelas e indicadores de atendimento.

### Otimizador

1. Entre na aba **Otimizador**.
2. Escolha o reservatório ou hidrossistema.
3. Configure período histórico, mês inicial, demandas e permanências desejadas.
4. Escolha o método:
   - **Garantias (PSO)**: informe a garantia requerida de cada nível; o PSO procura as curvas que chegam mais perto delas.
   - **Pareto (NSGA-II)**: não pede garantias. O algoritmo busca ao mesmo tempo o menor número de meses com falha (segurança) e o maior volume de água entregue, e devolve a fronteira de Pareto: o conjunto de curvas em que não dá para melhorar um objetivo sem piorar o outro.
     O **critério da água entregue** pode ser **Racionamento gradual** (padrão), que minimiza o déficit quadrático e por isso prefere cortes pequenos e escalonados (faixas mais largas), ou **Volume total**, que maximiza o volume entregue e tende a ir direto do atendimento pleno ao nível mais severo.
     A **largura mínima de cada nível** (padrão 5% do volume) impõe uma distância mínima entre curvas vizinhas em todos os meses; sem ela, o algoritmo tende a espremer os níveis intermediários, porque passar direto do atendimento pleno ao racionamento mais severo quase não piora os dois objetivos.
5. Execute a otimização.
6. No NSGA-II, escolha uma solução no gráfico da fronteira ou nos atalhos **Segurança total** (sem falhas, com a maior entrega possível), **Equilíbrio** (ponto de joelho) e **Máxima entrega**. O ponto **Sem níveis meta** mostra a operação sem racionamento, como referência.
7. Analise as curvas de Alerta, Seca e Seca Severa.
8. Use as opções de exportação para salvar os resultados (no NSGA-II, o Excel traz também a tabela da fronteira).

### Cenários da quadra chuvosa (k-NN)

Aba **Previsão → Cenários da quadra (k-NN)**. O método é a reamostragem dos k vizinhos mais próximos de Lall e Sharma (1996, doi:10.1029/95WR02966), como em Souza Filho e Lall (2003, doi:10.1029/2002WR001373):

- **Vetor de estado:** médias dos três meses anteriores à emissão do Niño 3.4 e do gradiente do Atlântico (TNA − TSA) e, opcionalmente, a afluência da quadra do ano anterior (em logaritmo).
- **Distância e pesos:** distância euclidiana entre variáveis padronizadas com o histórico; k = arredondamento de √n; peso do vizinho j igual a (1/j) / Σ(1/i).
- **Cenários:** sequências mensais observadas dos anos sorteados (padrão 1.000, semente 1), do mês de emissão até dezembro do ano-alvo, sem interpolação. A climatologia usa todos os anos com o mesmo peso.

Os índices vêm da tabela `indices_climaticos`, preenchida pelo script abaixo, que baixa a grade ERSST v5 da NOAA e calcula Niño 3.4, TNA e TSA (anomalias em relação a 1991–2020). A API não baixa dados durante as requisições.

```bash
cd backend
python scripts/atualizar_indices_noaa.py --inicio 1900 --conferir   # atualiza a tabela e confere com a NOAA PSL
python scripts/validar_previsao_knn.py                              # validação deixando um ano de fora
```

A validação grava em `backend/resultados/previsao_knn/` um CSV por reservatório:

- **Métricas:** CRPS, CRPSS em relação à climatologia e área sob a curva ROC do tercil inferior.
- **Combinações:** emissões de outubro a janeiro, k em {√n − 2, √n, √n + 2}, quatro conjuntos de preditores, períodos 1912–2021 e 1951–2021, e alvos quadra (fevereiro a maio) e ano civil.

Rotas: `GET /api/previsao-knn/opcoes`, `POST /api/previsao-knn/cenarios` e `POST /api/previsao-knn/simular`. A última roda o simulador com os cenários no lugar da série histórica e devolve os quantis do volume armazenado e a garantia de cada cenário.

### Aplicar Curvas no Simulador

1. Rode uma otimização.
2. Clique em **Aplicar no Simulador**.
3. A aplicação volta para o simulador com as curvas carregadas.
4. Execute a simulação para avaliar o comportamento do sistema com os níveis meta otimizados.

## Como Rodar Localmente

### Pré-requisitos

- Python 3.10 ou superior.
- Node.js 18 ou superior.
- npm.

### 1. Clonar o Repositório

```bash
git clone https://github.com/Mateuskkkkk/Sistema-de-Suporte-a-Decisao.git
cd Sistema-de-Suporte-a-Decisao
```

Se o repositório local estiver com o nome `Sistema-Hidrico-Unificado`, entre nessa pasta normalmente:

```bash
cd Sistema-Hidrico-Unificado
```

### 2. Criar e Preparar o Ambiente Python

No Windows:

```bash
python -m venv .venv
.\.venv\Scripts\python -m pip install -r backend\requirements.txt
```

### 3. Rodar o Backend

```bash
cd backend
..\.venv\Scripts\python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

A API ficará disponível em:

```text
http://127.0.0.1:8000
```

### 4. Rodar o Frontend

Em outro terminal:

```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

A interface ficará disponível em:

```text
http://127.0.0.1:5173
```

### 5. Rodar os Testes

```bash
cd backend
python -m unittest discover -p "test_*.py"
```

Os testes incluem os resultados de referência do TCC (por exemplo, 142 meses de falha em Mundaú e 257 meses de transferência em Fogareiro–Quixeramobim).

## Variáveis de Ambiente do Backend

- `BANCO_SITE_DB`: caminho alternativo para o banco SQLite (padrão: `backend/banco_site.db`, independente da pasta de onde o servidor é iniciado).
- `CORS_ORIGINS`: lista de origens permitidas separadas por vírgula, por exemplo `https://meu-site.com`. Sem ela, qualquer origem é aceita, sem credenciais.

## Versão Desktop

Os pacotes prontos para Windows, macOS e Linux (sem precisar instalar Python ou Node.js) estão disponíveis na aba [Releases](https://github.com/Mateuskkkkk/Sistema-de-Suporte-a-Decisao/releases). Para gerar localmente, veja [desktop/README.md](desktop/README.md).

## Configuração da API no Frontend

O frontend lê a variável `VITE_API_URL`. Para desenvolvimento local, use:

```env
VITE_API_URL=http://127.0.0.1:8000
```

Você pode criar um arquivo `frontend/.env` com esse conteúdo. Em produção, substitua pelo endereço público da API, por exemplo:

```env
VITE_API_URL=https://sua-api.onrender.com
```

## Licença

Este projeto está licenciado sob a **Apache License 2.0**. Consulte o arquivo [LICENSE](LICENSE) para mais detalhes.

## Citação Acadêmica

Caso este sistema seja utilizado em trabalhos, artigos, relatórios ou pesquisas, recomenda-se citar o repositório e o autor do projeto. Uma forma simples de citação é:

```text
MARTINS, F. M. B. . Sistema de Suporte à Decisão: simulador de balanço hídrico e otimizador de níveis meta. GitHub, 2026. Disponível em: https://github.com/Mateuskkkkk/Sistema-de-Suporte-a-Decisao. Acesso em: x xxx. xxxx.
```
