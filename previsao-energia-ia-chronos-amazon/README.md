# ⚡ Previsão *Zero-Shot* e Guiada por Texto com **Amazon Chronos-3** vs. Gerações Anteriores (`Chronos-2`, `Bolt`, `T5`) e Modelos Clássicos

<div align="center">

<img src="https://raw.githubusercontent.com/amazon-science/chronos-forecasting/main/figures/chronos-logo.png" alt="Amazon Chronos" width="240">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Chronos-3](https://img.shields.io/badge/Amazon_Chronos--3-v3.0.0_(Dez%2F2026)-FF9900?style=for-the-badge&logo=amazon&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%2FGPU-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Forecast_Studio-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Unittest-5%2F5_Passing-success?style=for-the-badge)

**Benchmark completo das 4 gerações de *Foundation Models* Amazon Chronos (`Chronos-3`, `Chronos-2`, `Chronos-Bolt` e `Chronos-T5`) contra baselines clássicos (`Holt-Winters ETS`, `SARIMA` e `Seasonal Naive`) sobre 21+ anos de Consumo de Energia Elétrica no Brasil (EPE), incluindo *Text-Steered Forecasting*, Agregação Direta (`SUM`/`MAX`), Multivariado Regional e App Streamlit**

</div>

---

## 📋 Sumário

- [Sobre o Projeto e Novidades do Chronos-3](#-sobre-o-projeto-e-novidades-do-chronos-3)
- [Comparativo Arquitetural das 4 Gerações Chronos](#-comparativo-arquitetural-das-4-gerações-chronos)
- [Dataset Oficial (EPE — 2004 a 2025)](#-dataset-oficial-epe--2004-a-2025)
- [Resultados do Benchmark Univariado (16 Modelos)](#-resultados-do-benchmark-univariado-16-modelos)
- [Novos Recursos Testados no Chronos-3](#-novos-recursos-testados-no-chronos-3)
- [Projeção Futura de 36 Meses (2025–2028)](#-projeção-futura-de-36-meses-20252028)
- [Aplicação Interativa (Streamlit Forecast Studio)](#-aplicação-interativa-streamlit-forecast-studio)
- [Estrutura do Projeto](#-estrutura-do-projeto)
- [Como Executar e Testar](#-como-executar-e-testar)
- [Autor e Referências](#-autor)

---

## 🎯 Sobre o Projeto e Novidades do Chronos-3

Atualizado para o lançamento oficial do **Amazon Chronos-3** (`chronos-forecasting 3.0.0`, **4 de dezembro de 2026**), este projeto conduz uma avaliação empírica e econométrica completa das **4 gerações de modelos fundacionais de séries temporais da Amazon Science** sobre a carga mensal de energia elétrica do Brasil (**EPE**, `Jan/2004 – Jul/2025`, 259 meses × 63 séries).

Além do benchmark *Zero-Shot* contra modelos clássicos (**Holt-Winters Multiplicativo**, **SARIMA$(1,1,1)(1,1,1)_{12}$** e **Seasonal Naive**), demonstramos em Python puro e no **App Streamlit** as três grandes inovações exclusivas do **Chronos-3**:
1. ***Text-Steered Forecasting* Local (`Qwen/Qwen3-Embedding-0.6B`)**: Condicionamento direto da curva futura de energia a cenários qualitativos em linguagem natural estruturada (*Ondas de Calor El Niño*, *Expansão de Data Centers* e *Bandeira Tarifária Vermelha*) **sem depender de API paga na nuvem (AWS Bedrock)**.
2. **Agregação Direta de Janela (`aggregation="sum"` e `"max"`)**: Previsão probabilística conjunta da **Energia Anual Acumulada (GWh/ano)** e do **Pico Máximo de Verão do SIN (GWh/mês)** sem o viés de soma ingênua de quantis marginais.
3. **103 Quantis Calibrados (`[0.001..0.999]`) & *Cross-Learning* Multivariado (`3-D`)**: Extração nativa de caudas extremas (`P01–P99` e `P05–P95`) e previsão conjunta do Brasil + 5 subsistemas regionais (`SE, S, NE, N, CO`).

---

## 🧠 Comparativo Arquitetural das 4 Gerações Chronos

| Geração | Família | Lançamento | Formato de Tensor | Contexto / Horizonte | Quantis Nativos | Principais Capacidades |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1ª** | **`Chronos-T5`** | Mar/2024 | `2-D` `(N, T)` | `512` / `64` | Monte Carlo | Tokenização autoregressiva pioneira. |
| **2ª** | **`Chronos-Bolt`** | Nov/2024 | `2-D` `(N, T)` | `2.048` / `64` | `9` (`0.10..0.90`) | *Patching* multi-step ultrarrápido em CPU. |
| **3ª** | **`Chronos-2`** | Out/2025 | `3-D` `(N, V, T)` | `8.192` / `1.024` | `21` (`0.01..0.99`) | Séries Multivariadas e Covariáveis (`predict_df`). |
| **4ª** | **`Chronos-3`** | **Dez/2026** | `3-D` `(N, V, T)` | **`32.768` / `1.024`** | **`103` (`0.001..0.999`)** | **Text Steering**, **Agregação `sum`/`max`/`min`**, caudas `99,8%` e Multivariado. |

---

## 📊 Dataset Oficial (EPE — 2004 a 2025)

- **Arquivo**: [`dados/consumo_energia_pronto.xlsx`](dados/consumo_energia_pronto.xlsx) (Empresa de Pesquisa Energética — EPE).
- **Cobertura**: **Janeiro/2004 a Julho/2025** (**259 meses**, 63 séries regionais, setoriais e de unidades consumidoras).
- **Dinâmica**: O consumo total nacional (`ec_total_BR`, analisado em **GWh**) cresceu **`+67,5%`** (`26.978,4 GWh` → `45.177,2 GWh`), com pico histórico de verão em **Março/2025 (`49.227,8 GWh`)** e avanço de `53,33 milhões` para **`95,22 milhões` de unidades consumidoras**.

![EDA Consumo de Energia EPE](img/01_eda_consumo_energia_epe.png)

---

## 📈 Resultados do Benchmark Univariado (16 Modelos)

- **Contexto / Treino**: `247 meses` (`Jan/2004 – Jul/2024`) | **Backtest Cego**: `12 meses` (`Ago/2024 – Jul/2025`), em **CPU (`float32`)**.

| Rank | Modelo | Família / Geração | Params (M) | MAPE (%) | sMAPE (%) | MAE (GWh) | RMSE (GWh) | $R^2$ | Cobertura P10–P90 | Latência CPU |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **`chronos-bolt-small`** | Chronos-Bolt (2ª) | `48,0` | **`1,02%`** | **`1,02%`** | **`481,1`** | `639,6` | `0,686` | `100,0%` | **`0,02 s`** |
| 🥈 | **`Ensemble (C3-Small + Bolt-Small)`** | **Ensemble 2ª + 4ª** | `203,6` | `1,06%` | `1,05%` | `495,7` | **`577,6`** | **`0,744`** | `100,0%` | `0,22 s` |
| 🥉 | **`Holt-Winters (ETS)`** | Baseline Clássico | — | `1,10%` | `1,09%` | `511,6` | `595,5` | `0,728` | `91,7%` | `0,07 s` |
| 4º | **`chronos-3-small`** | **Chronos-3 (4ª)** | `155,6` | **`1,16%`** | `1,15%` | `539,5` | `679,4` | `0,646` | `100,0%` | `0,20 s` |
| 5º | **`chronos-3-mini`** | **Chronos-3 (4ª)** | `46,4` | **`1,20%`** | `1,19%` | `560,6` | `654,1` | `0,672` | `100,0%` | `0,08 s` |
| 6º | `chronos-bolt-mini` | Chronos-Bolt (2ª) | `21,0` | `1,21%` | `1,22%` | `575,5` | `767,1` | `0,549` | `100,0%` | `0,01 s` |
| 7º | `chronos-bolt-base` | Chronos-Bolt (2ª) | `205,0` | `1,23%` | `1,23%` | `578,7` | `709,6` | `0,614` | `100,0%` | `0,05 s` |
| 8º | `Ensemble Chronos-3 (Mediana)` | Ensemble C3 (4ª) | `700,1` | `1,26%` | `1,25%` | `587,2` | `723,7` | `0,598` | `100,0%` | `0,86 s` |
| 9º | `chronos-bolt-tiny` | Chronos-Bolt (2ª) | `9,0` | `1,29%` | `1,30%` | `607,7` | `785,8` | `0,526` | `100,0%` | `0,01 s` |
| 10º | `chronos-3-tiny` | Chronos-3 (4ª) | `24,7` | `1,39%` | `1,38%` | `648,4` | `790,7` | `0,521` | `100,0%` | `0,06 s` |
| 11º | `chronos-3-base` | Chronos-3 (4ª) | `473,4` | `1,41%` | `1,39%` | `653,4` | `827,4` | `0,475` | `100,0%` | `0,52 s` |
| 12º | `chronos-t5-tiny` | Chronos-T5 (1ª) | `8,0` | `1,69%` | `1,69%` | `789,0` | `936,6` | `0,327` | `75,0%` | `0,18 s` |
| 13º | `chronos-t5-small` | Chronos-T5 (1ª) | `46,0` | `1,79%` | `1,78%` | `835,7` | `1.024,4` | `0,195` | `100,0%` | `0,42 s` |
| 14º | `chronos-2` (univariado) | Chronos-2 (3ª) | `119,5` | `1,89%` | `1,86%` | `878,5` | `1.051,3` | `0,152` | `91,7%` | `0,07 s` |
| 15º | `SARIMA(1,1,1)(1,1,1)[12]` | Baseline Clássico | — | `1,89%` | `1,86%` | `877,7` | `1.076,7` | `0,111` | `100,0%` | `0,50 s` |
| 16º | `Seasonal Naive (t-12)` | Baseline Clássico | — | `2,16%` | `2,20%` | `1.016,3` | `1.292,3` | `-0,281` | `75,0%` | `0,00 s` |

![Benchmark 4 Gerações Chronos](img/02_benchmark_4_geracoes_chronos.png)

---

## ✨ Novos Recursos Testados no Chronos-3

### 1. *Cross-Learning* Multivariado e Covariáveis (`predict_df`)
- **`chronos-3-mini` Multivariado (`BR + 5 Macro-Regiões`)**: Reduziu o `RMSE` univariado de `654,1 GWh` para **`617,4 GWh` (`-5,6%`, $R^2 = 0,708$)**, superando o `chronos-bolt-small` em `RMSE`.
- **`chronos-2` + Covariáveis (*Zero-Leakage*)**: Reduziu o `RMSE` em **`-40,0%` (`1.051,3 → 630,8 GWh`, `MAPE = 1,11%`)**.

![Chronos-3 Multivariado e Covariáveis](img/03_chronos3_multivariado_covariaveis.png)

### 2. Agregação Direta de Janela (`aggregation="sum"` e `"max"`)
No backtest real (`Carga Anual = 563.208,4 GWh` e `Pico de Verão Mar/2025 = 49.227,8 GWh`):
- **Pico Máximo de Verão (`MAX`)**: O **`chronos-3-base` projetou `49.390,8 GWh` (`APE = 0,33%`!)** e o **`chronos-3-mini` projetou `49.480,9 GWh` (`APE = 0,51%`)**, eliminando o viés de subestimação do `max(P50)`.
- **Energia Anual Acumulada (`SUM`)**: O **`chronos-3-mini` projetou `569.512,8 GWh` (`APE = 1,12%`)** e reduziu o excesso de largura da banda `P10–P90` em até **`37%`** frente à soma ingênua de quantis mensais.

### 3. *Text-Steered Forecasting* Local (`ForecastTexts` + `Qwen3-Embedding-0.6B`)
Ao simular uma **Onda de Calor Extrema no Verão (`+10%` temporário apenas entre Dez/2024 e Mar/2025)** no `chronos-3-small`, o modelo deslocou a carga projetada em **`+10,07%` a `+11,55%` exclusivamente nos 4 meses de verão**, mantendo os demais meses do ano inalterados (`~0%` de desvio)!

![Chronos-3 Text Steering](img/04_chronos3_text_steering_cenarios.png)

---

## 🔮 Projeção Futura de 36 Meses (2025–2028)

Gerada com **100% dos 259 meses reais** (`Jan/2004 – Jul/2025`) combinando **`chronos-3-small`** (`P05..P95`), **`chronos-bolt-small`** e o **`Ensemble Inter-Geracional`** (exportada em [`outputs/projecao_energia_brasil_36m.csv`](outputs/projecao_energia_brasil_36m.csv)):

| Ano | Meses | Chronos-3-Small P10 (GWh/mês) | Chronos-3-Small P50 (GWh/mês) | Chronos-3-Small P90 (GWh/mês) | Bolt-Small P50 (GWh/mês) | Ensemble P50 (GWh/mês) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2025** *(Ago–Dez)* | 5 | `45.845,6` | `47.063,2` | `48.288,2` | `47.249,8` | **`47.156,5`** |
| **2026** | 12 | `44.834,1` | `47.301,4` | `49.622,8` | `47.702,8` | **`47.502,1`** |
| **2027** | 12 | `43.503,5` | `47.576,1` | `51.420,9` | `48.151,7` | **`47.863,9`** |
| **2028** *(Jan–Jul)* | 7 | `42.552,3` | `47.824,7` | `52.869,2` | `48.563,4` | **`48.194,0`** |

![Projeção 36 Meses Chronos-3 vs Bolt](img/05_projecao_36m_chronos3_vs_bolt.png)

---

## 🖥️ Aplicação Interativa (Streamlit Forecast Studio)

O aplicativo [`app/App_Chronos.py`](app/App_Chronos.py) foi atualizado para `chronos-forecasting >= 3.0.0` com:
- Comparação simultânea entre **`Chronos-3` (`tiny` a `large`), `Chronos-2`, `Chronos-Bolt` e `Chronos-T5`** + **Ensemble**.
- Seletor de **Covariáveis (`predict_df`)**, painel de **Agregação Direta de Janela (`SUM` e `MAX`)** e construtor interativo de cenários **Text-Steered Forecasting**!
- Exportação em Excel multi-abas (`treino`, `teste`, `metricas`, `agregacao_chronos3`, `forecast`).

---

## 📁 Estrutura do Projeto

```text
previsao-energia-ia-chronos-amazon/
├── app/
│   ├── App_Chronos.py                        # Aplicação Web Streamlit (4 gerações + Text Steering)
│   └── requirements.txt                      # Dependências para deploy do app
├── dados/
│   └── consumo_energia_pronto.xlsx           # Base oficial EPE tratada (259 meses x 63 séries)
├── img/
│   ├── 01_eda_consumo_energia_epe.png        # Evolução histórica, regiões e sazonalidade
│   ├── 02_benchmark_4_geracoes_chronos.png   # Backtest 12m e Fronteira de Pareto CPU
│   ├── 03_chronos3_multivariado_covariaveis.png
│   ├── 04_chronos3_text_steering_cenarios.png
│   └── 05_projecao_36m_chronos3_vs_bolt.png  # Fan chart P05–P95 de 36 meses (2025–2028)
├── outputs/
│   └── projecao_energia_brasil_36m.csv       # Projeção mensal 36m (Chronos-3, Bolt e Ensemble)
├── src/
│   ├── __init__.py
│   └── chronos3_engine.py                    # Motor modular unificado (2-D/3-D, Text Steering, SUM/MAX)
├── tests/
│   └── test_chronos_project.py               # Suíte automatizada Unittest (5 testes end-to-end)
├── Time_Series_Chronos_Forecast.ipynb        # Notebook didático completo e executado
├── Time_Series_Chronos_Forecast.html         # Relatório HTML estático renderizado
├── requirements.txt                          # Dependências Python (chronos-forecasting>=3.0.0)
└── README.md                                 # Documentação executiva
```

---

## 🚀 Como Executar e Testar

1. **Crie e ative um ambiente virtual isolado e instale as dependências:**
   ```bash
   cd previsao-energia-ia-chronos-amazon
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Execute a suíte de testes automatizados:**
   ```bash
   python -m unittest discover -s tests -v
   ```
3. **Inicie o aplicativo interativo em Streamlit:**
   ```bash
   streamlit run app/App_Chronos.py
   ```

---

## 👤 Autor

**Dr. Silvio da Rosa Paula**  
*Doutor em Economia Aplicada (UFPel) | Especialista em Inteligência Artificial e Ciência de Dados*

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/silvio-paula/)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=flat&logo=github&logoColor=white)](https://github.com/silviopaula)
[![Email](https://img.shields.io/badge/Email-D14836?style=flat&logo=gmail&logoColor=white)](mailto:silvio.rosa.paula@gmail.com)

---

## 📚 Referências

1. Ansari, A. F., Stella, L., Turkmen, C., et al. (2024–2026). *Chronos / Chronos-Bolt / Chronos-2 / Chronos-3: Foundation Models for Time Series & Text-Steered Forecasting*. [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting).
2. Empresa de Pesquisa Energética (EPE) — *Consumo Mensal de Energia Elétrica por Classe e Região*.
