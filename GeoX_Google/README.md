# Experimentos geográficos com o Google Meridian GeoX

Abra [Meridian GeoX na prática](GeoX_Laboratorio.html) no navegador. O guia apresenta o pacote pela perspectiva de quem decide sobre mídia e dispensa conhecimento de programação.

1. [Escolha a intervenção](GeoX_Laboratorio.html#opcoes). Compare lançamento, pausa e aumento de verba, com uma ou várias células.
2. [Avalie a viabilidade](GeoX_Laboratorio.html#limites). Verifique o histórico mínimo, os dados necessários e os riscos para a interpretação.
3. [Acompanhe o exemplo de varejo](GeoX_Laboratorio.html#experimento). Explore as divisões das 40 praças e o efeito de uma promoção simultânea.
4. [Entenda o método](GeoX_Laboratorio.html#metodo). Compare a regressão temporal (TBR) ao controle sintético clássico e confira o erro de previsão no histórico.
5. [Acompanhe o pós-campanha](GeoX_Laboratorio.html#resfriamento). Compare as vendas, o efeito diário e o acumulado. A janela principal inclui 28 dias de mídia e 14 de resfriamento. Os 7 dias seguintes servem apenas para diagnóstico.
6. [Interprete o resultado](GeoX_Laboratorio.html#decisao). Escolha a data de corte e compare o retorno estimado com a margem.

O comparador de intervenções ilustra níveis de gasto. O estudo de varejo usa seis cenários de um mesmo lançamento em holdback, com três datas de corte em cada cenário, executados com o Meridian GeoX 1.1.0. O efeito residual foi programado na simulação. A TBR estima o efeito sem impor essa curva. O HTML funciona offline e inclui o notebook e as séries para download em CSV.

Para reproduzir a análise em Python, use [GeoX_Laboratorio.ipynb](GeoX_Laboratorio.ipynb). A versão inicial permanece disponível em [GeoX.ipynb](GeoX.ipynb) e [GeoX.html](GeoX.html).

## Execução local

Use Python 3.12 com o Jupyter do VS Code. No PowerShell, com Python 3.12 no PATH, execute os comandos abaixo se precisar criar o ambiente.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Selecione o interpretador de .venv como kernel do notebook e execute as células em ordem. Para usar o JupyterLab no navegador, instale e inicie o aplicativo no mesmo ambiente.

~~~powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab
.\.venv\Scripts\python.exe -m jupyter lab GeoX_Laboratorio.ipynb
~~~

O notebook gera todos os dados em memória e dispensa credenciais. A primeira execução pode demorar devido à compilação do JAX. Pequenas variações numéricas e empates na classificação dos desenhos podem alterar as praças selecionadas.

[Documentação do Meridian GeoX](https://developers.google.com/meridian/geox) · [API do Google](https://developers.google.com/meridian/geox/api-reference)
