# Quando o log inverte o sinal do DiD

[Relatório HTML](relatorio.html) · [Notebook executado](analise.ipynb) · [Fluxo do projeto](fluxo.md)

Uma rede fictícia testa um programa de fidelidade. Em 90 lojas acompanhadas por cinco semanas, dois grupos aderem em datas diferentes e um grupo nunca participa. A simulação permite comparar as estimativas com as vendas que ocorreriam sem o programa.

## Resultados

O ATT é o efeito médio sobre as lojas tratadas. No cenário aditivo, o ATT verdadeiro é +5 vendas. A estimativa via log fica negativa porque o crescimento proporcional sem programa difere entre os grupos.

| Estimador | ATT estimado (vendas) | Coeficiente em log | Estimativa via log (%) |
|---|---:|---:|---:|
| DiD 2×2 | +5 | −0,0180 | −1,79% |
| TWFE | +5 | −0,0504 | −4,91% |
| Callaway e Sant’Anna | +5 | −0,0440 | −4,31% |

No primeiro cenário, as tendências sem tratamento são paralelas em nível. As lojas que aderem partem de uma base maior. Mesmo ganhando mais vendas, crescem proporcionalmente menos. Para a primeira coorte na semana de adesão, o efeito real é +2,27%. A estimativa de −1,79% usa uma previsão de crescimento excessiva para essas lojas.

No segundo cenário, as tendências são paralelas em log e o tratamento eleva as vendas em 30%. Com indicador binário, a conversão exata é `100 × expm1(β)`. A aproximação `100 × β` dá 26,24%. A conversão preserva o sinal e não corrige uma hipótese de identificação inválida. Para interpretar um efeito na média aritmética, é preciso justificar a retransformação dos erros.

## Reprodução

Abra o HTML localmente no navegador para ler o relatório offline. Para recalcular, execute na pasta deste projeto em PowerShell com Python 3.14, versão usada na análise.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace analise.ipynb --ExecutePreprocessor.timeout=180
python exportar.py
```

Também é possível abrir o notebook no Jupyter ou VS Code, escolher o ambiente criado e executar todas as células. O exportador lê as saídas salvas. A introdução e a figura do HTML descrevem os parâmetros originais do exercício e devem ser revistas se a simulação mudar.

## Escopo

No exemplo determinístico, o 2×2 usa as semanas 1 e 2 e exclui a coorte tardia. TWFE usa todo o painel. CS usa as nunca tratadas como controle e agrega cinco efeitos de coorte e período por tamanho da coorte. O código implementa diretamente esse caso sem covariáveis.

## Quatro experimentos de Monte Carlo

As seções 6 a 9 usam 2.000 repetições por configuração e semente 20261214. Execute as células em ordem para reproduzir os números. A [tabela de simulações](resultados/monte_carlo.csv) registra ATT verdadeiro, ATT estimado (média das repetições), viés, MAPE (%), cobertura de intervalos de 95% e frequência de inversão do sinal. O MAPE é a média de 100 × |estimativa − ATT verdadeiro| / |ATT verdadeiro|, calculada sobre as repetições. É indefinido quando o ATT verdadeiro é zero. O viés é medido em vendas ou em pontos percentuais, conforme a unidade do ATT.

| Experimento | Pergunta | Desenho |
|---|---|---|
| 1 | Mais dados resolvem a inversão? | Tendências aditivas, choques persistentes e 20 ou 200 lojas por grupo |
| 2 | Quanto a exponencial distorce a estimativa? | Linear, Halvorsen–Palmquist, Kennedy e Giles com 6 ou 100 lojas por grupo |
| 3 | Quando a agregação troca o sinal? | Coortes com −50% e +80%, controle compartilhado e pesos iguais |
| 4 | Quando os métodos concordam? | Efeito comum de 30%, 2×2, TWFE, CS e PPML com inferência por loja |

O experimento 2 implementa a correção de Giles (1982) e examina a distribuição amostral discutida em [Giles (2026)](https://doi.org/10.1007/s40953-026-00512-x) por simulação e bootstrap paramétrico. Os [quantis](resultados/giles.csv) são numéricos. A garantia clássica de ausência de viés não se estende automaticamente a variâncias agrupadas.

O experimento 3 segue [Zeng](https://arxiv.org/pdf/2408.06624) com pesos fixos e método delta. Converter a média dos logs produz −5,13%. Converter cada efeito e calcular a média produz +15%. A igualdade com o efeito percentual médio individual depende da homogeneidade dentro das coortes.

Os [resultados](resultados/) incluem o painel do primeiro cenário, as duas comparações e a decomposição de CS. As referências metodológicas estão no notebook e no HTML.

[Gráfico das médias em nível e em log](resultados/tendencias.png) · A coorte da semana 3 permite comparar dois intervalos anteriores ao programa.

## Testes de pré-tendências

A seção 10 acrescenta um [estudo de evento com IC de 95% e curva de poder](resultados/estudo_evento.png). O painel original tem covariância singular. Para a inferência simulamos choques correlacionados dentro de cada loja, preservando as médias esperadas da coorte da semana 3 e das nunca tratadas. A referência é a semana 2.

Na primeira amostra (semente 20261214, 30 lojas por grupo), o [Wald conjunto](resultados/testes_pre.csv) não rejeita em nível (p = 0,2360) e rejeita em log (p = 0,0117). O teste de equivalência não demonstra que os desvios caibam nas margens ilustrativas de ±5 vendas ou ±ln(1,025). Os testes avaliam a trajetória prévia e usam aproximações assintóticas.

O [estudo de poder](resultados/poder.csv) usa a semente 20261215 e 2.000 repetições por tamanho. Com 30 lojas por grupo, em 25,30% de todas as amostras nenhum Wald rejeitou a 5% e o efeito de entrada foi positivo em nível e negativo em log. O [exemplo selecionado](resultados/caso_selecionado.csv) é a primeira repetição com esse padrão.
