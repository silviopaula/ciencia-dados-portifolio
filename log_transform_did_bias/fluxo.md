# Fluxo do projeto

```mermaid
flowchart TD
    A[90 lojas × 5 semanas] --> B[Cenário aditivo]
    A --> C[Cenário proporcional]
    B --> D[DiD 2×2, TWFE e CS em nível e log]
    C --> D
    B --> P[Placebo antes da adesão]
    D --> E[Converter os coeficientes em log para percentuais]
    E --> F[Conferir com o efeito simulado e testar TWFE com dummies]
    P --> F
    F --> M[Monte Carlo com semente fixa]
    M --> N[1. Tendências e sinal]
    M --> O[2. Kennedy e Giles]
    M --> P2[3. Heterogeneidade e Zeng]
    M --> Q[4. DiD e PPML]
    N --> G[Notebook executado e tabelas CSV]
    O --> G
    P2 --> G
    Q --> G
    B --> R[Coorte da semana 3 e controle com choques por loja]
    R --> S[Estudo de evento, Wald e equivalência]
    S --> T[Poder em cinco tamanhos amostrais]
    T --> G
    G --> H[exportar.py]
    H --> I[relatorio.html]
```

## Arquivos gerados por etapa

| Etapa | Saída | Conteúdo |
|---|---|---|
| Simulação | [painel.csv](resultados/painel.csv) | Uma linha por loja e semana no cenário aditivo |
| Comparação | [comparacao.csv](resultados/comparacao.csv) | Resultados em nível, log e percentual |
| Decomposição | [cs.csv](resultados/cs.csv) | Contrastes por coorte e período e pesos de agregação |
| Cenário proporcional | [proporcional.csv](resultados/proporcional.csv) | Conversão exata e erro de aproximação em pontos percentuais |
| Distribuição de Giles | [giles.csv](resultados/giles.csv) | Assimetria, percentis e referência teórica para o viés de Halvorsen–Palmquist |
| Monte Carlo | [monte_carlo.csv](resultados/monte_carlo.csv) | ATT verdadeiro, ATT estimado médio, viés, MAPE (%), cobertura e inversão em 21 configurações |
| Estudo de evento | [Figura](resultados/estudo_evento.png) e [coeficientes](resultados/eventos.csv) | Eventos −3 e −2 antes da adesão e 0 e 1 após a entrada, referência −1 |
| Pré-tendências | [Testes](resultados/testes_pre.csv) | Wald conjunto e equivalência TOST |
| Poder | [Frequências](resultados/poder.csv) e [caso selecionado](resultados/caso_selecionado.csv) | 2.000 repetições em cada um de cinco tamanhos |
| Publicação local | [relatorio.html](relatorio.html) | Texto, figura, tabelas e código expansível |

## Dicionário do painel

- `loja` identifica a unidade e `t` indica a semana de 0 a 4.
- `g` indica a semana de adesão. Zero identifica as nunca tratadas.
- `D` vale 1 a partir da adesão e 0 nos demais casos.
- `Y` representa vendas esperadas observadas e `logY` é seu logaritmo natural.
- `Y0` representa as vendas esperadas sem programa. Só a simulação permite observar esse valor para lojas já tratadas.

[Voltar às instruções de reprodução](README.md)
