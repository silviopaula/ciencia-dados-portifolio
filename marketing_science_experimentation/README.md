# Quanto do efeito de uma campanha cada experimento recupera?

Laboratório Python de incrementalidade para um e-commerce sintético. Cada repetição sorteia um universo e avalia políticas alternativas sobre os mesmos consumidores, histórico e choques. O simulador conhece os contrafactuais e permite medir o erro de cada método.

[Relatório rápido](outputs/quick/report.md) · [Resultados por estimando](outputs/quick/summary.csv) · [ITT harmonizado](outputs/quick/harmonized.csv) · [Sensibilidade](outputs/quick/sensitivity.csv) · [Especificação](benchmark_incrementalidade_marketing.md)

![Comparação de viés, RMSE, cobertura e poder por alcance](outputs/quick/figures/02_alcance.png)

## Reprodução

### Material para leitura e reuniões

- [Painel de resultados](resultados.html) reúne a execução rápida, o estudo dinâmico, os filtros e a exportação de CSV. Execute `python gerar_html.py` depois de gerar as tabelas rápidas e rodar `sensitivity.py` e `did_dinamico.py`.
- [Guia ilustrado de experimentação](guia-experimentacao.html) reúne 25 fichas, cada uma acompanhada de um caso numérico hipotético, além do roteiro para consultorias e de uma folha de comparação preenchível. Os exemplos são independentes dos resultados simulados. Execute `python gerar_guia.py` para reconstruí-lo a partir de `src/guia.txt`, `src/casos_guia.txt` e `src/guia.css`.
- [Guia em PDF](output/pdf/guia-experimentacao.pdf) está pronto para distribuição. Para atualizar a cópia ou salvar as anotações, imprima o HTML em A4 com escala de 100%, sem margens, sem cabeçalho e rodapé do navegador e com gráficos de fundo. Os campos preenchidos não persistem ao recarregar.

Os dois HTML funcionam offline. Abrir os links de referência externos requer conexão.

### Executar o benchmark

Use Python 3.11 ou posterior e execute na pasta deste README. No Windows, para isolar o ambiente, use `python -m venv .venv` e `.\.venv\Scripts\Activate.ps1` antes dos comandos.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --config configs/smoke.json
python run.py --config configs/quick.json
python sensitivity.py --config configs/quick.json
python did_dinamico.py --config configs/quick.json
python gerar_html.py
python -m unittest discover -s tests -v
python run.py --config configs/quick.json --report-only
```

O último comando recria tabelas e figuras a partir do Parquet. A auditoria adicional requer a saída rápida. Cada configuração escreve em `outputs/<nome do arquivo sem extensão>` e substitui as saídas homônimas. Para preservar uma execução, copie o JSON com outro nome antes de editar. O script de sensibilidade usa S05 e os mesmos índices de repetição.

| Modo | Clientes | Geos | Dias antes / durante / depois | Repetições | Execução |
|---|---:|---:|---:|---:|---|
| smoke | 1.000 | 20 | 14 / 14 / 7 | 3 | realizada |
| quick | 10.000 | 20 | 28 / 28 / 14 | 50 | realizada |
| full | 100.000 | 100 | 60 / 30 / 30 | 500 | configurada, sem execução |

Para escalar, use `python run.py --config configs/full.json`. Testado em Windows com Python 3.14, NumPy 2.3.4, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.9.0, Matplotlib 3.11.1 e PyArrow 22.0.0. Execução sequencial em CPU, uma thread por biblioteca numérica. A simulação rápida levou cerca de 226 s, sem renderização. O consumo máximo de RAM do modo completo ainda precisa ser medido. Apenas os arrays do universo corrente e as linhas de métricas acumuladas permanecem em memória. O programa salva as métricas a cada cinco repetições e ao terminar.

## Protocolo ADEMP

### Objetivo

Separar os ganhos de precisão associados à população observada, à alocação e ao estimador. O estudo cobre os 15 cenários em combinações selecionadas. Cada identificador em `design_id` representa um desenho, mecanismo ou família de análises. O conjunto também inclui diagnósticos deliberadamente sujeitos a viés.

### Processo gerador

1. `src/dgp.py` sorteia geos de tamanhos desiguais, renda padronizada, atividade, afinidade, sensibilidade a preço e uma característica latente. A demanda tem efeitos regionais, semanais e choques dia × região. O intercepto é calibrado para conversão diária média de 1% no pré. O histórico produz recência, frequência e valor monetário.
2. `src/auction.py` simula até uma oportunidade por cliente, dia e canal, elegibilidade, lance, concorrente, reserva, inventário e renderização. O multiplicador de lance é calibrado pelo quantil do menor lance relativo necessário por cliente. O alcance corresponde a pelo menos uma entrega na campanha. O limite padrão é quatro por canal. Os preços sintéticos são tratados como reais brasileiros.
3. `src/simulation.py` monta as políticas. A semente mestre, o índice da repetição e o código do mecanismo determinam cada fluxo aleatório. Nos desenhos estáticos a mesma decisão potencial de entrega precede o bloqueio. O orçamento regional usa prioridade aleatória diária e recalcula entrega e frequência sob cada regra.
4. `src/oracle.py` aplica um efeito padrão de 0,005 na probabilidade por impressão diária. Um mesmo uniforme transforma probabilidades alternativas em compras. O ticket potencial é lognormal. Receita inclui zeros, margem desconta mídia e custo de mercadoria. O cupom é automaticamente resgatado na compra durante a oferta. S00 zera os efeitos sobre conversão, preservando as despesas de campanha e descontos.
5. `src/designs.py` monta apenas o painel atribuído para `src/estimators.py`, que valida as colunas. A verdade é avaliada separadamente. O arquivo de exemplo reúne os primeiros 500 clientes do holdout S01 na primeira repetição. As tabelas de geografia e calendário são do universo inteiro. O log de oportunidades é limitado ao tratamento. A tabela `oracle.parquet` contém as probabilidades, resultados potenciais e variáveis privilegiadas.

### Estimandos e métodos

A unidade principal é a conversão por cliente-dia, incluindo a campanha e o acompanhamento. No modo rápido são 42 dias. O efeito absoluto é a diferença entre médias de probabilidades condicionais ao universo. Multiplique por 100 para obter pontos percentuais. O lift percentual divide o efeito pela média sob a política de referência. Regiões têm peso igual nos desenhos geográficos. O histórico com mídia ativa é simulado separadamente para os contrastes de intensidade.

| Desenho ou família | Como interpretar um efeito positivo |
|---|---|
| Holdout | Habilitar a campanha A eleva conversões por elegível. |
| Ghost Bids | A eleva conversões entre clientes com oportunidade de lance. |
| Ghost Ads | A eleva conversões entre clientes que receberiam ao menos uma impressão. |
| Predicted proxy | A eleva conversões entre clientes com escore acima do limiar. A regressão logística usa três partições, covariáveis prévias e rótulos de entrega simulados independentes da alocação. |
| PSA | A supera o placebo entregue pelo mesmo mecanismo. O controle também paga mídia. |
| Double-blind | A supera a supressão após leilão cego ao braço. Na versão estática, o resultado esperado coincide com o holdout. |
| Head-to-head | A campanha B supera A. |
| Multi-cell | O primeiro termo de cada contraste supera sua referência. Há ICs simultâneos de Bonferroni para os três contrastes. |
| Factorial e geo factorial | Há ganho médio com mídia ou cupom. Interação positiva representa ganho conjunto acima da soma dos efeitos isolados. |
| Global holdout | Ativar todos os canais supera a exclusão persistente durante a janela. |
| Geo RCT e matched markets | A melhora a média regional. O segundo desenho randomiza dentro de pares ordenados pela conversão prévia. |
| Go-dark | Desligar a mídia supera mantê-la. Um efeito negativo é compatível com publicidade eficaz. |
| Heavy-up e heavy-down | Alterar o lance em +30% ou −30% supera manter o lance inicial. |
| Randomized bid | O lance alto supera o baixo por cliente elegível. |
| Switchback | Ativar mídia hoje eleva a conversão contemporânea. O sorteio inverte o mesmo dia da semana na semana seguinte. Usa apenas pares completos de semanas da intervenção. |
| Saturation | O efeito direto compara braços dentro da mesma saturação. O indireto compara controles com geos sem campanha. O total compara 100% com 0%. |
| Geo budget | A campanha com verba regional limitada supera a ausência de mídia. |
| Budget split | Dividir o orçamento em metades entre campanhas supera o orçamento conjunto. |
| Two-sided | A célula cliente e seller tratados supera a de ambos em controle. O erro é medido contra o rollout integral realizado. Estoque finito e substituição impedem identificação automática desse alvo. |
| Throttling | A admissão aleatória ponderada aumenta compras acumuladas. Wald estima compras por exposição induzida no modelo com uma impressão máxima, exclusão e monotonicidade. |
| RD | A elegibilidade eleva compras acumuladas no corte de um escore uniforme independente. A regressão é linear local com janela de 0,25. |
| Synthetic markets | A média pós das regiões tratadas supera o contrafactual estimado em blocos de cinco geos. |

Nos contrastes estáveis, `post` compara níveis pós, `did` compara mudanças e `cuped` ajusta pelo pré com coeficiente agrupado estimado. ICs t usam a menor célula menos um grau de liberdade ou diferenças entre pares. A variância do lift usa o método delta com covariância entre numerador e denominador. Se a referência não supera sua margem de erro, o lift fica ausente. Para interação, saturação, switchback, IV e módulos exploratórios, priorizam-se efeitos absolutos.

O switchback remove efeitos de geo e calendário. A especificação ajustada usa a persistência conhecida no simulador para construir a defasagem da política. A saturação sorteia geos em cinco grupos e clientes sem reposição em cada geo. As médias por célula usam a alocação efetiva após arredondamento. O oracle integra analiticamente a exposição dos demais, excluindo o próprio cliente. O marketplace usa catálogos locais, estoque diário por SKU e alternativa de preço até 15% maior. As incertezas são calculadas entre mercados independentes.

### Métricas e arquivos

- `replication_results.parquet` preserva cada estimativa, status, IC, custo, verdade e diagnósticos disponíveis. `summary.csv` agrega por cenário, desenho, método, estimando, população e outcome. Campos vazios indicam métricas inaplicáveis ou indisponíveis. Compare `valid`, `valid_lifts` e `n_replications`.
- `harmonized.csv` pondera os contrastes ghost estáticos pela fração do estrato para expressar ITT por elegível. Isso exige efeito zero fora do estrato e entrega invariável. A proxy predita fica de fora porque pode gerar falsos negativos.
- `paired_mse.csv` mede erro quadrático do DiD menos erro quadrático pós dentro de cada repetição. Valores positivos favorecem a diferença pós. `multi_cell_error_covariance.csv` contém covariâncias empíricas entre erros. `multi_cell_bonferroni.csv` complementa os ICs marginais.
- `sensitivity.csv` compara sorteio regional com seleção por tendência e seleção estática com classificação por entrega repetida após feedback de lance. O alvo da segunda comparação é o estrato com duas ou mais impressões potenciais na política estática. As linhas `not_identified` medem distorção em relação a um alvo definido pelo simulador.
- Viés, MAE e RMSE usam o erro contra a verdade de cada universo. ICs de RMSE usam 500 reamostragens de repetições. Erros Monte Carlo das proporções usam a aproximação binomial, que pode retornar zero em resultados extremos. O limiar de recuperação é efeito absoluto de 0,0001. `true_iroas` usa receita líquida esperada incremental dividida pelo gasto incremental quando o denominador é estável. O gasto informado cobre o experimento inteiro, inclusive fora do estrato.

## DiD para tratamento não absorvente

[Resumo por horizonte](outputs/quick/did_dinamico.csv) · [Repetições](outputs/quick/did_dinamico.parquet) · [Configuração](configs/did_dinamico.json)

O benchmark principal usa diferenças de mudanças para braços fixos e duas regressões de efeitos fixos de região e dia para o switchback. O estudo complementar usa o DiD intertemporal não normalizado de [de Chaisemartin e D’Haultfœuille](https://arxiv.org/abs/2007.04267), implementado em Python para um painel balanceado, tratamento binário e todas as regiões inicialmente desligadas. O tratamento é a política sorteada por região e dia. Uma impressão realizada depende do leilão e não herda a aleatoriedade da política.

Para a coorte cuja primeira ativação ocorre em F, calcule a média de Y(F+h) − Y(F−1) e desconte a mesma mudança entre regiões cuja primeira ativação é posterior a F+h ou nunca ocorre. Agregue as coortes proporcionalmente ao número de regiões que iniciaram com suporte. O horizonte h=0 corresponde ao primeiro efeito da referência (ℓ=1). O placebo mede a mudança de F−2 até F−1, com as coortes e controles de h=0. As regiões que voltam a zero continuam na trajetória tratada. O resultado em h é a diferença de conversão naquele dia entre a trajetória realizada e permanecer desligada, em média nas regiões com suporte. Não é a soma das vendas até h nem o efeito de cada reativação.

Os pressupostos são ausência de antecipação, tendências paralelas sob a política desligada e ausência de interferência entre regiões. A heterogeneidade varia por segmento em S04 e S04_S09. S09 e S04_S09 carregam exposições anteriores com persistência de 0,7. A verdade usa as probabilidades contrafactuais para as mesmas regiões e datas de cada contraste. O estimador recebe apenas alocação e conversão observada.

A variante original usa exatamente o sorteio do switchback. Na variante com reserva, um sorteio independente mantém 25% das regiões sem campanha. Com 20 regiões, são 5 referências permanentes. Essa mudança de desenho também altera a população analisada. O calendário original inverte o tratamento no mesmo dia da semana seguinte dentro de cada par de semanas. Com isso, os controles se esgotam cedo. Consulte `valid` antes de comparar horizontes. A composição pode variar e linhas sem suporte têm efeito ausente.

A inferência usa jackknife por região, removendo de uma vez todos os papéis da região como tratada e controle, mantendo as coortes elegíveis fixas. O IC t é aproximado e pontual, diferente da inferência do pacote DIDmultiplegtDYN. Exigimos ao menos dois controles por coorte e duas regiões iniciantes ao todo. Com poucos grupos, trate intervalos e placebos como diagnósticos. A implementação não cobre tratamentos contínuos, início no estado ligado nem estimativas normalizadas por dose.

## Cenários e parâmetros

Os JSON controlam população, geos, períodos, campanhas, sellers, SKUs, repetições, seed, nível de significância, taxa basal, efeitos, margem, desconto, frequência máxima, limiar e mecanismos. Use geos em múltiplos de dez e ao menos 14 dias de intervenção para a bateria conjunta. Preserve os identificadores ao editar os cenários, pois eles também selecionam as análises aplicáveis.

| Cenário | Mecanismo ativado |
|---|---|
| S00 e S01 | Nulo de conversão e referência aditiva com alcance de 50% |
| S02 e S03 | Seleção por demanda latente e alcance de 5%, 10%, 20% ou 80%, com S01 como referência de 50% |
| S04 e S05 | Heterogeneidade na escala logit por segmento e tendências regionais diferenciais |
| S06 e S07 | Liberação de mídia para 10% dos controles e ruído nas covariáveis da proxy |
| S08 e S09 | Spillover positivo dentro do geo e estoque de publicidade com persistência de 0,7 |
| S10 e S11 | Retornos decrescentes por frequência na escala logit e competição com verba limitada |
| S12 e S13 | Estoque limitado com substituição e placebo com efeito próprio |
| S14 | Seleção, heterogeneidade, baixo alcance, persistência e orçamento restrito |

## Limites para interpretação

Os resultados são simulados. Cinquenta repetições oferecem precisão limitada para poder e cobertura. O efeito por impressão se dilui ao incluir dias sem exposição. O baixo poder observado torna arriscado concluir que uma campanha é ineficaz com base em um teste isolado.

Os módulos avançados são didáticos. O pós-leilão estático não aprende com feedback de orçamento. A proxy usa rótulos simétricos simulados. O controle sintético, o ajuste temporal, a conclusão de matriz por regularização nuclear e o filtro gaussiano de nível local são aproximações próprias. A seleção de mercados e os pacotes GeoLift e CausalImpact completos ficam fora da implementação. Com poucos geos, ICs por grupo são aproximados. O ajuste CUPED ignora a incerteza adicional do coeficiente. O módulo bilateral mede um contraste sob interferência e usa vendas realizadas como verdade finita.

Ainda faltam uma grade ampla de tamanhos, contaminação e persistência, spillovers negativos, washout explícito, inferência por randomização para poucos clusters e estimativas de custo de oportunidade comercial. Alguns parâmetros estruturais, incluindo distribuições de choques, regras de mercado e hiperparâmetros dos estimadores, permanecem nos módulos Python.

## Leituras e referências metodológicas

- [Morris, White e Crowther, ADEMP](https://doi.org/10.1002/sim.8086) e [Johnson, Lewis e Nubbemeyer, Ghost Ads](https://doi.org/10.1509/jmr.15.0297).
- [Barajas e Bhamidipati, ghost bidding e desenho double-blind](https://www.yahooinc.com/research/publications/incrementality-testing-in-programmatic-advertising-enhanced-precision-with-double-blind-designs) e [Auction Throttling](https://arxiv.org/abs/2112.15155).
- [Baird et al., saturação](https://doi.org/10.1162/rest_a_00716), [Bojinov et al., switchback](https://doi.org/10.1287/mnsc.2022.4583) e [Johari et al., plataformas bilaterais](https://arxiv.org/abs/2002.05670).
- [Repositório GeoLift](https://github.com/facebookincubator/GeoLift).
