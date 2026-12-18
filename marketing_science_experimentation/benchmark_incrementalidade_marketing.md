# Prompt de implementação — Benchmark causal unificado de incrementalidade em marketing

## 1. Missão

Atue como cientista de dados sênior e pesquisador de inferência causal. Implemente em Python um laboratório de experimentação de marketing para um e-commerce sintético, usando um único processo gerador de dados (DGP) e diferentes desenhos experimentais. O objetivo é descobrir quanto cada abordagem recupera do efeito causal verdadeiro, em quais condições falha e quanto ganha ou perde em precisão.

Não entregue apenas uma explicação ou pseudocódigo: gere código executável, dados de exemplo, testes, resultados efetivamente calculados, gráficos e documentação. Use código simples, modular, legível e fácil de manter. Não invente resultados nem ajuste o DGP para favorecer um desenho. Os valores abaixo são parâmetros iniciais sugeridos, não resultados empíricos.

### Perguntas de pesquisa

- Mantendo o ambiente e, quando apropriado, o estimador DiD constantes, quanto da qualidade da inferência decorre do desenho experimental?
- Qual desenho recupera melhor o seu lift causal verdadeiro? Qual produz menos viés, menor RMSE, maior poder e cobertura adequada?
- Como baixa exposição, seleção algorítmica, heterogeneidade, competição, carryover e interferência alteram os resultados?
- Quais desenhos permitem responder à mesma pergunta causal e quais respondem a perguntas distintas?
- Qual é o custo em impressões, orçamento, população excluída e oportunidade comercial para obter determinada precisão?

Organize o estudo seguindo ADEMP: Aims, Data-generating mechanisms, Estimands, Methods, Performance measures.

## 2. Princípio central: um universo, múltiplos mundos experimentais

Não atribua todos os tratamentos simultaneamente na mesma tabela observada e depois tente interpretá-los como experimentos independentes. Gere um universo-base por repetição Monte Carlo e aplique diferentes políticas experimentais a cópias lógicas desse universo. Utilize as mesmas características pré-tratamento e os mesmos choques exógenos entre desenhos, quando possível (common random numbers).

Estrutura sugerida:

1. `generate_world(config, seed)` gera população, geografia, histórico, preferências, oportunidades, concorrência e números aleatórios exógenos.
2. `assign_design(world, design, seed)` define a randomização, elegibilidade e políticas de cada desenho.
3. `simulate_policy(world, assignment, config)` gera leilões, entrega, gasto, compras e receita, respeitando a dinâmica do mercado.
4. `compute_truth(world, design, config)` avalia políticas contrafactuais no simulador, sem fornecer informações privilegiadas ao estimador.
5. `estimate(observed_data, design, method)` usa somente informações observáveis pelo desenho.
6. `evaluate(estimates, truth)` compara os resultados.

O mesmo consumidor pode ter um resultado diferente sob diferentes políticas. Identifique cada linha experimental por `replication_id`, `scenario_id`, `design_id`, unidade e período. Mantenha o histórico pré-experimental idêntico entre políticas que compartilham o mesmo passado.

## 3. Configuração inicial

| Parâmetro | Modo rápido | Modo completo sugerido |
|---|---:|---:|
| Consumidores | 10.000 | 100.000 |
| Geografias | 20 | 100 |
| Dias pré-tratamento | 28 | 60 |
| Dias de intervenção | 28 | 30 |
| Dias pós-intervenção | 14 | 30 |
| Campanhas | 2 | 3 |
| Sellers | 30 | 500 |
| SKUs | 100 | 2.000 |
| Repetições Monte Carlo | 50 | 500–1.000 |
| Alocação padrão binária | 50/50 | 50/50 |
| Nível de significância | 5% | 5% |
| Seed mestre | 42 | 42 |

Todos os parâmetros devem estar em arquivo de configuração. Comece com um smoke test pequeno (por exemplo, 1.000 consumidores e 3 repetições), depois execute o modo rápido. Escale somente após validar a lógica. Reporte os modos efetivamente executados.

Evite o produto cartesiano consumidor × SKU × seller × dia. Use tabelas relacionais, arrays vetorizados e oportunidades esparsas. Para o núcleo básico, a unidade consumidor-dia é suficiente; agregue em consumidor-período ou geo-dia quando conveniente. Gere eventos de leilão e compra apenas quando necessários. Não armazene todas as repetições em memória.

## 4. DGP: ambiente econômico e comportamental

### 4.1 População e histórico

Simule características observáveis X e latentes U: renda ou poder de compra, recência, frequência e valor de compras (RFM), afinidade por categoria, atividade digital, sensibilidade a preço e publicidade, região e sazonalidade. Gere distribuição desigual de consumidores entre geografias e níveis de demanda regional.

Uma parametrização inicial possível para conversão diária sem intervenção é:

```text
eta0_it = alpha + X_i @ beta + U_i + geo_effect_g
          + day_effect_t + geo_trend_g * t + demand_shock_gt
p0_it = sigmoid(eta0_it)
Y0_it = 1[uniform_it < p0_it]
```

Calibre o intercepto para taxa de conversão realista para a unidade temporal escolhida (por exemplo, 0,5%–2% por dia; não confundir com taxa acumulada de campanha). Inclua efeito dia da semana e choques comuns. Permita tendências regionais diferenciais apenas nos cenários apropriados. Registre os parâmetros calibrados.

### 4.2 Motor de publicidade programática

Em cada oportunidade, simule:

- presença online e elegibilidade de campanha, correlacionadas com X e, nos cenários de seleção, com U;
- score de targeting e lance potencial da campanha, concorrentes e preço de reserva;
- vitória potencial no leilão, disponibilidade de inventário e renderização do anúncio;
- orçamento, pacing, throttling, limite de frequência, gasto e impressões;
- ação de bloqueio ou substituição conforme o desenho experimental.

Exemplo simplificado:

```text
opportunity = Bernoulli(sigmoid(a0 + X @ a + activity + optional_U))
bid = base_bid * exp(target_score) * budget_multiplier
would_win = opportunity & (bid > competing_bid) & inventory_available
would_render = would_win & render_available
exposed = would_render & delivery_allowed
```

O modelo inicial pode ter um único leilão potencial por consumidor-dia; na extensão, permita múltiplas oportunidades e competição entre campanhas. Diferencie oportunidade, lance, vitória, renderização e exposição efetiva. `would_render` só poderá ser usado pelo estimador quando o desenho realmente disponibilizar essa informação.

No cenário básico, torne a oportunidade contrafactual independente da alocação por construção. Em cenários avançados, orçamento compartilhado, aprendizado e atividade alterada por tratamentos anteriores podem quebrar essa invariância. Recompute o mercado sob cada política; não reutilize uma vitória potencial congelada quando a política alterar o próprio leilão.

### 4.3 Tratamentos e efeitos causais

Comece com um efeito aditivo homogêneo na probabilidade de conversão, por exemplo +0,005 por exposição diária binária (0,5 ponto percentual). Valide que probabilidades permanecem válidas; se houver clipping, o efeito verdadeiro deixa de ser constante e deve ser recalculado.

Depois implemente um modo realista na escala logit:

```text
eta_it(policy) = eta0_it
               + tau_i * f(frequency_it)
               + gamma_i * coupon_it
               + interaction * f(frequency_it) * coupon_it
               + spillover * exposure_of_other_users_gt
               + carryover * adstock_it
p_it(policy) = sigmoid(eta_it(policy))
Y_it(policy) = 1[uniform_it < p_it(policy)]
```

Use `f(frequency) = log1p(frequency)` ou outra curva de retornos decrescentes. Faça `tau_i` variar com covariáveis e eventualmente fatores latentes, incluindo segmentos de efeito nulo ou negativo. O coeficiente logit não é lift nem diferença de probabilidade: calcule resultados potenciais sob políticas contrastantes.

Para carryover, defina `adstock_it` a partir de exposições anteriores, sem contar a exposição atual duas vezes. Para spillover, exclua o próprio consumidor da média dos demais e defina a rede ou grupo de interferência. Adicione dinâmica de estoque, preço e sellers em extensão específica para marketplace.

### 4.4 Compras e indicadores econômicos

- Conversão binária diária como outcome principal; média de conversões por consumidor-dia ou total de compras por consumidor no período, sempre com unidade explícita.
- Receita por consumidor (incluindo zeros), GMV, margem líquida de descontos e custo de mídia como outcomes secundários.
- Para receita, gere ticket potencial a partir de categoria, renda e choques compartilhados, multiplicado pelo indicador de compra.
- Se usar cupom de 10% vs R$ 100, defina ofertas economicamente equivalentes em cada cesta elegível (por exemplo, 10% limitado a R$ 100 com compra mínima de R$ 1.000), diferenciando apenas a apresentação. Sem equivalência, o efeito mistura framing e incentivo econômico.
- Diferencie cupom ofertado e resgatado; não condicione a análise causal primária ao resgate pós-tratamento.

## 5. Modelo de dados

| Tabela | Colunas mínimas |
|---|---|
| `customers` | `customer_id`, `geo_id`, `segment`, covariáveis RFM, afinidades, características prévias |
| `geos` | `geo_id`, população, efeito regional, tendência |
| `calendar` | `date`, `period`, `day_of_week`, sazonalidade |
| `opportunities` | `customer_id`, `date`, `campaign_id`, `opportunity_id`, `eligible`, `bid`, `auction_win`, `rendered`, `cost` |
| `assignments` | `design_id`, `replication_id`, `assignment_unit`, `arm`, `assignment_probability`, `block_id`, `policy_id` |
| `observed_panel` | `customer_id`, `geo_id`, `date`, `arm`, `post`, `exposed`, `frequency`, `coupon_offered`, `conversion`, `revenue`, `cost`, sinais ghost disponíveis |
| `oracle` | IDs, potenciais probabilidades e outcomes por política, potenciais oportunidades, efeitos individuais quando definidos, parâmetros latentes |
| `estimates` | cenário, repetição, desenho, estimador, estimando, efeito, lift, erro-padrão, IC, ground truth, N, gasto, status |

Separe o oracle em módulo e arquivos próprios. O estimador não pode receber U, efeitos verdadeiros, outcomes potenciais ou rótulos contrafactuais indisponíveis no desenho real. Verifique o schema programaticamente. Defina claramente quais logs estão disponíveis para cada braço; não preencha `ghost_ad` com o oracle em desenhos que não o observam.

## 6. Desenhos experimentais a implementar

### 6.1 Núcleo obrigatório — publicidade individual

| Desenho | Implementação operacional | Estimando primário / cuidado |
|---|---|---|
| Randomized Holdout | Randomize clientes elegíveis; bloqueie a campanha no controle; mantenha todos na análise | ITT da política de habilitar campanha |
| Ghost Bids | Registre a oportunidade de lance que ocorreria sob elegibilidade comparável nos dois braços, antes da vitória; bloqueie o controle | ITT no estrato de oportunidade; não confundir lance com impressão |
| Ghost Ads | Identifique a impressão que ocorreria em ambos os braços, suprimindo-a no controle após decisão de entrega | Efeito no estrato potencialmente exposto, quando a classificação for invariante ao braço; não selecionar por exposição efetiva apenas no tratamento |
| Predicted Ghost Ads / proxy pseudo-ghost | Use previsão de oportunidade de exposição independente do braço, com features admissíveis e treinamento em dados históricos ou amostras independentes/cross-fitting | ITT no estrato predito; use IV quando suas hipóteses forem justificadas. Uma proxy simples não equivale à implementação original do paper |
| PSA Testing | Entregue anúncio placebo via mecanismo equivalente para o controle; mantenha informação da oportunidade de impressão | Efeito relativo ao placebo; testar hipótese de efeito nulo do placebo e diferenças de entrega/custo |
| Double-Blind Post-Auction | Mantenha a decisão de leilão cega ao braço até o ponto de supressão; modele o que acontece com pacing e feedback | Efeito da campanha na população definida pelo desenho; teste se a seleção e o orçamento permanecem comparáveis |
| Head-to-Head | Randomize entre campanha A e B ou entre enquadramentos de cupom equivalentes | Efeito diferencial B−A; não é incrementalidade vs ausência de campanha |
| Multi-Cell | Randomize entre controle puro, A e B | A−0, B−0 e B−A; ajuste multiplicidade quando aplicável |

Para Ghost Ads e Ghost Bids, implemente primeiro uma versão estática com classificação contrafactual bem definida no nível cliente (por exemplo, oportunidade/entrega potencial no período, invariável à política no cenário básico). Use o histórico desses mesmos clientes no DiD. Depois estresse a definição com seleção dinâmica dependente do tratamento. Condicionar a estratos definidos por variáveis pós-tratamento pode invalidar a comparação; explicite quando isso ocorrer.

Para Predicted Ghost Ads, consulte o artigo original antes de declarar reprodução fiel. Implemente inicialmente uma proxy didática simétrica em ambos os braços, com threshold pré-especificado ou score contínuo, e reporte desempenho preditivo (calibração, AUC, precisão, recall e taxa de seleção). Faça predição sem utilizar o outcome pós-campanha. Não declare que o contraste no estrato predito identifica automaticamente o efeito nos verdadeiramente expostos. Não trate propensity score de exposição como substituto da randomização.

### 6.2 Geografia, tempo e intensidade

| Desenho | Implementação operacional | Estimando primário / cuidado |
|---|---|---|
| Geo RCT | Randomize regiões, de preferência em blocos pareados por histórico | ITT da política regional; unidade de inferência = geo |
| Matched Markets | Escolha mercados comparáveis usando apenas pré-período, randomize dentro de pares quando possível | Efeito regional; sem randomização, requer hipóteses de identificação |
| GeoLift | Selecione geos com histórico prévio; compare o contraste DiD com controle sintético/Synthetic DiD em etapa adicional | Efeito agregado regional; não chamar um DiD simples de implementação completa do pacote GeoLift |
| Go-Dark | Suprima a mídia em geos tratados que já recebiam mídia no pré-período | Efeito de desligar vs manter, com sinal da política explícito |
| Heavy-Up | Aumente o orçamento ou multiplicador de lance (ex.: +30%) em geos tratados | Efeito de aumentar vs manter, não efeito de toda a mídia |
| Heavy-Down | Reduza o investimento (ex.: −30%) | Efeito de reduzir vs manter |
| Switchback | Randomize políticas por blocos de tempo em cada geo, balanceando dias da semana | Efeito de política temporal; inclua washout ou modelo de histórico de tratamentos |
| Geo Factorial | Randomize combinações de mídia e promoção por geo | Efeitos individuais e interação, com inferência por geo |

Go-Dark e Heavy-Up/Down pressupõem uma política de mídia ativa comum antes da intervenção. Gere esse histórico no mesmo motor e reutilize os choques exógenos. Não force igualdade de outcomes pré-tratamento com experimentos de campanha nova quando as políticas de base são diferentes.

### 6.3 Interferência, alocação e marketplace

| Desenho | Implementação operacional | Estimando primário / cuidado |
|---|---|---|
| Factorial 2×2 | Randomize mídia on/off × cupom on/off, preferencialmente em células equilibradas | Efeitos principais, condicionais e interação |
| Randomized Saturation | Randomize geos/grupos para saturações 0%, 20%, 50%, 80%, 100%; depois randomize indivíduos dentro de cada grupo | Efeitos diretos, indiretos e totais; não comparar tratados e não tratados dentro de saturações extremas onde um braço inexiste |
| Global Holdout | Mantenha grupo aleatório excluído de todas as campanhas especificadas ao longo do horizonte | Efeito cumulativo de uma política multicanal; modele persistência de alocação |
| Randomized Bid Testing | Randomize multiplicadores de lance ou incentivos de entrega antes do leilão | ITT de política de lance; IV para exposição somente se as hipóteses forem atendidas |
| Budget-Split | Compare experimentos com orçamento compartilhado vs orçamentos isolados e proporcionais ao tráfego, quando aplicável | Efeito de política sob cada regra de orçamento; avaliar interferência e custo |
| Two-Sided Randomization | Randomize consumidores e sellers/listings; modele matching, competição, estoques e deslocamento de demanda | Efeitos conjuntos e contrastes de política; requer inferência compatível com dependência nos dois lados |

Budget-Split e Double-Blind são mecanismos de implementação que podem ser combinados com outros desenhos, não necessariamente estimandos distintos. Para a randomização bilateral, não basta adicionar um `seller_id`: a simulação precisa representar como o tratamento modifica as interações entre os lados. Implemente uma versão simples de matching consumidor-seller, com capacidade de estoque finita, antes de interpretar esse desenho.

### 6.4 Extensão quase-experimental — segunda fase

Use o mesmo motor para gerar dados sem randomização individual direta e comparar os seguintes métodos, em módulo separado:

- Auction Throttling: probabilidade de participação registrada e variação exógena da admissão ao leilão; considere ponderação/IV conforme a identificação. Não assuma que o pacing endógeno seja instrumento válido.
- Regression Discontinuity: tratamento definido por threshold de uma variável contínua prévia; efeito local próximo ao limiar, com diagnóstico de continuidade e manipulação.
- Instrumental Variables: instrumento relevante e exógeno, com restrição de exclusão e monotonicidade quando necessárias para LATE.
- Synthetic Control, Synthetic DiD, BSTS/CausalImpact e Matrix Completion: contrafactual geográfico/temporal com hipóteses próprias e pré-período adequado.

Esses itens são mecanismos de identificação ou estimadores, não todos desenhos randomizados. Não os inclua no mesmo ranking de efeitos sem harmonizar o estimando e as condições.

## 7. Estimador principal: Difference-in-Differences

### 7.1 DiD de referência

Para desenhos binários estáveis com pré e pós, use inicialmente o contraste em níveis:

```text
DiD = (mean(Y_T_post) - mean(Y_T_pre))
    - (mean(Y_C_post) - mean(Y_C_pre))
```

Alternativamente, use regressão linear com efeitos fixos de unidade e tempo e interação entre alocação e período pós. Para painel balanceado de dois períodos, a diferença de médias das mudanças individuais é equivalente ao DiD simples. Para conversão binária, comece com modelo linear de probabilidade: interprete o coeficiente em pontos percentuais quando multiplicado por 100. Não use log de conversão individual com zeros.

Use todos os dias e usuários relevantes, inclusive aqueles sem compra. Defina se a média é por consumidor, consumidor-dia ou geo. Para comparações geográficas com pesos populacionais, fixe pesos pré-intervenção quando o objetivo é o efeito por consumidor e reporte também o efeito agregado em vendas quando relevante. Não confunda ponderação populacional com igualdade de peso entre regiões.

A alocação randomizada já permite um contraste pós-tratamento válido para o ITT. Use a diferença simples de médias pós como benchmark adicional e teste se DiD melhora ou piora a precisão. DiD não é necessariamente a opção mais eficiente em RCTs. Compare ANCOVA/CUPED em etapa secundária.

### 7.2 Adaptações necessárias

- Holdout, Ghost Bids, Ghost Ads, PSA e Head-to-Head: DiD por alocação no conjunto pertinente ao estimando, desde que esse conjunto seja definido de modo válido e simétrico.
- Multi-cell: use interações de braço × pós; obtenha os contrastes A−0, B−0 e B−A com sua covariância.
- Factorial: inclua mídia × pós, cupom × pós e mídia × cupom × pós. A interação causal aditiva é `mu11 - mu10 - mu01 + mu00` no pós, ou o contraste equivalente das mudanças quando se usa DiD.
- Geo: DiD com efeitos fixos e inferência no nível de randomização (geo ou pares/blocos). Não use erros-padrão de consumidor como se os tratamentos fossem independentes.
- Switchback: use contrastes de períodos alternados, efeitos de unidade e calendário e modelo de defasagens quando pertinente. O tratamento varia no tempo; não force uma dummy pós permanente. Quando o alvo é efeito de uma sequência de exposição, use estimador baseado no desenho e probabilidades das sequências.
- Saturation: estime contrastes por saturação e tratamento próprio, usando as probabilidades de ambos os estágios da randomização; ajuste a inferência por cluster.
- Two-sided: estime contrastes entre células de alocação e políticas; trate dependência por consumidor e seller/bloco de marketplace.

O objetivo é manter uma lógica comum de comparação de mudanças onde ela é válida, e não forçar uma fórmula inadequada a todos os desenhos. Marque cada método como `did_standard`, `did_adapted`, `design_based` ou `not_identified`, conforme aplicável.

### 7.3 Não compliance e exposição

Em desenhos com alocação Z e exposição D, reporte o ITT e o primeiro estágio:

```text
ITT_Y = DiD(Y | Z)
ITT_D = DiD(D | Z)
Wald = ITT_Y / ITT_D
```

A interpretação de Wald como LATE depende de relevância, exogeneidade, exclusão, monotonicidade e ausência de interferência relevante, além da definição de D (por exemplo, alguma exposição em toda a janela versus exposição diária). Não divida o lift relativo pela taxa de exposição indiscriminadamente. A frequência é um tratamento de dose e pode exigir estimandos diferentes. Para IV, reporte IC compatível com a incerteza do numerador e denominador; marque instrumentos fracos e não produza razões instáveis como se fossem resultados confiáveis.

## 8. Ground truth, estimandos e lift

Este é o requisito metodológico mais importante. Não compare lifts brutos de desenhos distintos como se todos estimassem a mesma quantidade.

Defina cada estimando por: população, unidade, outcome, horizonte, política de tratamento, política de comparação, escala e ponderação. Use o simulador para obter o resultado potencial de cada política, preservando choques exógenos e recomputando variáveis endógenas.

Para duas políticas a e b em uma população S:

```text
mu_a = mean(E[Y(a) | world] for S)
mu_b = mean(E[Y(b) | world] for S)
true_effect = mu_a - mu_b
true_lift = 100 * (mu_a - mu_b) / mu_b
```

Para estimandos envolvendo vendas acumuladas, some sobre a janela primeiro, mantendo a mesma população e unidade. Quando efeitos dependem da trajetória, defina as políticas sobre toda a sequência temporal. Em cenários de interferência, resultados potenciais dependem da política de alocação do mercado ou da distribuição dos tratamentos dos demais, não apenas de `Y_i(0)` e `Y_i(1)`.

Prefira médias de probabilidades/resultados esperados quando o alvo é efeito médio condicional ao universo gerado. Use outcomes potenciais realizados com números aleatórios compartilhados em uma análise adicional quando desejar efeito finito realizado. Declare qual alvo é utilizado. Em desenhos que exigem média sobre alocações ou trajetórias, integre sobre a distribuição apropriada ou simule contrafactuais suficientes para aproximá-la; reporte erro Monte Carlo do oracle se relevante.

### 8.1 Lift estimado com DiD

Na versão aditiva, estime o nível contrafactual pós do tratamento por:

```text
mu_T_post_cf = mean(Y_T_pre) + mean(Y_C_post) - mean(Y_C_pre)
lift_hat = 100 * DiD / mu_T_post_cf
```

Use denominador consistente com o estimando. Se denominador for zero, negativo ou instável, sinalize e não force porcentagem. Para desenho head-to-head, a referência é a política A; para Go-Dark, a referência é manter mídia. Para interações e spillovers, priorize efeitos absolutos e defina um denominador explícito caso reporte lift. Não confunda percentuais relativos com pontos percentuais. Em desenhos IV, o lift entre compliers requer identificar também o nível contrafactual adequado dos compliers; sem isso, reporte apenas LATE absoluto.

### 8.2 Exemplo didático de comparação válida

Suponha um efeito homogêneo de +1 p.p. entre potencialmente expostos, exposição de 20%, ausência de spillovers e taxa contrafactual uniforme de 5%.

| Estimando | Efeito absoluto verdadeiro | Lift relativo verdadeiro |
|---|---:|---:|
| ITT sobre todos os elegíveis | +0,2 p.p. | +4% |
| Efeito entre potencialmente expostos | +1,0 p.p. | +20% |

Os dois podem ser recuperados sem viés. O segundo não implica que a campanha gerou cinco vezes mais vendas. Com taxas basais heterogêneas, nem mesmo a razão dos lifts segue necessariamente a taxa de exposição.

### 8.3 Dois painéis de comparação

1. **Estimando nativo:** compare cada estimador com a verdade correspondente, avaliando viés e recuperação de efeito.
2. **Estimando harmonizado:** compare desenhos que identificam a mesma política, população, escala e horizonte. No cenário básico, é possível mapear estratos de oportunidade para ITT populacional usando pesos e hipóteses explicitadas (por exemplo, efeito zero fora do estrato e mesma política de entrega). Quando isso não for identificável, não harmonize artificialmente; use painel separado.

## 9. Cenários e experimentos Monte Carlo

Implemente configurações independentes e combináveis. Use primeiro um cenário limpo, depois altere um mecanismo por vez e, por último, combine mecanismos em um cenário realista. Não execute todo o produto cartesiano de parâmetros de início.

| ID | Cenário | Variação sugerida |
|---|---|---|
| S00 | Nulo | Todos os efeitos causais das intervenções em análise iguais a zero |
| S01 | Ideal | Randomização correta, efeito homogêneo, sem interferência, exposição ~50% |
| S02 | Seleção algorítmica | Targeting correlacionado com demanda natural e fatores latentes |
| S03 | Exposição baixa | 5%, 10%, 20%, 50%, 80% de exposição potencial na janela, calibradas no DGP |
| S04 | Heterogeneidade | Efeitos distintos por segmento, incluindo nulos e negativos |
| S05 | Tendências diferenciais | Choques e tendências relacionados à seleção; mostrar diferença entre randomização e escolha endógena de geos |
| S06 | Contaminação | Exposição em controles de 5%, 10% e 20% quando compatível com a política |
| S07 | Predição imperfeita | Deteriorar qualidade da proxy ghost e avaliar calibração |
| S08 | Spillovers | Efeitos positivos e negativos de saturação de outros consumidores |
| S09 | Carryover | Diferentes persistências/defasagens e duração de washout |
| S10 | Retornos decrescentes | Saturação por frequência, orçamento e curvas de resposta não lineares |
| S11 | Competição/orçamento | Campanhas concorrentes, orçamento compartilhado vs dividido, pacing e feedback de entrega |
| S12 | Marketplace | Restrição de estoque, deslocamento de demanda entre sellers e canibalização de SKUs |
| S13 | Placebo não neutro | PSA com efeito próprio ou entrega diferente |
| S14 | Realista combinado | Seleção, heterogeneidade, baixa exposição, carryover e orçamento limitado |

Adicione variações de tamanho amostral, número de clusters, duração do teste e qualidade do modelo ghost. Calibre taxas por janela ou por dia explicitamente; não trate a taxa diária de impressão como taxa de usuários expostos na campanha inteira. Para nulo e alternativas, escolha contrastes coerentes: por exemplo, interação nula não implica efeitos principais nulos. Use seeds independentes por repetição e substreams reprodutíveis por mecanismo; utilize common random numbers para contrastes pareados, sem tornar a randomização dependente de outcomes.

## 10. Métricas de desempenho

Para cada cenário, desenho, estimador e estimando, registre estimativa `theta_hat_r`, verdade `theta_r`, IC e custo. Seja `error_r = theta_hat_r - theta_r`:

```text
bias = mean(error_r)
rmse = sqrt(mean(error_r**2))
mae = mean(abs(error_r))
coverage = mean(ci_low_r <= theta_r <= ci_high_r)
power = proportion(reject H0 when the target is nonzero)
type_I_error = proportion(reject H0 when the target is zero)
```

Reporte também desvio-padrão das estimativas, desvio-padrão dos erros (importante se a verdade varia entre mundos), erro-padrão médio, largura média dos ICs, taxa de falhas, tamanho efetivo, taxa de exposição por braço, primeiro estágio, gasto, impressões, conversões incrementais e iROAS quando o custo incremental for definido e não nulo. Para iROAS, use receita incremental / gasto incremental; não use gasto total como denominador sem identificar essa escolha.

Calcule erro Monte Carlo das métricas (por exemplo, `sd(error)/sqrt(R)` para viés, e `sqrt(p*(1-p)/R)` para proporções), e diferenças pareadas de desempenho entre métodos quando as repetições compartilham o universo. Use intervalos ou bootstrap por repetição para métricas não lineares. Não interprete diferenças pequenas como conclusivas com apenas 50 repetições. Reporte lift médio, lift verdadeiro médio e RMSE de lift separadamente das métricas em unidades absolutas. Evite razão de recuperação quando a verdade for próxima de zero; caso contrário, reporte `100 * estimated_effect / true_effect` com regra explícita de estabilidade.

Para ICs de efeitos, respeite a randomização: unidade cliente para painéis individuais, geo para desenho geográfico, blocos de randomização para switchback e procedimentos apropriados para dependência em marketplace. Para poucos clusters, considere inferência por randomização ou wild cluster bootstrap, com hipóteses e limitações explícitas. Na escala de lift, propague a incerteza do denominador. Não misture cobertura de lift com cobertura do efeito absoluto.

## 11. Entregáveis e visualizações

Produza uma tabela de resultados por desenho, cenário, estimando e estimador, com colunas no mínimo:

```text
scenario_id, design_id, estimator, estimand_id, population, outcome,
true_effect, mean_estimated_effect, true_lift, mean_estimated_lift,
bias, rmse, mae, empirical_sd, error_sd, mean_se, coverage, power,
type_I_error, mean_ci_width, exposure_treatment, exposure_control,
mean_n, mean_cost, failure_rate, n_replications, mcse_bias, mcse_coverage
```

Gere, a partir dos resultados efetivamente computados:

- gráfico do lift verdadeiro vs recuperado, separado por estimando;
- boxplots/violinos dos erros de estimação por desenho;
- RMSE e viés por taxa de exposição;
- cobertura de IC com linha nominal de 95%, poder e erro tipo I;
- heatmap desenho × cenário para RMSE e cobertura, dentro de estimandos comparáveis;
- curvas de orçamento/frequência vs conversão e retorno incremental;
- gráficos de efeitos principais, interação e spillover;
- exemplos de séries pré/pós, balanceamento, first stage e diagnostics da proxy ghost.

Inclua um exemplo de interpretação para cada desenho e uma seção de limitações. Não produza ranking global com estimandos incompatíveis. Separe resultados simulados de evidência empírica real de um e-commerce.

## 12. Estrutura de projeto sugerida

```text
incrementality_benchmark/
  README.md
  requirements.txt
  configs/
    smoke.yaml
    quick.yaml
    full.yaml
  src/
    dgp.py
    auction.py
    designs.py
    oracle.py
    estimators.py
    metrics.py
    simulation.py
    plots.py
  tests/
    test_dgp.py
    test_designs.py
    test_estimators.py
    test_oracle.py
  run.py
  outputs/
    example_data.parquet
    replication_results.parquet
    summary.csv
    figures/
    report.md
```

Prefira NumPy, pandas ou Polars, SciPy, statsmodels, scikit-learn, matplotlib, PyArrow e pytest quando necessários. Evite dependências desnecessárias e frameworks complexos. Separe geração, alocação, estimador e oracle. Use funções pequenas, type hints quando úteis e configuração externa. Garanta que não haja dependência de APIs, dados comerciais reais ou serviços pagos.

Comandos sugeridos (adapte à implementação):

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python run.py --config configs/smoke.yaml
python run.py --config configs/quick.yaml
python run.py --config configs/full.yaml
```

Forneça no README os comandos que realmente funcionam, os parâmetros configuráveis e os recursos computacionais utilizados. Use processamento em lotes e salve métricas por repetição; mantenha microdados somente de algumas repetições ilustrativas. Paralelização é opcional, desde que preserve seeds e reprodutibilidade.

## 13. Testes e critérios de aceitação

1. Mesma seed e configuração reproduzem resultados; streams entre repetições são distintos.
2. Antes do tratamento, todos os mundos com a mesma política prévia têm os mesmos outcomes e covariáveis.
3. No cenário nulo, não há efeito causal no oracle para os contrastes definidos; a taxa de falso positivo deve ser avaliada com incerteza Monte Carlo.
4. No cenário ideal, efeitos homogêneos e exposição perfeitamente observável permitem comparar DiD e diferença de médias com a verdade; avaliar viés dentro de tolerância justificada por MCSE, sem exigir que uma realização isolada seja exata.
5. O holdout não recebe a campanha no cenário sem contaminação; bloqueio, orçamento e frequência respeitam as regras.
6. Ghost ad é subconjunto de oportunidade de lance no motor básico; o estrato contrafactual é independente do braço no cenário estático e indisponível ao estimador nos demais desenhos.
7. Predição de ghost sem leakage de alocação, outcome pós-tratamento ou oracle; validação fora da amostra.
8. Head-to-head, multi-cell e factorial recuperam contrastes coerentes, inclusive identidade B−A = (B−0)−(A−0) quando calculados sobre a mesma população/escala.
9. Na ausência de interferência, efeitos indiretos de saturação devem ser nulos no oracle; com interferência, medir efeitos diretos e indiretos separadamente.
10. Com carryover zero, switchback pode recuperar efeito contemporâneo; com carryover ativo, comparar especificação ingênua e especificação apropriada.
11. Go-Dark e Heavy-Up/Down usam a referência correta; sinais e denominadores são consistentes com a política aplicada.
12. Testar divisões por zero, ausência de braços em clusters, instrumentos fracos, dados esparsos e não convergência. Não descartar falhas silenciosamente.
13. Não usar dados privilegiados na estimação. Testar essa separação por schema e interfaces.
14. Toda tabela e figura deve ser gerada por código a partir dos resultados salvos, sem valores escritos manualmente.

## 14. Ordem de implementação

- **Fase 1:** DGP básico, holdout, Ghost Bids, Ghost Ads, proxy predita, DiD, oracle e Monte Carlo; testes de nulo e exposição baixa.
- **Fase 2:** PSA, double-blind, head-to-head, multi-cell, factorial, global holdout, Geo RCT, matched markets, Go-Dark, Heavy-Up/Down e comparação de precisão.
- **Fase 3:** switchback, saturação, orçamento compartilhado/dividido, randomized bids, interferência e marketplace bilateral.
- **Fase 4:** GeoLift/controle sintético e desenhos quase-experimentais; cruze desenhos e estimadores (DiD, diferença de médias, ANCOVA, CUPED, IV, Synthetic DiD, eventualmente DML/Causal Forest para heterogeneidade).

O núcleo funcional deve preceder extensões sofisticadas. Se alguma fase não puder ser executada, entregue as fases concluídas, identifique as funcionalidades pendentes e não apresente resultados fictícios. Ao finalizar, explique o DGP, estimandos, decisões técnicas, resultados, limitações e como reproduzir. O objetivo é permitir extensão futura a novos desenhos e cenários sem reescrever a simulação.

## 15. Referências iniciais

- Johnson, G. A., Lewis, R. A., & Nubbemeyer, E. I. (2017). *Ghost Ads: Improving the Economics of Measuring Online Ad Effectiveness*. Journal of Marketing Research. https://doi.org/10.1509/jmr.15.0297 — metodologia original de Ghost Ads e Predicted Ghost Ads; conferir detalhes antes de reproduzir.
- Morris, T. P., White, I. R., & Crowther, M. J. (2019). *Using simulation studies to evaluate statistical methods*. Statistics in Medicine. https://doi.org/10.1002/sim.8086 — framework ADEMP, métricas e incerteza Monte Carlo.
- Bojinov, I., Simchi-Levi, D., & Zhao, J. (2023). *Design and Analysis of Switchback Experiments*. Management Science. https://doi.org/10.1287/mnsc.2022.4583 — randomização temporal e carryover.

Para as extensões, busque e valide as referências primárias de double-blind post-auction, Ghost Bids, auction throttling, experimentos de saturação, randomização bilateral e GeoLift. A terminologia operacional deste documento não constitui uma taxonomia acadêmica universal. O termo pseudo-ghost é usado como rótulo de proxy didática, não como sinônimo estabelecido de Predicted Ghost Ads.

## 16. Resultado esperado do projeto

Um benchmark reproduzível que permita distinguir:

1. qual efeito causal cada desenho realmente identifica;
2. quanto desse efeito é recuperado pelo estimador sob condições ideais e adversas;
3. quanto da diferença de desempenho provém do desenho versus do estimador;
4. qual precisão é obtida por unidade de custo experimental;
5. quais conclusões são sustentadas pela simulação e quais dependem de hipóteses adicionais.

Título de trabalho: **A Unified Monte Carlo Framework for Benchmarking Incrementality Testing Designs in Digital Marketing**.
