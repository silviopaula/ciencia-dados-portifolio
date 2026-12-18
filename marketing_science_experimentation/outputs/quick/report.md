# Incrementalidade em dados sintéticos

25,400 estimativas em 50 repetições por configuração. 0 falhas. Intervalos nominais de 95%.

## Cenário ideal por estimando

Conversão diária em pontos percentuais. Cada linha usa sua própria população de referência. A cobertura tem incerteza Monte Carlo.

| Desenho | Contraste | Método | Verdade | Média | RMSE | Cobertura ± EP MC |
|---|---|---|---:|---:|---:|---:|
| double_blind | A-0 | did | 0.0112 | 0.0173 | 0.0473 | 96.0% ± 2.8% |
| factorial | coupon | did | 0.1345 | 0.1279 | 0.0559 | 92.0% ± 3.8% |
| factorial | interaction | did | 0.0022 | 0.0358 | 0.1104 | 98.0% ± 2.0% |
| factorial | media | did | 0.0123 | 0.0051 | 0.0420 | 96.0% ± 2.8% |
| factorial | media_coupon | did | 0.0135 | 0.0230 | 0.0684 | 96.0% ± 2.8% |
| factorial | media_no_coupon | did | 0.0112 | -0.0128 | 0.0702 | 96.0% ± 2.8% |
| geo_factorial | coupon | did | 0.1345 | 0.1270 | 0.0577 | 98.0% ± 2.0% |
| geo_factorial | interaction | did | 0.0022 | -0.0140 | 0.1102 | 100.0% ± 0.0% |
| geo_factorial | media | did | 0.0124 | 0.0151 | 0.0531 | 100.0% ± 0.0% |
| geo_factorial | media_coupon | did | 0.0135 | 0.0081 | 0.0652 | 100.0% ± 0.0% |
| geo_factorial | media_no_coupon | did | 0.0112 | 0.0221 | 0.0864 | 94.0% ± 3.4% |
| geo_rct | A-0 | did | 0.0112 | -0.0043 | 0.0541 | 98.0% ± 2.0% |
| ghost_ads | A-0 | did | 0.0225 | 0.0229 | 0.0777 | 96.0% ± 2.8% |
| ghost_bids | A-0 | did | 0.0114 | 0.0135 | 0.0483 | 98.0% ± 2.0% |
| global_holdout | all-0 | did | 0.0224 | 0.0280 | 0.0435 | 100.0% ± 0.0% |
| go_dark | go_dark-maintain | did | -0.0112 | 0.0123 | 0.0633 | 94.0% ± 3.4% |
| head_to_head | B-A | did | 0.0045 | -0.0075 | 0.0481 | 94.0% ± 3.4% |
| heavy_down | heavy_down-maintain | did | -0.0066 | 0.0168 | 0.0634 | 94.0% ± 3.4% |
| heavy_up | heavy_up-maintain | did | 0.0066 | 0.0303 | 0.0638 | 94.0% ± 3.4% |
| holdout | A-0 | did | 0.0112 | 0.0129 | 0.0474 | 98.0% ± 2.0% |
| matched_markets | A-0 | did | 0.0112 | 0.0042 | 0.0506 | 96.0% ± 2.8% |
| multi_cell | A-0 | did | 0.0112 | 0.0235 | 0.0582 | 94.0% ± 3.4% |
| multi_cell | B-0 | did | 0.0157 | 0.0193 | 0.0575 | 96.0% ± 2.8% |
| multi_cell | B-A | did | 0.0045 | -0.0042 | 0.0528 | 98.0% ± 2.0% |
| predicted_proxy | A-0 | did | 0.0189 | 0.0216 | 0.0805 | 94.0% ± 3.4% |
| psa | A-PSA | did | 0.0112 | 0.0129 | 0.0474 | 98.0% ± 2.0% |
| randomized_bid | high-low | did | 0.0132 | 0.0190 | 0.0424 | 98.0% ± 2.0% |
| saturation | indirect_0.2 | between_geo | 0.0000 | -0.0028 | 0.0864 | 98.0% ± 2.0% |
| saturation | indirect_0.5 | between_geo | 0.0000 | -0.0035 | 0.1089 | 98.0% ± 2.0% |
| saturation | indirect_0.8 | between_geo | 0.0000 | -0.0129 | 0.1372 | 96.0% ± 2.8% |
| saturation | total | between_geo | 0.0112 | 0.0045 | 0.0840 | 88.0% ± 4.6% |
| saturation | direct_0.2 | within_geo | 0.0112 | -0.0016 | 0.1239 | 98.0% ± 2.0% |
| saturation | direct_0.5 | within_geo | 0.0112 | 0.0217 | 0.1252 | 94.0% ± 3.4% |
| saturation | direct_0.8 | within_geo | 0.0112 | 0.0227 | 0.1218 | 98.0% ± 2.0% |
| switchback | current_day | contemporary | 0.0169 | 0.0081 | 0.0378 | 96.0% ± 2.8% |
| switchback | current_day | lag_adjusted | 0.0169 | 0.0083 | 0.0373 | 96.0% ± 2.8% |
| synthetic_markets | treated_geos | did_geo | 0.0113 | 0.0004 | 0.0633 | 96.0% ± 2.8% |
| synthetic_markets | treated_geos | local_level | 0.0113 | -0.0077 | 0.0843 | 96.0% ± 2.8% |
| synthetic_markets | treated_geos | matrix_completion | 0.0113 | 0.3394 | 0.3385 | 20.0% ± 5.7% |
| synthetic_markets | treated_geos | synthetic | 0.0113 | 0.0411 | 0.1137 | 100.0% ± 0.0% |
| synthetic_markets | treated_geos | synthetic_did | 0.0113 | 0.0097 | 0.0590 | 94.0% ± 3.4% |

## Comparação na população elegível

O efeito fora do estrato ghost é zero por construção. A ponderação pelo tamanho do estrato permite comparar os erros na mesma escala.

- double_blind (cuped) teve viés de -0.0031 p.p. e RMSE de 0.0325 p.p.
- double_blind (did) teve viés de 0.0061 p.p. e RMSE de 0.0473 p.p.
- double_blind (post) teve viés de -0.0045 p.p. e RMSE de 0.0325 p.p.
- ghost_ads (cuped) teve viés de -0.0016 p.p. e RMSE de 0.0245 p.p.
- ghost_ads (did) teve viés de 0.0002 p.p. e RMSE de 0.0389 p.p.
- ghost_ads (post) teve viés de -0.0019 p.p. e RMSE de 0.0248 p.p.
- ghost_bids (cuped) teve viés de 0.0002 p.p. e RMSE de 0.0314 p.p.
- ghost_bids (did) teve viés de 0.0020 p.p. e RMSE de 0.0474 p.p.
- ghost_bids (post) teve viés de -0.0001 p.p. e RMSE de 0.0319 p.p.
- holdout (cuped) teve viés de -0.0002 p.p. e RMSE de 0.0320 p.p.
- holdout (did) teve viés de 0.0016 p.p. e RMSE de 0.0474 p.p.
- holdout (post) teve viés de -0.0006 p.p. e RMSE de 0.0325 p.p.

## Precisão e poder no holdout

- cuped teve RMSE de 0.0320 p.p. (intervalo bootstrap de 95% de 0.0261 a 0.0371), poder de 4.0% e erro Monte Carlo do poder de 2.8%.
- did teve RMSE de 0.0474 p.p. (intervalo bootstrap de 95% de 0.0408 a 0.0539), poder de 4.0% e erro Monte Carlo do poder de 2.8%.
- post teve RMSE de 0.0325 p.p. (intervalo bootstrap de 95% de 0.0264 a 0.0377), poder de 2.0% e erro Monte Carlo do poder de 2.0%.

Consulte o README para hipóteses, unidades, limitações e interpretação.

![01_lift](figures/01_lift.png)

![02_alcance](figures/02_alcance.png)

![03_harmonizado](figures/03_harmonizado.png)

![04_diagnostico](figures/04_diagnostico.png)

![05_interferencia](figures/05_interferencia.png)

![06_campanha](figures/06_campanha.png)

![07_retorno](figures/07_retorno.png)