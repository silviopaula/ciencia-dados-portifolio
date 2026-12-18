# Incrementalidade em dados sintéticos

1,524 estimativas em 3 repetições por configuração. 6 falhas. Intervalos nominais de 95%.

## Cenário ideal por estimando

Conversão diária em pontos percentuais. Cada linha usa sua própria população de referência. A cobertura tem incerteza Monte Carlo.

| Desenho | Contraste | Método | Verdade | Média | RMSE | Cobertura ± EP MC |
|---|---|---|---:|---:|---:|---:|
| double_blind | A-0 | did | 0.0212 | 0.1286 | 0.1480 | 100.0% ± 0.0% |
| factorial | coupon | did | 0.1355 | -0.0651 | 0.3218 | 66.7% ± 27.2% |
| factorial | interaction | did | 0.0042 | 0.1873 | 0.4341 | 100.0% ± 0.0% |
| factorial | media | did | 0.0234 | -0.0651 | 0.1751 | 100.0% ± 0.0% |
| factorial | media_coupon | did | 0.0255 | 0.0286 | 0.3300 | 100.0% ± 0.0% |
| factorial | media_no_coupon | did | 0.0212 | -0.1587 | 0.2160 | 100.0% ± 0.0% |
| geo_factorial | coupon | did | 0.1354 | 0.0189 | 0.1702 | 100.0% ± 0.0% |
| geo_factorial | interaction | did | 0.0042 | 0.5230 | 0.6364 | 100.0% ± 0.0% |
| geo_factorial | media | did | 0.0230 | -0.0498 | 0.2164 | 100.0% ± 0.0% |
| geo_factorial | media_coupon | did | 0.0250 | 0.2117 | 0.2302 | 100.0% ± 0.0% |
| geo_factorial | media_no_coupon | did | 0.0209 | -0.3113 | 0.4932 | 100.0% ± 0.0% |
| geo_rct | A-0 | did | 0.0209 | -0.0756 | 0.1728 | 100.0% ± 0.0% |
| ghost_ads | A-0 | did | 0.0425 | 0.0636 | 0.1995 | 100.0% ± 0.0% |
| ghost_bids | A-0 | did | 0.0231 | 0.0025 | 0.1817 | 100.0% ± 0.0% |
| global_holdout | all-0 | did | 0.0421 | -0.1000 | 0.1637 | 100.0% ± 0.0% |
| go_dark | go_dark-maintain | did | -0.0209 | 0.0270 | 0.1477 | 100.0% ± 0.0% |
| head_to_head | B-A | did | 0.0085 | 0.2524 | 0.2445 | 100.0% ± 0.0% |
| heavy_down | heavy_down-maintain | did | -0.0109 | 0.0282 | 0.1453 | 100.0% ± 0.0% |
| heavy_up | heavy_up-maintain | did | 0.0086 | 0.0525 | 0.1497 | 100.0% ± 0.0% |
| holdout | A-0 | did | 0.0212 | 0.0556 | 0.2171 | 100.0% ± 0.0% |
| matched_markets | A-0 | did | 0.0209 | 0.0064 | 0.0422 | 100.0% ± 0.0% |
| multi_cell | A-0 | did | 0.0212 | -0.0766 | 0.4795 | 66.7% ± 27.2% |
| multi_cell | B-0 | did | 0.0297 | 0.1403 | 0.2795 | 100.0% ± 0.0% |
| multi_cell | B-A | did | 0.0085 | 0.2169 | 0.3954 | 100.0% ± 0.0% |
| predicted_proxy | A-0 | did | 0.0345 | 0.1704 | 0.3035 | 100.0% ± 0.0% |
| psa | A-PSA | did | 0.0212 | 0.0556 | 0.2171 | 100.0% ± 0.0% |
| randomized_bid | high-low | did | 0.0195 | 0.0111 | 0.1170 | 100.0% ± 0.0% |
| saturation | indirect_0.2 | between_geo | 0.0000 | -0.3846 | 0.4407 | 66.7% ± 27.2% |
| saturation | indirect_0.5 | between_geo | 0.0000 | -0.0809 | 0.2224 | 66.7% ± 27.2% |
| saturation | indirect_0.8 | between_geo | 0.0000 | -0.0996 | 0.3724 | 100.0% ± 0.0% |
| saturation | total | between_geo | 0.0209 | 0.1249 | 0.3458 | 66.7% ± 27.2% |
| saturation | direct_0.2 | within_geo | 0.0209 | 0.4579 | 0.6615 | 100.0% ± 0.0% |
| saturation | direct_0.5 | within_geo | 0.0209 | -0.5727 | 0.5995 | 100.0% ± 0.0% |
| saturation | direct_0.8 | within_geo | 0.0209 | -0.3011 | 0.4117 | 100.0% ± 0.0% |
| switchback | current_day | contemporary | 0.0313 | 0.0700 | 0.1491 | 100.0% ± 0.0% |
| switchback | current_day | lag_adjusted | 0.0313 | 0.0618 | 0.1475 | 100.0% ± 0.0% |
| synthetic_markets | treated_geos | did_geo | 0.0215 | -0.1660 | 0.2285 | 100.0% ± 0.0% |
| synthetic_markets | treated_geos | local_level | 0.0215 | -0.2890 | 0.3785 | 100.0% ± 0.0% |
| synthetic_markets | treated_geos | matrix_completion | 0.0215 | 0.4522 | 0.4577 | 66.7% ± 27.2% |
| synthetic_markets | treated_geos | synthetic | 0.0215 | -0.1171 | 0.1810 | 100.0% ± 0.0% |
| synthetic_markets | treated_geos | synthetic_did | 0.0215 | -0.0053 | 0.2480 | 100.0% ± 0.0% |

## Comparação na população elegível

O efeito fora do estrato ghost é zero por construção. A ponderação pelo tamanho do estrato permite comparar os erros na mesma escala.

- double_blind (cuped) teve viés de 0.0773 p.p. e RMSE de 0.0972 p.p.
- double_blind (did) teve viés de 0.1073 p.p. e RMSE de 0.1480 p.p.
- double_blind (post) teve viés de 0.0740 p.p. e RMSE de 0.0915 p.p.
- ghost_ads (cuped) teve viés de -0.0963 p.p. e RMSE de 0.0996 p.p.
- ghost_ads (did) teve viés de 0.0106 p.p. e RMSE de 0.0998 p.p.
- ghost_ads (post) teve viés de -0.1122 p.p. e RMSE de 0.1199 p.p.
- ghost_bids (cuped) teve viés de -0.1315 p.p. e RMSE de 0.1443 p.p.
- ghost_bids (did) teve viés de -0.0185 p.p. e RMSE de 0.1673 p.p.
- ghost_bids (post) teve viés de -0.1465 p.p. e RMSE de 0.1529 p.p.
- holdout (cuped) teve viés de -0.1124 p.p. e RMSE de 0.1341 p.p.
- holdout (did) teve viés de 0.0343 p.p. e RMSE de 0.2171 p.p.
- holdout (post) teve viés de -0.1324 p.p. e RMSE de 0.1432 p.p.

## Precisão e poder no holdout

- cuped teve RMSE de 0.1341 p.p. (intervalo bootstrap de 95% de 0.0232 a 0.2022), poder de 0.0% e erro Monte Carlo do poder de 0.0%.
- did teve RMSE de 0.2171 p.p. (intervalo bootstrap de 95% de 0.0118 a 0.3169), poder de 0.0% e erro Monte Carlo do poder de 0.0%.
- post teve RMSE de 0.1432 p.p. (intervalo bootstrap de 95% de 0.0688 a 0.2022), poder de 0.0% e erro Monte Carlo do poder de 0.0%.

## Diagnóstico de falhas

- S03_05 · predicted_proxy · insufficient_units em 6 estimativas.

Consulte o README para hipóteses, unidades, limitações e interpretação.

![01_lift](figures/01_lift.png)

![02_alcance](figures/02_alcance.png)

![03_harmonizado](figures/03_harmonizado.png)

![04_diagnostico](figures/04_diagnostico.png)

![05_interferencia](figures/05_interferencia.png)

![06_campanha](figures/06_campanha.png)

![07_retorno](figures/07_retorno.png)