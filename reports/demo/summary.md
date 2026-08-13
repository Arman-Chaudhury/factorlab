# factorlab demo (synthetic market) summary

Forward-return horizon h = 21 trading days. IC t-stats and Fama-MacBeth standard errors are Newey-West (Bartlett kernel, lag = h). Benjamini-Hochberg FDR at q = 0.05 across the factor family.

## Factor family

|  | mean IC | IC IR (ann) | IC NW t | FM premium | FM NW t | FM p | BH-adj p | BH significant |
|---|---|---|---|---|---|---|---|---|
| momentum | 0.0768 | 2.7002 | 9.6869 | 0.0073 | 10.1982 | 0.0000 | 0.0000 | yes |
| reversal | -0.0366 | -1.3175 | -6.1755 | -0.0031 | -5.2931 | 0.0000 | 0.0000 | yes |
| low_vol | 0.0036 | 0.0854 | 0.3092 | 0.0000 | 0.0199 | 0.9841 | 0.9841 | no |
| illiquidity | -0.0239 | -0.9224 | -3.4938 | -0.0001 | -0.1821 | 0.8555 | 0.9841 | no |
| placebo_1 | -0.0007 | -0.0278 | -0.4207 | 0.0001 | 0.8519 | 0.3942 | 0.5914 | no |
| placebo_2 | -0.0028 | -0.1047 | -1.4359 | -0.0003 | -1.6687 | 0.0952 | 0.1904 | no |

## Walk-forward backtest (stitched out-of-sample, net of costs)

| stat | value |
|---|---|
| Annualized return | 15.68% |
| Annualized vol | 13.48% |
| Sharpe (annualized) | 1.16 |
| Max drawdown | -23.11% |
| Avg daily turnover (per side) | 0.345 |
| OOS days | 2016 |

## Deflated Sharpe Ratio

| stat | value |
|---|---|
| Observed SR (daily, non-annualized) | 0.0733 |
| Trials N | 6 |
| Expected max SR under N trials (SR*) | 0.0290 |
| PSR(0) | 0.9995 |
| DSR = PSR(SR*) | 0.9763 |
| Return skew / kurtosis | -0.03 / 3.27 |

## Fold selections

- fold 1: test 2016-12-08 → 2017-06-01, selected: momentum(+), placebo_2(-)
- fold 2: test 2017-06-02 → 2017-11-24, selected: momentum(+)
- fold 3: test 2017-11-27 → 2018-05-21, selected: momentum(+)
- fold 4: test 2018-05-22 → 2018-11-13, selected: momentum(+), reversal(-)
- fold 5: test 2018-11-14 → 2019-05-08, selected: momentum(+), reversal(-)
- fold 6: test 2019-05-09 → 2019-10-31, selected: momentum(+), reversal(-)
- fold 7: test 2019-11-01 → 2020-04-24, selected: momentum(+), reversal(-)
- fold 8: test 2020-04-27 → 2020-10-19, selected: momentum(+), reversal(-)
- fold 9: test 2020-10-20 → 2021-04-13, selected: momentum(+), reversal(-)
- fold 10: test 2021-04-14 → 2021-10-06, selected: momentum(+), reversal(-)
- fold 11: test 2021-10-07 → 2022-03-31, selected: momentum(+), reversal(-)
- fold 12: test 2022-04-01 → 2022-09-23, selected: momentum(+), reversal(-)
- fold 13: test 2022-09-26 → 2023-03-20, selected: momentum(+), reversal(-)
- fold 14: test 2023-03-21 → 2023-09-12, selected: momentum(+), reversal(-)
- fold 15: test 2023-09-13 → 2024-03-06, selected: momentum(+), reversal(-)
- fold 16: test 2024-03-07 → 2024-08-29, selected: momentum(+), reversal(-)
