# Model card

## What it does
Input: fields of one car ad. Output: normal mileage range, fair price range, rollback risk LOW / MEDIUM / HIGH with reasons.

| model | algorithm | main result on test (2 903 ads) |
|---|---|---|
| A mileage | LightGBM quantile + neural network, calibrated | MAE 53.0 thousand km, 81.2% of cars inside the 80% range |
| B price | LightGBM + neural network on log price | MAPE 15.9%, R² 0.951 |
| C risk | LightGBM on simulated rollbacks | PR-AUC 0.730, HIGH precision 82.2%, recall 37.5% |

## Harder test
Train on ads before 2026, test on 4 618 ads of April 2026: mileage MAE 48.2 thousand km, coverage 77.0%, price MAPE 18.1%, R² 0.886. The price gets older faster than mileage, so model B needs regular training.

## Stress test (`stress_test.py`)
| the seller | PR-AUC | found by MEDIUM or HIGH |
|---|---|---|
| cuts 30-60%, as in training | 0.730 (95% interval 0.695-0.763) | 77.8% |
| the same and raises the price | 0.695 | 74.2% |
| cuts 60-80% | 0.908 | 98.8% |
| cuts 10-30% | 0.454 | 38.6% |

95% intervals: mileage MAE 51.1-55.2 thousand km, price MAPE 15.0-16.8%.

For 10.3% of cars the risk grows by more than 0.05 when only the mileage grows. Monotone constraints fix it (0%), but PR-AUC on cross-validation goes from 0.738 to 0.730, so the current model stays.

## What limits the result (`research.py`, `research_models.py`)
- FT-Transformer in the average: model A is 0.2% better, Optuna: model A 0.1% better, model B 0.7% better. The champion stays
- best possible PR-AUC is about 0.75 for cuts of 30-60%, we have 0.730. It is an estimate, it uses the ranges of model A
- precision of HIGH depends on the real share of rollbacks: 82.6% if it is 30%, 36.8% if it is 5%
- the score is calibrated on simulated data, the mean error is 1.5%

## Where it is weaker
- Old cars: MAE is 14.7 thousand km for 0-3 years, 96.1 thousand km for cars older than 20 years.
- Mercedes-Benz and Daewoo prices: MAPE about 26%.
- Rare car models (less than 60 ads) are not supported.
- Rollbacks of 30-40%: only 63.5% are found.

## Use it for
- choosing which cars to check first
- sending ads to manual moderation

## Do not use it for
- saying that a concrete seller is a cheater. Model C is tested on rollbacks which we made, there are no real labels
- automatic blocking of ads
- cars without mileage, new cars, trucks

## Before production
`quality_gate.py` checks limits and compares the new model with the champion on the same test cars. If it is worse, the champion stays.
