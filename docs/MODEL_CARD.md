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
