# Data card

Ads of used cars from kolesa.kz. **We did not collect them.** Six open datasets were published by other people, we downloaded, checked and joined them. Kolesa rules forbid automatic collection without permission, so there is no scraper here.

| name | author | period | rows used | license | used for |
|---|---|---|---|---|---|
| toyota_2026 | github 250183002-ui/toyota-prices-analysis-kolesa-kz | published Dec 2026 | 9 187 | no file | train, test |
| allcars_2026 | github Damenzzzz/AI-Car-Search | Apr 2026 | 10 459 | no file | train, test |
| allcars_2025 | github Ilyas1117/Cars_scrapping | Nov 2025 | 6 635 | no file | train, test |
| kaggle_2025 | kaggle mutashevdarkhan/kolesa-cars-2025 | Dec 2025 | 2 587 | MIT | train, test |
| allcars_2024 | github Oryngaliyev21/CarPricePrediction | Jul 2024 | 32 216 | no file | only train, models A and B |
| kaggle_2020 | kaggle kusayinzhumabek/kolesa-dataset-2020 | 2020 | 11 694 | unknown | only train, model A |

After cleaning: **14 514 ads of 2025-2026** (111 car models, 23 brands, Toyota 52%) and 21 020 older ads for training.

## Checks
- GitHub files are taken from a fixed commit, every file has a sha256 in `data/manifest.json`. If a file changes, the script stops.
- `src/validate.py` runs before every training: types, limits, one mileage value cant be more than 5% of a source, mileage must grow with age.
- Reposts are removed inside and between datasets. Old ads which look like a new ad (same model, year and not round mileage) are removed from train, else a test car could be seen in training.

## Rejected data
- Toyota dataset with 31 258 rows: in 25.1% of ads mileage = age × 12 142.857, and "year" is the first year of the generation.
- 6 907 ads of kaggle_2020 with exactly 140 000 km.

## Problems which stay
- Mileage in ads is written by sellers. Some of it is wrong, this is the reason of the project.
- Some datasets have no city, drive, fuel or customs fields.
- Toyota is still half of the new ads, because one dataset has only Toyota.
- Three datasets are from GitHub without a license. We use the data only for study and dont publish copies.
- There are no phones and no names of sellers.
