# Odometer Fraud Risk & Fair Price

Final project, Machine Learning CSCI3234, KBTU.
Zhaxylyk Abdimutalipov (23B031056), Yerkezhan Kydyrbek (23B030302).

The user fills in one car ad and gets:
- **expected mileage range** (80% of similar cars are inside)
- **fair price range**
- **rollback risk** LOW / MEDIUM / HIGH with reasons

![architecture](reports/figures/architecture.png)

## Results (test part, 1 787 ads)

| model | baseline | our model |
|---|---|---|
| A mileage, MAE | 61.9 thousand km (median by model and year) | **53.8 thousand km**, 79.7% of cars inside the 80% range |
| B price, MAPE | 16.0% (ridge) | **14.7%**, R² 0.939 |
| C rollback risk, PR-AUC | 0.680 (one rule), 0.293 (random) | **0.759** |

Model C is tested on rollbacks that we made ourselves (mileage cut by 30-60%). There are no real labels.

## Data

We did not collect the ads. We use 4 open datasets with Kolesa ads that other people published:

| name | source | license |
|---|---|---|
| toyota_2026 | [250183002-ui/toyota-prices-analysis-kolesa-kz](https://github.com/250183002-ui/toyota-prices-analysis-kolesa-kz) | no license file |
| allcars_2025 | [Ilyas1117/Cars_scrapping](https://github.com/Ilyas1117/Cars_scrapping) | no license file |
| kaggle_2025 | [mutashevdarkhan/kolesa-cars-2025](https://www.kaggle.com/datasets/mutashevdarkhan/kolesa-cars-2025) | MIT |
| kaggle_2020 | [kusayinzhumabek/kolesa-dataset-2020](https://www.kaggle.com/datasets/kusayinzhumabek/kolesa-dataset-2020) | unknown |

The data is not in this repo, `prepare_data.py` downloads it from the authors.
Kolesa rules forbid automatic collection without permission, so there is no scraper here.
No phones or seller names are used.

## Run with docker

```
docker compose up -d
```

- app: http://localhost:8501
- API docs: http://localhost:8000/docs
- MLflow: http://localhost:5000

`mlflow.db` and `mlartifacts/` are created by training, so in a new clone do "Train from zero" first.

## Run without docker

Windows, 3 terminals in the project folder:

```
.venv\Scripts\python -m mlflow server --port 5000 --workers 1 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
```
```
$env:MLFLOW_TRACKING_URI="http://127.0.0.1:5000"; .venv\Scripts\python -m uvicorn api.main:app --port 8000
```
```
.venv\Scripts\python -m streamlit run app/streamlit_app.py
```

Without MLflow the API also works: it takes the models from `models/*.joblib`.

## Train from zero

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
.venv\Scripts\python prepare_data.py
```

Start the MLflow server (command above), then:

```
$env:MLFLOW_TRACKING_URI="http://127.0.0.1:5000"; .venv\Scripts\python train.py
.venv\Scripts\python make_examples.py
.venv\Scripts\python -m pytest tests
```

## Files

```
prepare_data.py    download 4 datasets, check, join -> data/listings.csv + table in DB
src/features.py    cleaning and features, the same code for training and API
src/models.py      models A, B, C
src/risk.py        fake rollbacks, risk features, reasons
src/service.py     full analysis of one car
src/clip_features.py   photo check with CLIP (experiment, doesnt change the risk)
train.py           baselines, training, MLflow, registry (alias champion)
monitor.py         drift check (PSI) of saved requests
api/, app/         FastAPI and Streamlit
notebooks/         full notebook with results
reports/           report, slides, Q&A sheet, figures
sis3/              our old SIS3 project
```

## Checklist for the defense morning (ready by 10:00)

1. Charge the laptop, start Docker Desktop, wait until it says "running".
2. In the project folder: `docker compose up -d`, wait about 1 minute.
3. Open http://localhost:8501 and click all 3 examples: LOW, HIGH, HIGH.
4. Tab "My car" → "Check the car" → HIGH. Change mileage to 200 000 → LOW.
5. Open http://localhost:5000 → Models: 3 models with alias champion.
6. Open `notebooks/final_project.ipynb` (all cells are executed, dont rerun).
7. Open `reports/slides.pptx`.
8. If docker doesnt work: `docker compose down` and use "Run without docker".
9. The demo doesnt need internet.
