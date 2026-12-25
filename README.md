# Odometer Fraud Risk & Fair Price

[![CI](https://github.com/zhaqsylyqq/ml_final/actions/workflows/ci.yml/badge.svg)](https://github.com/zhaqsylyqq/ml_final/actions/workflows/ci.yml)

Final project, Machine Learning CSCI3234, KBTU.
Zhaxylyk Abdimutalipov (23B031056), Yerkezhan Kydyrbek (23B030302).

The user fills in one car ad and gets:
- **expected mileage range** (80% of similar cars are inside)
- **fair price range**
- **rollback risk** LOW / MEDIUM / HIGH with reasons

![architecture](reports/figures/architecture.png)

## Results (test part, 2 903 ads, 111 car models, 23 brands)

| model | baseline | our model |
|---|---|---|
| A mileage, MAE | 61.2 thousand km (median by model and year) | **53.0 thousand km**, 81.2% of cars inside the 80% range |
| B price, MAPE | 18.3% (ridge) | **15.9%**, R² 0.951 |
| C rollback risk, PR-AUC | 0.668 (one rule), 0.295 (random) | **0.730** |

Harder test (train before 2026, test on April 2026): mileage MAE 48.2 thousand km, price MAPE 18.1%.

Model C is tested on rollbacks that we made ourselves (mileage cut by 30-60%). There are no real labels.
More details: [model card](docs/MODEL_CARD.md), [data card](docs/DATA_CARD.md), [report](reports/report.pdf).

## Data

We did not collect the ads. We use 6 open datasets with Kolesa ads that other people published. Links, licenses, checks and problems are in the [data card](docs/DATA_CARD.md).

The data is not in this repo, `prepare_data.py` downloads it from the authors and checks sha256 of every file.
Kolesa rules forbid automatic collection without permission, so there is no scraper here.
No phones or seller names are used.

## MLOps

| part | where |
|---|---|
| fixed data versions | `data/manifest.json` |
| data checks before training | `src/validate.py` |
| experiments and model versions | MLflow, alias `champion` |
| quality gate: limits + comparison with the champion | `quality_gate.py`, `train.py` |
| all steps in one command | `pipeline.py` |
| CI: style, tests, metric limits, docker build, real request | `.github/workflows/ci.yml` |
| deploy to a real k3s cluster in CI, failure test | `deploy/up.sh`, `deploy/break_test.sh` |
| delivery: image in GitHub registry (private) | `ghcr.io/zhaqsylyqq/ml_final` |
| public cluster in AWS, GitOps, blue-green, zero trust, tracing | `deploy/aws`, `deploy/ansible`, `deploy/gitops`, `deploy/chart` |
| retraining every Monday or by hand | `.github/workflows/retrain.yml` |
| monitoring, drift (PSI), 5 alerts | `src/metrics.py`, `monitoring/` |
| health checks, API key (env `API_KEY`) | `/health`, `/ready`, `api/main.py` |

Not built: second copy of the database, messages from Alertmanager, automatic start of retraining after an alert.

## Public version

| address | what is it |
|---|---|
| https://zhax.date | the app |
| https://api.zhax.date/docs | API, 10 requests per second for one visitor |
| https://grafana.zhax.date/d/odometer | dashboard, only for looking |
| https://argocd.zhax.date | state of the cluster and Git, only for looking |
| https://traces.zhax.date | time of every step in one request |

```
browser -> Cloudflare (https) -> tunnel -> Traefik -> web (2 copies) -> api (2-4 copies) -> Postgres
GitHub  -> Argo CD -> Helm chart -> cluster (3 masters, 3 workers)
```

How to build it from zero:

```
cd deploy/aws && terraform init && terraform apply     # needs admin_cidrs and public_key, writes inventory.ini
cd ../ansible
ansible-playbook -i inventory.ini playbook.yml -e gitops=true -e domain=<domain> -e tunnel_file=<key of the tunnel>
ansible-playbook -i inventory.ini platform.yml         # argo cd, argo rollouts, sealed secrets, vpa
```

- New version: change `image.tag` in `deploy/gitops/values-aws.yaml` and push. Argo CD starts the green copies, they are tested, then they get visitors.
- The image in the GitHub registry is private, so give Ansible `ghcr_user` and `ghcr_token`, or load the image with `image_archive`.
- For a new cluster make a new `sealedDbPassword` with `kubeseal`, the old one opens only in the old cluster.
- Failure test from the internet: `python deploy/public_test.py https://api.zhax.date 60`, and reset a server at this time.
- **After the defense delete everything, it uses AWS credits:** `terraform destroy` in `deploy/aws`.

## Run with docker

```
docker compose up -d
```

- app: http://localhost:8501
- API docs: http://localhost:8000/docs
- MLflow: http://localhost:5000
- Grafana dashboard: http://localhost:3001/d/odometer
- Prometheus alerts: http://localhost:9091/alerts

Send real ads to the API: `.venv\Scripts\python load_test.py`. With `--drift` it sends only 3 demo cars, and the drift alert starts.

`mlflow.db` and `mlartifacts/` are created by training, so in a new clone do "Train from zero" first.

## Run in Kubernetes (k3s)

Needs docker and [k3d](https://k3d.io) (k3s inside docker). The script stops compose first, because both together need too much memory (docker hung on our laptop with 6 GB).
Back to compose: `k3d cluster stop odometer`, then `docker compose up -d`.

```
bash deploy/up.sh           # cluster + image + terraform, about 3 minutes, then http://localhost:8080
bash deploy/break_test.sh   # kill one copy and update all copies under load, 0 errors expected
k3d cluster delete odometer
```

- `deploy/chart`: API (2-4 copies, autoscaling by CPU), web page, Postgres. Not root, read-only files (checked by Trivy in CI), the database is open only for the API.
- `deploy/terraform`: namespace, memory quota, random database password, release of the chart.
- `deploy/ansible`: clean Ubuntu server → k3s → the same chart. Tested on a clean Ubuntu 24.04 container.
- In the cluster models are inside the image. So version of the image = version of the models, and `helm rollback` returns both.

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
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements-dev.txt
```

Start the MLflow server (command above), else the registry will not work in docker. Then:

```
$env:MLFLOW_TRACKING_URI="http://127.0.0.1:5000"; .venv\Scripts\python pipeline.py
.venv\Scripts\python -m pytest tests
```

`compare_models.py` compares 4 algorithms by cross-validation (about 10 minutes with GPU).
If the new model is worse than the champion, `train.py` stops with an error and the champion stays.

## Files

```
prepare_data.py    download 6 datasets, check, join -> data/listings.csv + table in DB
compare_models.py  LightGBM, XGBoost, CatBoost, neural network and their averages (cross-validation)
train.py           baselines, training, MLflow, quality gate, registry (alias champion)
pipeline.py        all steps in one command
src/names.py       one name for one car model
src/validate.py    data checks
src/features.py    cleaning and features, the same code for training and API
src/models.py      models A, B, C
src/net.py         neural network for tables
src/risk.py        fake rollbacks, risk features, reasons
src/service.py     full analysis of one car
src/drift.py, src/metrics.py   PSI and numbers for Prometheus
src/clip_features.py   photo check with CLIP (experiment, doesnt change the risk)
monitor.py         drift check from the command line
load_test.py       speed of the API
stress_test.py     smarter sellers, confidence intervals, logic of the risk
research.py        limits of model C, more data, money for the seller, search of real rollbacks (1 minute)
research_models.py transformer and Optuna (about 5 minutes with GPU)
check_my_cars.py   test on cars that we collected by hand (the file is not in the repo)
api/, app/         FastAPI and Streamlit
deploy/            k3s: Helm chart, Terraform, Ansible, tests of the cluster
monitoring/        Prometheus and Grafana settings
notebooks/         full notebook with results
docs/              model card, data card
reports/           report, slides, Q&A sheet, figures
sis3/              our old SIS3 project
```

## Checklist for the defense morning (ready by 10:00)

1. Connect the charger and **switch off sleep mode**. Start Docker Desktop, wait until it says "running".
   After sleep the pages may not open: `docker compose restart` fixes it in some seconds.
2. In the project folder: `docker compose up -d`, wait about 1 minute.
3. Open http://localhost:8501 and click all 3 examples: LOW, HIGH, HIGH.
4. Tab "My car" → "Check the car" → HIGH. Change mileage to 200 000 → LOW.
5. Open http://localhost:5000 → Models: 3 models with alias champion.
   Open http://localhost:3001/d/odometer (Grafana) and the Actions tab on GitHub.
6. Open `notebooks/final_project.ipynb` (all cells are executed, dont rerun).
7. Open `reports/slides.pptx`.
8. If docker doesnt work: `docker compose down` and use "Run without docker".
9. The demo on the laptop doesnt need internet. With internet open also https://zhax.date and the 4 pages from "Public version".
10. Dont start k3s and compose together. k3s is only for a question about DevOps: show `deploy/` and the green CI run.
