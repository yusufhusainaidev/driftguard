# DriftGuard

DriftGuard explores a practical question in financial machine learning: when incoming data changes, should the current model be retrained? Its local demo simulates six monthly batches and records the decisions made along the way.

## Follow a month through the system

1. [Drift detection](scripts/run_drift_detection.py) evaluates the month's data.
2. The [decision engine](scripts/decision_engine.py) determines whether to retrain.
3. When retraining is requested, the [retraining pipeline](scripts/retraining_pipeline.py) and [model comparison](scripts/ab_testing.py) run.
4. The [demo](scripts/run_demo.py) summarizes each month. Its `--months` option selects specific months to process.

## Start the local services

With Git, Docker and the Docker Compose plugin installed, run:

```sh
git clone https://github.com/yusufhusainaidev/driftguard.git
cd driftguard
cp .env.example .env
docker compose up --build
```

In PowerShell, use `Copy-Item .env.example .env` for the copy step. Review your local settings in `.env` before starting Compose.

Open the [Streamlit dashboard](http://localhost:8501), [FastAPI documentation](http://localhost:8000/docs), or [MLflow interface](http://localhost:5000). The [Compose configuration](docker-compose.yml) also starts PostgreSQL and Redis. The [initial SQL schema](postgres/init/) describes model versions, drift events, predictions, and retraining records.

## Generate the synthetic dataset

From the repository root, in a Python environment with NumPy and pandas installed:

```sh
python scripts/generate_data.py
```

The generator writes monthly CSV files and `full_dataset.csv` under `scripts/data/`. The [baseline trainer](scripts/train_baseline.py) and [real-data preparation script](scripts/prepare_real_data.py) provide additional entry points for exploring the project.
