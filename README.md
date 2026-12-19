# ADMET Toxicity Screening Platform

An end-to-end machine learning pipeline that predicts toxicity across 12 Tox21 assay endpoints, ranks molecules by risk, and serves predictions through a REST API and a serverless batch pipeline on AWS.

# Streamlit deployment
https://admet-platform-bd3929ybr9xp2mgd5w6bpe.streamlit.app/

## Architecture

```
CSV of SMILES ──► S3 (input/) ──► Lambda (container image from ECR) ──► S3 (output/) ──► Power BI dashboard

SMILES ──► FastAPI service (Docker) ──► Kubernetes (kind) with autoscaling
```

## What it does

- Converts molecules (SMILES) into Morgan fingerprints with RDKit and trains one XGBoost model per Tox21 endpoint.
- Evaluates with a **scaffold split**, so test molecules are structurally different from training molecules. Mean ROC-AUC across 12 endpoints: **0.743**. This is deliberately more conservative than a random split, which leaks near-duplicate structures into the test set.
- Adds Lipinski rule-of-five drug-likeness properties and a LOW / MEDIUM / HIGH risk tier based on the highest endpoint probability.
- Handles invalid SMILES by returning `valid: false` instead of failing the whole batch.
- Tracks experiments and metrics with MLflow.

## Results

**Model metrics (MLflow)**

![MLflow metrics](docs/screenshots/01-mlflow-metrics.png)

**API prediction**

![API prediction](docs/screenshots/03-api-predict.png)

**Invalid input handling**

![Invalid input](docs/screenshots/03b-api-invalid.png)

**Dashboard**

![Power BI dashboard](docs/screenshots/11-powerbi-dashboard.png)

## Tech stack

Python, RDKit, XGBoost, scikit-learn, MLflow, FastAPI, pytest, Docker, Kubernetes (kind), AWS (S3, Lambda, ECR, CloudWatch), Power BI, GitHub Actions.

## Project structure

```
admet/          shared feature and scoring code
app/            FastAPI service
batch/          Lambda handler and Dockerfile
k8s/            Deployment, Service, HPA manifests
scripts/        demo data and load test
tests/          API tests
models/         trained model
docs/           screenshots and sample output
train.py        model training with MLflow tracking
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python train.py
pytest -q
uvicorn app.main:app --reload    # http://localhost:8000/docs
```

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"smiles": ["CC(=O)OC1=CC=CC=C1C(=O)O"]}'
```

A sample response is in [`docs/sample_response.json`](docs/sample_response.json).

## Docker

```bash
docker build -t admet-api:v1 .
docker run --rm -p 8000:8000 admet-api:v1
```

![Docker build](docs/screenshots/06-docker-build.png)

## Kubernetes (kind)

```bash
kind create cluster --name admet
kind load docker-image admet-api:v1 --name admet
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/hpa.yaml
kubectl port-forward svc/admet-api 8080:80
```

The Horizontal Pod Autoscaler targets 50% CPU with 2 to 5 replicas. Under load testing (`scripts/load_test.py`), it scaled from 2 to 5 replicas and back to 2 once the load stopped.

![HPA scaling](docs/screenshots/10-hpa-scaling.png)

## AWS batch scoring

Uploading a CSV with a `smiles` column to `s3://<bucket>/input/` triggers a containerized Lambda function. It scores every molecule and writes `<filename>_scored.csv` to `output/`. Other input columns, such as `name`, are preserved.

- The image is built from `batch/Dockerfile` and stored in ECR.
- A warm invocation scores 500 molecules in well under a second. A cold start takes about 50 seconds, mostly loading libraries and the model.
- Logs go to CloudWatch.

```bash
aws s3 cp data/demo_input.csv s3://<bucket>/input/demo.csv
aws s3 cp s3://<bucket>/output/demo_scored.csv data/demo_scored.csv
```

![Lambda logs](docs/screenshots/08-lambda-logs.png)
![S3 output](docs/screenshots/09-s3-output.png)

## CI

GitHub Actions runs the tests on every push and builds and publishes the API Docker image to GitHub Container Registry from the `main` branch.

## Limitations

- Tox21 contains environmental and industrial chemicals as well as drugs, and its labels come from cell-based assays. A high score means likely activity in that assay, not proven human toxicity.
- This is a screening and triage tool, not a validated safety prediction.
- The demo input was sampled from the training data, so demo scores are not a validation. The scaffold-split AUC is the honest performance figure.
- Models are single-fingerprint XGBoost baselines without hyperparameter tuning.

## Possible next steps

SHAP explainability for the substructures behind each alert, additional endpoints (solubility, blood-brain barrier permeability), Terraform for the AWS resources, and Prometheus and Grafana monitoring.
