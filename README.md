# Diabetes Regression — End-to-End MLOps Pipeline

A complete, production-style MLOps pipeline that takes a machine learning model from raw CSV data through training, evaluation, registration, and Kubernetes deployment — all automated via GitHub Actions.

This is a simplified rebuild of [microsoft/MLOpsPython/diabetes_regression](https://github.com/microsoft/MLOpsPython) with every Azure ML–specific component replaced by **MLflow** deployed on **Kubernetes**. Built for learning, demos, and as a reference template.

---

## What You'll Learn

| MLOps Concept | Where It's Demonstrated |
|---|---|
| **Data validation** | Schema checks, missing value detection, distribution drift detection |
| **Experiment tracking** | MLflow logs params, metrics, and model artifacts with inferred signatures |
| **Model registry** | Versioned model storage with `production` alias for promotion |
| **Automated promotion gate** | New model must beat production MSE before it's registered |
| **Containerized serving** | `mlflow models build-docker` auto-generates a serving container from the model signature |
| **Kubernetes deployment** | Both MLflow server and model server run as K8s Deployments + Services |
| **CI/CD automation** | GitHub Actions orchestrates the entire pipeline on `workflow_dispatch` |

---

## Architecture

```
                      ┌─────────────────────── kind cluster ───────────────────────┐
                      │                                                            │
   data-validation    │   ┌────────────────┐        ┌──────────────────────┐       │
   (pytest, no k8s) → │   │  mlflow-server │ ◄───── │ train / evaluate /   │       │
                       │   │  Deployment    │  HTTP  │ register (run on the │       │
                       │   │  (tracking +   │        │ GitHub Actions       │       │
                       │   │  registry UI)  │        │ runner, port-forward)│       │
                       │   └───────┬────────┘        └──────────────────────┘       │
                       │           │ registry: models:/diabetes_regression_model@production
                       │           ▼                                                │
                       │   mlflow models build-docker  →  diabetes-model-server pod │
                       │                                        │                   │
                       └────────────────────────────────────────┼───────────────────┘
                                                                ▼
                                                     Streamlit test app / curl
```

### The two key services

| Service | Port | Purpose |
|---|---|---|
| **MLflow Server** | 5000 | Experiment tracking + Model Registry UI. All pipeline steps talk to it over HTTP. |
| **Model Server** | 8080 | Serves the registered model via MLflow's pyfunc scoring endpoint (`/invocations`). |

---

## Repository Structure

```
.
├── .github/workflows/
│   └── mlops-pipeline.yml          # CI/CD: data-validation → train → evaluate → register → deploy
├── app/
│   └── streamlit_app.py            # Interactive demo: sliders → POST to model server → prediction
├── aws-cloudFormation-setup/
│   └── k8s-cluster-cfn.yaml        # Provisions a 3-node k8s cluster on AWS (master + 2 workers)
├── data/
│   ├── diabetes.csv                 # Training dataset (253 rows, 10 features, scikit-learn diabetes)
│   ├── diabetes_bad_schema.csv      # Test fixture: missing AGE column
│   ├── diabetes_missing_values.csv  # Test fixture: NaN values
│   └── diabetes_bad_dist.csv        # Test fixture: distribution drift (AGE=100)
├── k8s-model-manifests/
│   ├── model-server-deployment.yaml # 2-replica Deployment with health probes + resource limits
│   └── model-server-service.yaml    # NodePort Service (port 8080 → 30080)
├── src/
│   ├── train.py                     # Step 1: Load data → train Ridge → log to MLflow
│   ├── evaluate.py                  # Step 2: Compare new MSE vs. production → gate decision
│   └── register.py                  # Step 3: Register model + set "production" alias
├── tests/
│   ├── test_data_validation.py      # 4 data integrity checks (schema, missing, drift)
│   └── test_train.py                # Unit tests for train_model and get_model_metrics
├── Dockerfile.mlflow-server          # MLflow tracking server container
├── Dockerfile.model-server           # Model serving container
├── parameters.json                   # External config: training.alpha, registration.model_name
├── requirements.txt                  # Python dependencies
└── README.md
```

---

## How the Pipeline Works

The pipeline has **two jobs** that run sequentially when triggered via `workflow_dispatch` in GitHub Actions.

### Job 1: Data Validation

Before any training happens, four data integrity tests run via pytest:

| Test | What It Checks | How |
|---|---|---|
| `test_schema_is_as_expected` | Data has exactly 10 feature columns (excluding target) | Reads `diabetes.csv` and asserts column count |
| `test_bad_schema_is_detected` | A CSV missing the AGE column is rejected | Reads `diabetes_bad_schema.csv` (9 columns) and asserts it fails |
| `test_missing_values_are_detected` | NaN values are caught | Reads `diabetes_missing_values.csv` and asserts `isna().sum() > 0` |
| `test_distribution_drift_is_detected` | Incoming data doesn't drift from training distribution | Compares mean/std against `HISTORICAL_MEAN`/`HISTORICAL_STD` with 3× tolerance |

**Why this matters:** Garbage in, garbage out. Data validation is the first line of defense in any production ML system.

### Job 2: Train → Evaluate → Register → Deploy

This job runs only if data validation passes.

#### Step 1: Train (`src/train.py`)

```
1. Load data/diabetes.csv (253 rows, 10 standardized features)
2. Split 80/20 into train and test sets
3. Train a Ridge regression model with alpha from parameters.json
4. Log everything to MLflow:
   - Parameters (alpha=0.4)
   - Metrics (MSE on test set)
   - Model artifact (with inferred input/output signature)
   - Input example (first 2 rows of training data)
5. Print the run_id and write it as a GitHub Actions output
```

#### Step 2: Evaluate (`src/evaluate.py`)

```
1. Fetch the new run's MSE from MLflow
2. Look up the model version with the "production" alias in MLflow's Model Registry
3. Fetch that production model's MSE
4. Compare: if new MSE < production MSE (or no production model exists yet) → promote=true
5. Write the promote decision as a GitHub Actions output
```

**Why this matters:** This is your **promotion gate**. Only models that actually improve over what's in production get deployed. No more "ship it and hope."

#### Step 3: Register (`src/register.py`)

```
1. Take the run_id from training
2. Call mlflow.register_model() → creates a new version in the Model Registry
3. Set the "production" alias to point to this new version
```

The MLflow Model Registry now has a versioned, traceable model. Every version links back to its training run (params, metrics, dataset).

#### Step 4: Build & Deploy Serving Container

```
1. Download the production model artifacts: mlflow artifacts download
2. Build a Docker image from Dockerfile.model-server
3. Push to Docker Hub
4. Apply K8s manifests (Deployment + Service)
5. Smoke-test the /invocations endpoint with curl
```

---

## Running Locally

### Prerequisites

- Python 3.11+
- Docker (for building and serving containers)
- pip

### Step-by-step

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the MLflow server (same config as the container)
#    This takes ~30s to fully warm up
mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlartifacts \
  --host 0.0.0.0 --port 5000 \
  --allowed-hosts "*" --cors-allowed-origins "*"

# 3. In another terminal, point scripts at the MLflow server
export MLFLOW_TRACKING_URI="http://localhost:5000"

# 4. Run data validation
pytest tests/ -v

# 5. Train a model (prints run_id and MSE)
python src/train.py --data-path data/diabetes.csv --params-path parameters.json

# 6. Evaluate against current production model
python src/evaluate.py --run-id <run_id>

# 7. Register if promote=true
python src/register.py --run-id <run_id>

# 8. Build the serving container from the registered model
mlflow models build-docker \
  --model-uri "models:/diabetes_regression_model@production" \
  --name diabetes-model-server

# 9. Run the serving container
docker run -p 8080:8080 diabetes-model-server

# 10. (Optional) Run the Streamlit demo app
streamlit run app/streamlit_app.py
```

Then open:
- **MLflow UI**: `http://localhost:5000` — see experiments, runs, metrics, and the model registry
- **Streamlit App**: `http://localhost:8501` — interactive prediction demo with sliders

### Testing the model server with curl

```bash
curl -X POST http://localhost:8080/invocations \
  -H "Content-Type: application/json" \
  -d '{"dataframe_split": {"columns": ["AGE","SEX","BMI","BP","S1","S2","S3","S4","S5","S6"], "data": [[0.038,0.050,0.061,0.021,-0.044,-0.034,-0.043,-0.002,0.019,-0.017]]}}'
```

---

## Running on Kubernetes (kind)

This repo uses **kind** (Kubernetes-in-Docker) for a zero-dependency local cluster. The CI pipeline creates a fresh kind cluster per run.

### Local kind setup

```bash
# 1. Create a kind cluster
kind create cluster

# 2. Build and deploy the MLflow server
docker build -f Dockerfile.mlflow-server -t mlflow-server:latest .
kind load docker-image mlflow-server:latest
kubectl apply -f k8s/mlflow-server-deployment.yaml
kubectl apply -f k8s/mlflow-server-service.yaml

# 3. Wait for MLflow to be healthy, then port-forward
kubectl port-forward svc/mlflow-server 5000:5000

# 4. Set the tracking URI and run the pipeline steps
export MLFLOW_TRACKING_URI="http://localhost:5000"
python src/train.py --data-path data/diabetes.csv --params-path parameters.json
python src/evaluate.py --run-id <run_id>
python src/register.py --run-id <run_id>

# 5. Build and deploy the model server
mlflow artifacts download --artifact-uri "models:/diabetes_regression_model@production" --dst-path ./model
docker build -f Dockerfile.model-server -t diabetes-model-server:latest .
kind load docker-image diabetes-model-server:latest
kubectl apply -f k8s-model-manifests/model-server-deployment.yaml
kubectl apply -f k8s-model-manifests/model-server-service.yaml

# 6. Port-forward to the model server
kubectl port-forward svc/diabetes-model-server 8080:8080

# 7. Run the Streamlit demo
MODEL_ENDPOINT="http://localhost:8080/invocations" streamlit run app/streamlit_app.py
```

---

## Deploying on AWS (CloudFormation)

The `aws-cloudFormation-setup/` directory contains a **420-line CloudFormation template** that provisions a complete 3-node Kubernetes cluster on AWS:

- **1 master node** (t3.medium, 30GB gp3) — runs kubeadm init, installs Calico CNI, Helm, MLflow (via Helm chart), and applies model server manifests
- **2 worker nodes** (t3.medium) — install Docker, kubeadm, kubectl; wait for manual `kubeadm join`
- **Security group** — allows all traffic (lab/test use only)
- **Outputs** — public IPs and SSH commands for all nodes

### To deploy:

```bash
aws cloudformation create-stack \
  --stack-name mlops-k8s-cluster \
  --template-body file://aws-cloudFormation-setup/k8s-cluster-cfn.yaml \
  --parameters \
    ParameterKey=pKeyPairName,ParameterValue=your-key-pair \
    ParameterKey=pVpcId,ParameterValue=vpc-xxxxx \
    ParameterKey=pSubnetId,ParameterValue=subnet-xxxxx
```

After the stack is complete, SSH into the master, run `kubeadm token create --print-join-command`, and execute the join command on each worker.

---

## Parameters & Configuration

### `parameters.json`

```json
{
    "training": {
        "alpha": 0.4          # Ridge regularization strength
    },
    "registration": {
        "model_name": "diabetes_regression_model",
        "metric": "mse"
    }
}
```

Externalizing hyperparameters and model metadata lets you tune the model without changing code.

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `pandas` | 2.2.2 | Data loading and manipulation |
| `numpy` | 1.26.4 | Numerical operations |
| `scikit-learn` | 1.5.0 | Ridge regression model |
| `mlflow` | 2.20.0 | Experiment tracking, model registry, serving |
| `pytest` | 8.2.2 | Data validation and unit tests |
| `joblib` | 1.4.2 | Model serialization |
| `streamlit` | 1.36.0 | Interactive demo app |
| `requests` | 2.32.3 | HTTP calls to model server |

---

## Comparison with the Original Repo

| Original (Azure ML) | This Repo | Why |
|---|---|---|
| `data_test.py` | `tests/test_data_validation.py` | Same 4 checks, pointed at local `data/` instead of Azure ML datastore |
| `train.py` + `train_aml.py` | `src/train.py` | One script. No `Workspace` or `Run.get_context()` — reads CSV, logs to MLflow over HTTP |
| `evaluate_model.py` | `src/evaluate.py` | Compares against MLflow Model Registry `production` alias instead of Azure ML tags |
| `register_model.py` | `src/register.py` | `mlflow.register_model()` + `set_registered_model_alias()` — MLflow links versions to runs automatically |
| `score.py`, `scoreA.py`, `scoreB.py` | *(deleted)* | `mlflow models build-docker` generates the serving container and `/invocations` endpoint from the model signature — no hand-written scoring code |
| *(none)* | `Dockerfile.mlflow-server` + K8s manifests | MLflow tracking server + model registry deployed as real K8s pods |
| `parameters.json` | kept, trimmed | Same external config idea, minus unused `evaluation`/`scoring` sections |

---

## Where to Go From Here (Production Hardening)

This repo is optimized for **learning and demos**. Here's what to harden before production:

| Area | Current (Demo) | Production |
|---|---|---|
| **Storage** | SQLite + `emptyDir` (disposable) | PersistentVolumeClaim + PostgreSQL + S3/Blob for artifacts |
| **Cluster** | kind (local, disposable) | AKS / EKS / GKE with proper node pools |
| **Registry** | Images loaded into kind via `kind load` | Push to Docker Hub / ECR / ACR |
| **Security** | `--allowed-hosts "*"` + CORS `*` | Lock to real hostnames, add auth, TLS |
| **Promotion** | Automatic on better MSE | Manual approval environment in GitHub Actions |
| **Rollback** | Overwrites image tag | `kubectl rollout undo`, canary, or blue-green |
| **Monitoring** | None | Prometheus/Grafana for model drift, latency, error rates |

---

## Quick Start Summary

```
1. pip install -r requirements.txt
2. mlflow server --port 5000 ... (in one terminal)
3. export MLFLOW_TRACKING_URI="http://localhost:5000"
4. pytest tests/ -v                              # data validation
5. python src/train.py                            # trains + logs to MLflow
6. python src/evaluate.py --run-id <id>           # checks if better than production
7. python src/register.py --run-id <id>           # registers if promote=true
8. mlflow models build-docker ...                 # builds serving container
9. docker run -p 8080:8080 ...                    # serves the model
10. streamlit run app/streamlit_app.py            # interactive demo
```

Open `http://localhost:5000` at any point to explore the MLflow UI — experiments, runs, metrics, and the model registry with its `production` alias.
