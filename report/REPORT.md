# MLOps Project — Customer Churn Prediction for TelcoNova

*Roxana Bruma — MLOps home assignment 2026-2027*

> Draft. Sections marked **[SCREENSHOT]** need a screenshot.

## 1. The project

### 1.1 The company and the problem
TelcoNova is a fictional regional telecom provider that sells phone, internet and TV
subscriptions. About one in four customers leaves within the observed period. Winning a
new customer costs far more than keeping an existing one, so the retention team wants to
know *which* customers are likely to leave, so they can contact them before they do (with a
discount, a contract upgrade, or a call from support).

### 1.2 The data
I use the Kaggle dataset **Telco Customer Churn** (`blastchar/telco-customer-churn`, IBM
sample data): 7,043 customers and 21 columns.

| Group | Columns |
|---|---|
| Customer | gender, SeniorCitizen, Partner, Dependents |
| Account | tenure (months), Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges |
| Services | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |
| Target | Churn (Yes/No), 26.5 % Yes |

### 1.3 Data processing
Step 1 of the Azure ML pipeline (`src/prep.py`):
* `TotalCharges` is stored as text and is empty for 11 customers with tenure 0. It is
  converted to a number and the empty values become 0.
* `Churn` Yes/No becomes 1/0, `customerID` is dropped (it is not a feature).
* A **stratified** 80/20 split keeps the same churn rate in the train and test set.

The rest of the preprocessing sits inside the model itself (a scikit-learn `Pipeline`):
numeric columns are standardised and categorical columns are one-hot encoded
(`handle_unknown="ignore"`). Because preprocessing and model are one object, the API
cannot accidentally preprocess data differently from training.

### 1.4 The model
Step 2 (`src/train.py`) trains three candidates and keeps the best one by ROC-AUC:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.738 | 0.504 | 0.783 | 0.614 | 0.842 |
| **Random forest** | **0.764** | **0.539** | **0.754** | **0.629** | **0.842** |
| Hist gradient boosting | 0.754 | 0.524 | 0.786 | 0.629 | 0.838 |

These are the results of the Azure ML pipeline run (`good_bean_862w8gff5n`), registered as
`churn-model` version 1. A local run with the same seed and library versions gives exactly the
same numbers, which shows the training is reproducible.

I use `class_weight="balanced"` because the classes are imbalanced. For the business, a
missed churner (false negative) costs more than an unnecessary retention call, so **recall**
matters more than accuracy: the model finds about 75 % of the customers who will leave.

## 2. Azure Machine Learning

Everything in Azure ML is created *as code* with the Azure ML CLI v2 (`azureml/*.yml`), so
the setup can be repeated and is under version control.

| Resource | File | Why |
|---|---|---|
| Workspace `mlw-churn-bruma` (shared subscription "MCT STUDENT", resource group `mlops-backup`) | `scripts/azure_setup.sh` | Central place for data, jobs, models |
| Compute cluster `cpu-cluster` | `azureml/compute.yml` | Standard_DS11_v2 (2 vCPU), **min 0 nodes**: costs nothing when idle |
| Data asset `telco-churn-raw` | `azureml/data.yml` | Versioned dataset; every training run records which version it used |
| Environment `churn-train-env` | `azureml/environment.yml`, `conda.yml` | Same scikit-learn version (1.5.2) as the API image, so the model loads correctly |
| Pipeline `churn-training-pipeline` | `azureml/pipeline.yml` | Two steps: `prepare-data` → `train-models` |
| Model `churn-model` | `scripts/azure_train.sh` | Registered in the model registry, tagged with the pipeline job and git commit |

**[SCREENSHOT]** Workspace overview in ml.azure.com
**[SCREENSHOT]** Data asset `telco-churn-raw` (versions tab)
**[SCREENSHOT]** Compute cluster `cpu-cluster`
**[SCREENSHOT]** Pipeline graph (prepare-data → train-models) of a completed run
**[SCREENSHOT]** Child runs with metrics: the three candidate models compared (MLflow)
**[SCREENSHOT]** A confusion matrix image logged by MLflow
**[SCREENSHOT]** Model registry: `churn-model` with its versions and tags

Training code logs to **MLflow**; Azure ML collects this automatically, so every
candidate's parameters, metrics and confusion matrix appear in the Studio and runs can be
compared side by side.

## 3. The FastAPI service

The model is embedded in a FastAPI application (`api/app`). On startup it loads the
model that was downloaded from the Azure ML model registry.

| Method | Endpoint | Used by |
|---|---|---|
| GET | `/health` | Kubernetes readiness/liveness probes |
| GET | `/model` | Shows the model version, algorithm and metrics |
| POST | `/predict` | Call-center app: score one customer in real time |
| POST | `/predict/batch` | Nightly CRM job: score up to 5,000 customers as JSON |
| POST | `/predict/csv` | Marketing: upload a CRM export (CSV) |
| GET | `/predictions` | History, filter on customer or risk level |
| GET | `/predictions/stats` | Numbers for a retention dashboard |

* **Validation**: request bodies are Pydantic models with the allowed values of every
  field (e.g. `Contract` must be *Month-to-month*, *One year* or *Two year*). Bad input gets a
  clear `422` error instead of a wrong prediction.
* **Output**: churn probability, yes/no, and a `risk_level` (low < 0.3 ≤ medium < 0.6 ≤
  high) that non-technical users understand.
* **Database (optional part)**: every prediction is stored in **PostgreSQL** (SQLAlchemy;
  SQLite fallback for local development) with the input, the result, the source and the
  model version. This gives an audit trail and is the basis for monitoring data drift
  and, later, for checking predictions against which customers really left.
* **Interactive docs** at `/docs` (Swagger UI).

**[SCREENSHOT]** Swagger UI at `/docs`
**[SCREENSHOT]** A `/predict` request and response
**[SCREENSHOT]** `/predictions/stats` after a CSV upload

### Integration into TelcoNova's software
1. **CRM (nightly batch)**: a scheduled job exports all active customers and sends
   them to `/predict/batch`. High-risk customers are written back to the CRM as a task for
   the retention team.
2. **Call-center screen (real time)**: when an agent opens a customer, the CRM calls
   `/predict` and shows a red/orange/green risk badge, so the agent can offer a better
   contract during the call.
3. **Marketing**: uploads a CSV of a target segment through `/predict/csv` to choose who
   gets a loyalty campaign.
4. **Management dashboard** (e.g. Power BI) reads `/predictions/stats` or the PostgreSQL
   table directly.

All these systems talk to the same HTTP endpoint inside the company network, so the model
can be retrained and replaced without any change to these applications.

## 4. Docker & Kubernetes

**Docker** (`api/Dockerfile`): `python:3.10-slim`; dependencies are installed in a separate
layer for fast rebuilds; the container runs as a **non-root user**, has a `HEALTHCHECK`,
and the model version is baked in as a build argument. `docker-compose.yml` starts the API
together with PostgreSQL for local testing.

**Kubernetes** (`k8s/`, applied with `kubectl apply -k k8s/`):
* Own **namespace** `churn`.
* **PostgreSQL as a StatefulSet** with a **PersistentVolumeClaim**, so predictions survive
  pod restarts; credentials come from a **Secret**.
* **API Deployment with 2 replicas** and a **RollingUpdate** strategy with
  `maxUnavailable: 0`: a new model version is rolled out with zero downtime.
* **Readiness and liveness probes** on `/health`: traffic only goes to pods with a loaded
  model, and stuck pods are restarted.
* An **init container** waits until PostgreSQL is ready.
* **Resource requests/limits** and a **HorizontalPodAutoscaler** (2–5 pods at 70 % CPU)
  for busy moments such as the nightly batch.
* **Ingress** (ingress-nginx) on `churn.localhost`.
* Tested on Docker Desktop Kubernetes (kubeadm), with metrics-server and ingress-nginx added:
  * **Persistence**: after deleting the PostgreSQL pod, the 50 stored predictions were still
    there when the new pod started.
  * **Autoscaling**: a load test (6 parallel clients each uploading a 1,000-customer CSV for 100 s)
    pushed CPU to 651 % of the request; the HPA scaled from 2 to 4 to 5 pods within about a
    minute.

**[SCREENSHOT]** `kubectl -n churn get all,pvc,hpa`
**[SCREENSHOT]** API reached through the Kubernetes service/ingress
**[SCREENSHOT]** `kubectl -n churn get hpa -w` during the load test (2 → 5 replicas)
**[SCREENSHOT]** (optional) rollout to a new model version: `kubectl rollout status`

## 5. Automation

* **Version control**: all code, Azure ML configuration (YAML) and Kubernetes manifests are
  in Git. Data is versioned as an Azure ML **data asset** and models in the Azure ML **model
  registry**, each model tagged with the pipeline job and the git commit that produced it.
  Docker images are tagged `model-v<N>`, so you can always trace image → model → job →
  data version → code commit.
* **CI** (`.github/workflows/ci.yml`): on each push and pull request: install, train a quick
  model, run the 9 pytest tests and build the Docker image.
* **MLOps pipeline** (`.github/workflows/mlops.yml`), started by hand or, when enabled, by
  changes in `src/` or `azureml/`:
  1. `train`: update data asset and environment, run the Azure ML pipeline, register the new
     model version, keep the model files as a workflow artifact.
  2. `build`: build the image `churn-api:model-v<N>` with that model and push a copy to GitHub
     Container Registry.
  3. `deploy`: `kubectl set image` to the new version, wait for the zero-downtime rollout and
     run a smoke test inside the cluster.
* **Self-hosted runner**: the workflow runs on a GitHub Actions runner on my laptop
  (`roxana-laptop`, label `laptop`). Two reasons:
  * The shared "MCT STUDENT" subscription gives me Contributor on one resource group only.
    Contributor cannot create role assignments, so I cannot create a service principal for
    GitHub's cloud runners. The self-hosted runner uses my own `az login` instead, and no
    Azure secret has to be stored in GitHub.
  * The Kubernetes cluster (Docker Desktop) runs on the same laptop, so a cloud runner could
    not reach it, and the image built by the runner is immediately available to the cluster.

  In a company setup, the runner would be a GitHub-hosted runner that logs in with a service
  principal using OIDC federated credentials (no password), and deploys to a cloud cluster
  such as AKS. Only the login and the target cluster change; the workflow steps stay the same.
* **Cost control**: the compute cluster uses a small VM and scales to zero nodes after 3 minutes.

**[SCREENSHOT]** GitHub Actions: successful CI run
**[SCREENSHOT]** GitHub Actions: MLOps workflow with train → build → deploy

### Possible next steps
* Only promote a new model if its ROC-AUC beats the current production model.
* Scheduled retraining (cron trigger) once new labelled data arrives.
* Drift monitoring on the stored predictions in PostgreSQL.

## 6. Source code
Repository (private): https://github.com/brumaroxana/mlops-churn-prediction
