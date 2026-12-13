# MLOps Project — Customer Churn Prediction for TelcoNova

*Roxana Bruma — MLOps home assignment 2026-2027*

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
| Data asset `telco-churn-raw` | `azureml/data.yml`, `scripts/register_assets.sh` | Raw dataset. A new version is only created when the file content changes (SHA-256 hash stored as a tag) |
| Data asset `telco-churn-prepared` | `scripts/azure_train.sh` | **Transformed data**: the cleaned, stratified train/test split written by `prepare-data`, registered as a new version after every pipeline run and tagged with the raw data version it came from |
| Environment `churn-train-env` | `azureml/environment.yml`, `conda.yml` | Same scikit-learn version (1.5.2) as the API image, so the model loads correctly |
| Pipeline `churn-training-pipeline` | `azureml/pipeline.yml` | Two steps: `prepare-data` → `train-models` |
| Model `churn-model` | `scripts/azure_train.sh` | Registered in the model registry, tagged with the pipeline job, git commit, raw and prepared data versions, and the quality-gate decision (`promoted`/`rejected`) |

![Figure 1 – Azure ML workspace mlw-churn-bruma, created with scripts/azure_setup.sh in the resource group mlops-backup of the shared MCT STUDENT subscription. Azure created the linked storage account, container registry, key vault and Application Insights; the MLflow tracking URI is the workspace's own MLflow server.](screenshots/01-workspace.png)
*Figure 1 – Azure ML workspace mlw-churn-bruma, created with scripts/azure_setup.sh in the resource group mlops-backup of the shared MCT STUDENT subscription. Azure created the linked storage account, container registry, key vault and Application Insights; the MLflow tracking URI is the workspace's own MLflow server.*

![Figure 2 – Data asset telco-churn-raw, stored in the workspace blob storage. The SHA-256 tag is used to create a new version only when the file changes. Versions 1 and 2 were created before this check existed and hold the same data; later runs reuse version 3.](screenshots/02-data-raw.png)
*Figure 2 – Data asset telco-churn-raw, stored in the workspace blob storage. The SHA-256 tag is used to create a new version only when the file changes. Versions 1 and 2 were created before this check existed and hold the same data; later runs reuse version 3.*

![Figure 3 – Transformed data: the output of prepare-data (cleaned data, stratified 80/20 train/test split) is registered after every run as a new version of telco-churn-prepared, tagged with the raw data version and the pipeline job that produced it.](screenshots/03-data-prepared.png)
*Figure 3 – Transformed data: the output of prepare-data (cleaned data, stratified 80/20 train/test split) is registered after every run as a new version of telco-churn-prepared, tagged with the raw data version and the pipeline job that produced it.*

![Figure 4 – Compute cluster cpu-cluster (Standard_DS11_v2, about $0.21/hour). It scales between 0 and 1 node and back to 0 after 180 seconds idle, so it only costs money while a pipeline runs.](screenshots/04-compute-cluster.png)
*Figure 4 – Compute cluster cpu-cluster (Standard_DS11_v2, about $0.21/hour). It scales between 0 and 1 node and back to 0 after 180 seconds idle, so it only costs money while a pipeline runs.*

![Figure 5 – Pipeline runs of the experiment churn-prediction. The first run took about 15 minutes because Azure built the environment image; later runs reuse it and take about 2 minutes.](screenshots/05-pipeline-runs.png)
*Figure 5 – Pipeline runs of the experiment churn-prediction. The first run took about 15 minutes because Azure built the environment image; later runs reuse it and take about 2 minutes.*

![Figure 6 – Pipeline graph of a completed run: prepare-data → train-models, with the versioned raw data as input and the prepared data and model as outputs.](screenshots/06-pipeline-graph.png)
*Figure 6 – Pipeline graph of a completed run: prepare-data → train-models, with the versioned raw data as input and the prepared data and model as outputs.*

![Figure 7 – Logging with MLflow: the train-models step creates one child run per candidate model, each with its hyperparameters, metrics and a confusion matrix.](screenshots/07-mlflow-child-runs.png)
*Figure 7 – Logging with MLflow: the train-models step creates one child run per candidate model, each with its hyperparameters, metrics and a confusion matrix.*

![Figure 8 – Confusion matrix of the random forest on the 1,409 test customers, logged by MLflow: 282 of the 374 churners are found (recall 0.754); 241 loyal customers are flagged unnecessarily, which costs only a retention call.](screenshots/08-confusion-matrix.png)
*Figure 8 – Confusion matrix of the random forest on the 1,409 test customers, logged by MLflow: 282 of the 374 churners are found (recall 0.754); 241 loyal customers are flagged unnecessarily, which costs only a retention call.*

![Figure 9a – Model registry: every pipeline run registers a new churn-model version, linked to its job. Versions 1 and 2 were created before the quality gate and data tags were added.](screenshots/09a-model-registry.png)
*Figure 9a – Model registry: every pipeline run registers a new churn-model version, linked to its job. Versions 1 and 2 were created before the quality gate and data tags were added.*

![Figure 9b – Tags of model version 4: the quality-gate decision (status: promoted, reason: manual override). Version 3 carries status: rejected; every version also records its git commit, pipeline job and the raw and prepared data versions.](screenshots/09b-model-tags.png)
*Figure 9b – Tags of model version 4: the quality-gate decision (status: promoted, reason: manual override). Version 3 carries status: rejected; every version also records its git commit, pipeline job and the raw and prepared data versions.*

**Logging.** The training code logs to **MLflow**, which Azure ML hosts for the workspace.
Every pipeline run creates one child run per candidate model (`logistic_regression`,
`random_forest`, `hist_gradient_boosting`) with its hyperparameters, its five metrics and a
confusion-matrix image; the parent run logs the winner (`best_model`, `best_roc_auc`, ...).
Runs can be compared side by side in the Studio, and the standard output of every step
(`std_log.txt`) is kept with the job.

**Lineage.** Every registered model can be traced back to the exact data and code:
model version → pipeline job → `telco-churn-prepared` version → `telco-churn-raw` version
(pinned explicitly when the pipeline is submitted) → git commit.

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

![Figure 10 – Interactive API documentation (Swagger UI) at http://churn.localhost/docs, served from the Kubernetes cluster through the ingress.](screenshots/10-swagger.png)
*Figure 10 – Interactive API documentation (Swagger UI) at http://churn.localhost/docs, served from the Kubernetes cluster through the ingress.*

![Figure 11a – A POST /predict request for one customer.](screenshots/11a-predict-request.png)
*Figure 11a – A POST /predict request for one customer.*

![Figure 11b – The response: churn probability 0.70, will_churn true, risk level high, predicted by model version 4.](screenshots/11b-predict-response.png)
*Figure 11b – The response: churn probability 0.70, will_churn true, risk level high, predicted by model version 4.*

![Figure 11c – The documented response formats: 200 with the prediction, or 422 with a clear validation error for invalid input.](screenshots/11c-predict-response-schema.png)
*Figure 11c – The documented response formats: 200 with the prediction, or 422 with a clear validation error for invalid input.*

![Figure 12 – GET /model shows exactly what is live: model version 4, API version 1.1.0, git commit c1484ab, the algorithm and its test metrics.](screenshots/12-get-model.png)
*Figure 12 – GET /model shows exactly what is live: model version 4, API version 1.1.0, git commit c1484ab, the algorithm and its test metrics.*

![Figure 13 – GET /predictions/stats: aggregated numbers over all predictions stored in PostgreSQL, for a retention dashboard.](screenshots/13-prediction-stats.png)
*Figure 13 – GET /predictions/stats: aggregated numbers over all predictions stored in PostgreSQL, for a retention dashboard.*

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

### Updating the model with newer data
Customer behaviour changes (new contracts, prices, competitors), so the model has to be
retrained regularly. The project is built so that this needs no manual steps:

1. **New data arrives.** Each month the CRM exports the customers of the last period together
   with whether they actually left. Because every prediction is stored in PostgreSQL with
   the customer id, the input features and the model version, those predictions can be
   joined with the real outcome. This becomes new labelled training data, and also shows how
   accurate the production model really was (a feedback loop).
2. **New data version.** The export replaces `data/telco_churn.csv` (or is uploaded to the
   datastore). `scripts/register_assets.sh` sees that the content hash changed and creates a
   new version of the `telco-churn-raw` data asset. Old versions stay available, so earlier
   models can always be reproduced.
3. **Retraining.** The MLOps workflow runs (by hand, on a push, or on a schedule, e.g. a monthly
   `cron` trigger). The Azure ML pipeline trains on the new data version, registers a new
   `telco-churn-prepared` version and a new `churn-model` version.
4. **Quality gate.** The new model is compared with the model the production API is serving
   (`GET /model`). Only if it is at least 0.80 ROC-AUC **and** better than production does the
   workflow continue; otherwise it stops and the model is tagged `rejected` in the registry.
5. **Rollout.** A new image `churn-api:model-v<N>-<git sha>` is built and rolled out to
   Kubernetes with zero downtime. The CRM, call-center app and dashboard keep calling the same
   endpoint and immediately get predictions from the new model; `/model` and `/health` show
   which version is live.
6. **Rollback.** If something is wrong after all, `kubectl rollout undo` returns to the
   previous image in seconds, because every version is kept as its own image tag.

## 4. Docker & Kubernetes

**Docker** (`api/Dockerfile`): `python:3.10-slim`; dependencies are installed in a separate
layer for fast rebuilds; the container runs as a **non-root user**, has a `HEALTHCHECK`,
and the model version and git commit are baked in as build arguments and OCI labels. `docker-compose.yml` starts the API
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
  * **Autoscaling**: a load test (6 parallel clients each uploading a 1,000-customer CSV to
    `/predict/csv` for 2.5 minutes) pushed CPU to almost 600 % of the requested CPU; the HPA
    scaled from 2 to 4 to 5 pods within about a minute. All 1,441 requests (about 1.44 million
    customer predictions) succeeded, with no failed requests while the new pods started.

![Figure 14 – All Kubernetes resources in the namespace churn: 2 API pods, PostgreSQL StatefulSet with a bound 1 GiB volume, services, the autoscaler and the ingress on churn.localhost. The old replica sets are the earlier model versions, kept for rollbacks.](screenshots/14-kubectl-get-all.png)
*Figure 14 – All Kubernetes resources in the namespace churn: 2 API pods, PostgreSQL StatefulSet with a bound 1 GiB volume, services, the autoscaler and the ingress on churn.localhost. The old replica sets are the earlier model versions, kept for rollbacks.*

![Figure 15 – Autoscaling during the load test: CPU rose far above the 70 % target and the HorizontalPodAutoscaler scaled the API from 2 to 4 to 5 pods. All 1,441 requests succeeded.](screenshots/16-autoscaling.png)
*Figure 15 – Autoscaling during the load test: CPU rose far above the 70 % target and the HorizontalPodAutoscaler scaled the API from 2 to 4 to 5 pods. All 1,441 requests succeeded.*

![Figure 16 – Rollout history: every deployment by the MLOps workflow is a new revision annotated with the model version, git commit and workflow run. Revisions 1–3 were deployed before this annotation was added.](screenshots/15-rollout-history.png)
*Figure 16 – Rollout history: every deployment by the MLOps workflow is a new revision annotated with the model version, git commit and workflow run. Revisions 1–3 were deployed before this annotation was added.*

## 5. Automation

* **Version control** of everything the pipeline uses:
  * **Code**: training code, API, Azure ML configuration (YAML), Kubernetes manifests and
    workflows are in Git.
  * **Data**: raw and transformed data are Azure ML **data assets**. The raw data only gets a
    new version when its content hash changes, so versions mean something.
  * **Model**: the Azure ML **model registry**, every version tagged with git commit, pipeline
    job, data versions and the quality-gate result.
  * **API**: the API has a semantic version in the code (`API_VERSION = "1.1.0"`). Every image
    is tagged `model-v<N>-<git sha>` and carries both as OCI labels; `/health` and `/model`
    return `api_version`, `git_sha` and `model_version`; and each Kubernetes revision is
    annotated with the model version, commit and workflow run (`kubectl rollout history`).
  So for whatever is running you can trace: API revision → image → model → pipeline job →
  data versions → code commit.
* **CI** (`.github/workflows/ci.yml`): on each push and pull request: install, train a quick
  model, run the 9 pytest tests and build the Docker image.
* **MLOps pipeline** (`.github/workflows/mlops.yml`):
  1. `train`: version data and environment (only if changed), run the Azure ML pipeline,
     register the prepared data and the model, then run the **quality gate**
     (`scripts/quality_gate.py`).
  2. `build`: build `churn-api:model-v<N>-<git sha>` and push a copy to GitHub Container Registry.
  3. `deploy`: apply the manifests with the new tag, annotate the revision, wait for the
     zero-downtime rollout, and run a smoke test in the cluster that checks the new model
     version is really live.
* **Dynamic pipeline: checks and skipped tasks**
  * *Trigger checks*: automatic runs only start for pushes to `main` that change `src/` or
    `azureml/` (path filters), and only when the repository variable `AZURE_ENABLED` is
    `true`. Changing the report or the API code does not retrain the model.
  * *Skipping work that is not needed*: the data asset and the environment are only
    re-registered when their content hash changed.
  * *Quality gate*: if the new model's ROC-AUC is below 0.80 or not better than the model
    in production, `build` and `deploy` are **skipped** and the model is tagged `rejected`.
    The decision and the numbers are written to the run's summary page.
  * *Manual inputs*: `force_deploy` overrides the gate (e.g. to roll out an API code change
    with the same model) and `deploy: false` builds without deploying.
  * *Smoke test*: the run fails if the API in the cluster does not report the new model version.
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

![Figure 17 – CI workflow on every push: install, train a model, run the tests and build the Docker image.](screenshots/17-ci-run.png)
*Figure 17 – CI workflow on every push: install, train a model, run the tests and build the Docker image.*

![Figure 18 – MLOps run where the quality gate stopped the deployment: the new model (ROC-AUC 0.8422) was not better than production v2 (0.8422), so build and deploy were skipped and the model was tagged rejected.](screenshots/18-mlops-run-gate-skip.png)
*Figure 18 – MLOps run where the quality gate stopped the deployment: the new model (ROC-AUC 0.8422) was not better than production v2 (0.8422), so build and deploy were skipped and the model was tagged rejected.*

![Figure 19 – MLOps run with all jobs green: train in Azure ML → build image churn-api:model-v4-c1484ab → zero-downtime rollout to Kubernetes and smoke test.](screenshots/19-mlops-run-deploy.png)
*Figure 19 – MLOps run with all jobs green: train in Azure ML → build image churn-api:model-v4-c1484ab → zero-downtime rollout to Kubernetes and smoke test.*

![Figure 20 – The self-hosted runner roxana-laptop (label laptop) that runs the MLOps workflow, next to the Kubernetes cluster and with access to Azure.](screenshots/20-self-hosted-runner.png)
*Figure 20 – The self-hosted runner roxana-laptop (label laptop) that runs the MLOps workflow, next to the Kubernetes cluster and with access to Azure.*

![Figure 21 – The GitHub repository with all code, Azure ML configuration, Kubernetes manifests and workflows.](screenshots/21-repository.png)
*Figure 21 – The GitHub repository with all code, Azure ML configuration, Kubernetes manifests and workflows.*

### Possible next steps
* Scheduled retraining (monthly `cron` trigger) once new labelled data arrives.
* Drift monitoring on the stored predictions in PostgreSQL.
* GitHub-hosted runners with OIDC login and a cloud cluster (AKS) in a real company setup.

## 6. Source code
Repository: https://github.com/brumaroxana/mlops-churn-prediction
