# TelcoNova Churn Prediction — MLOps project

Predicts which telecom customers are about to cancel their subscription.
Trained with an **Azure Machine Learning pipeline**, served with **FastAPI**,
packaged with **Docker**, deployed on **Kubernetes** with **PostgreSQL** for storing predictions,
and automated with **GitHub Actions**.

```
src/            prep.py, train.py, features.py   -> run as Azure ML pipeline steps
azureml/        compute, data asset, environment, pipeline (Azure ML CLI v2 YAML)
scripts/        azure_setup.sh, azure_train.sh, download_data.sh
api/            FastAPI app + Dockerfile (model is copied in from the Azure ML registry)
k8s/            namespace, PostgreSQL StatefulSet, API Deployment/Service/HPA/Ingress (kustomize)
tests/          pytest tests for data prep and the API
.github/        ci.yml (tests + docker build), mlops.yml (train -> register -> build -> deploy)
report/         the written report
```

## 1. Local development
```bash
python -m venv .venv && .venv/Scripts/activate        # Windows (Git Bash: source .venv/Scripts/activate)
pip install -r requirements-dev.txt
bash scripts/download_data.sh
python src/prep.py  --data data/telco_churn.csv --output data/prepared
python src/train.py --data data/prepared --model-output api/model
pytest
cd api && uvicorn app.main:app --reload                 # http://localhost:8000/docs
```

## 2. Azure Machine Learning
```bash
az login
bash scripts/azure_setup.sh     # workspace, compute cluster, data asset, environment
bash scripts/azure_train.sh     # runs the pipeline, registers the model, downloads it to api/model
```
Defaults: subscription "MCT STUDENT", existing resource group `mlops-backup`, workspace `mlw-churn-bruma`
(override with `AZ_SUBSCRIPTION`, `AZ_RESOURCE_GROUP`, `AZ_WORKSPACE`). After grading: `bash scripts/azure_cleanup.sh`.

## 3. Docker
```bash
docker compose up --build       # API + PostgreSQL on http://localhost:8000/docs
```

## 4. Kubernetes (Docker Desktop, kubeadm)
```bash
docker build -t churn-api:local api       # Docker Desktop k8s uses local images directly
kubectl config use-context docker-desktop
kubectl apply -k k8s/
kubectl -n churn get all,pvc,hpa,ingress
kubectl -n churn port-forward svc/churn-api 18080:80     # http://localhost:18080/docs
```
Optional cluster add-ons, needed for the HPA (CPU metrics) and the Ingress:
```bash
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl -n kube-system patch deployment metrics-server --type=json \
  -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/controller-v1.12.0/deploy/static/provider/cloud/deploy.yaml
```
`--kubelet-insecure-tls` is only for a local Docker Desktop cluster, where the kubelet
uses a self-signed certificate. Then the API is also at http://churn.localhost/docs.

## 5. GitHub Actions
* `ci.yml` runs on every push/PR: trains a model, runs pytest, builds the image.
* `mlops.yml` (manual, or on changes in `src/`/`azureml/` when the repository variable
  `AZURE_ENABLED=true`): Azure ML pipeline → model registry → image `churn-api:model-v<N>`
  (also pushed to `ghcr.io/<owner>/churn-api`) → rollout on Kubernetes → smoke test.

`mlops.yml` runs on a **self-hosted runner** with label `laptop`: the machine that has `az login`
done for the "MCT STUDENT" subscription and the Docker Desktop Kubernetes cluster.
Setup (once): download the runner from *Settings → Actions → Runners → New self-hosted runner*
into `C:\Users\<you>\actions-runner`, run `config.cmd ... --labels laptop`.
Start it before running the workflow with `C:\Users\<you>\actions-runner\start-runner.cmd`
(puts Git Bash first in PATH so `shell: bash` steps don't use WSL).

The workflow skips `build` and `deploy` when the **quality gate** (`scripts/quality_gate.py`) rejects the
new model: ROC-AUC below 0.80, or not better than the model the production API serves (`GET /model`).
Run it with `force_deploy` to deploy anyway. Data and environment versions are only created when
their content changed (`scripts/register_assets.sh`).
