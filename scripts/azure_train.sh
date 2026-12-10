#!/usr/bin/env bash
# Run the training pipeline in Azure ML, register the model, download it into api/model.
# Used locally and by .github/workflows/mlops.yml.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

JOB=$(az ml job create --file azureml/pipeline.yml $AML --query name --output tsv)
echo ">> Submitted pipeline job $JOB"
az ml job stream --name "$JOB" $AML

STATUS=$(az ml job show --name "$JOB" $AML --query status --output tsv)
if [ "$STATUS" != "Completed" ]; then
  echo "Pipeline ended with status $STATUS"; exit 1
fi

VERSION=$(az ml model create --name "$MODEL_NAME" --type custom_model \
  --path "azureml://jobs/$JOB/outputs/model_output" \
  --description "Churn classifier (best of 3 candidates)" \
  --tags "pipeline_job=$JOB" "git_sha=${GITHUB_SHA:-local}" \
  $AML --query version --output tsv)
echo ">> Registered $MODEL_NAME version $VERSION"

rm -rf .model_download
az ml model download --name "$MODEL_NAME" --version "$VERSION" --download-path .model_download $AML
SRC=$(dirname "$(find .model_download -name model.joblib | head -n 1)")
rm -rf api/model && mkdir -p api/model && cp "$SRC"/* api/model/
echo "$VERSION" > api/model/VERSION
rm -rf .model_download
echo ">> Model version $VERSION is in api/model"
cat api/model/metrics.json

# Expose the version to GitHub Actions when running there
if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "model_version=$VERSION" >> "$GITHUB_OUTPUT"; fi
