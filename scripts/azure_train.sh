#!/usr/bin/env bash
# Run the training pipeline in Azure ML, register the transformed data and the model,
# and download the model into api/model. Used locally and by .github/workflows/mlops.yml.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

# Pin the exact raw data version, so the lineage (data -> prepared data -> model) is explicit
RAW_VERSION=$(az ml data show --name telco-churn-raw --label latest $AML --query version --output tsv)
echo ">> Training on telco-churn-raw version $RAW_VERSION"

# Write the transformed data to a known folder in the workspace's default datastore, so it can
# be registered as a data asset afterwards (data assets need a datastore path, not a job path)
PREP_PATH="azureml://datastores/workspaceblobstore/paths/churn/prepared/$(date -u +%Y%m%d-%H%M%S)-$RANDOM/"

JOB=$(az ml job create --file azureml/pipeline.yml $AML \
  --set "inputs.raw_data.path=azureml:telco-churn-raw:$RAW_VERSION" \
        "outputs.prepared_data.path=$PREP_PATH" \
  --query name --output tsv)
echo ">> Submitted pipeline job $JOB"
az ml job stream --name "$JOB" $AML

STATUS=$(az ml job show --name "$JOB" $AML --query status --output tsv)
if [ "$STATUS" != "Completed" ]; then
  echo "Pipeline ended with status $STATUS"; exit 1
fi

# The cleaned + split data (train.csv / test.csv) becomes a versioned data asset of its own
PREP_VERSION=$(az ml data create --name telco-churn-prepared --type uri_folder \
  --path "$PREP_PATH" \
  --description "Cleaned Telco churn data, stratified 80/20 train/test split (output of prepare-data)" \
  --set "tags.raw_data_version=$RAW_VERSION" "tags.pipeline_job=$JOB" \
  $AML --query version --output tsv)
echo ">> Registered telco-churn-prepared version $PREP_VERSION"

VERSION=$(az ml model create --name "$MODEL_NAME" --type custom_model \
  --path "azureml://jobs/$JOB/outputs/model_output" \
  --description "Churn classifier (best of 3 candidates)" \
  --set "tags.pipeline_job=$JOB" "tags.git_sha=${GITHUB_SHA:-local}" \
        "tags.raw_data_version=$RAW_VERSION" "tags.prepared_data_version=$PREP_VERSION" \
        "tags.status=candidate" \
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

# Expose the versions to GitHub Actions when running there
if [ -n "${GITHUB_OUTPUT:-}" ]; then
  {
    echo "model_version=$VERSION"
    echo "raw_data_version=$RAW_VERSION"
    echo "prepared_data_version=$PREP_VERSION"
    echo "pipeline_job=$JOB"
  } >> "$GITHUB_OUTPUT"
fi
