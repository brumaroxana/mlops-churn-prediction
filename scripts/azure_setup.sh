#!/usr/bin/env bash
# One-time setup of the Azure ML workspace, compute, data asset and environment.
# Usage (Git Bash):  bash scripts/azure_setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

az extension add --name ml --upgrade --only-show-errors
az provider register --namespace Microsoft.MachineLearningServices --wait

echo ">> Resource group $RG ($LOCATION)"
az group create --name "$RG" --location "$LOCATION" --output none

echo ">> Azure ML workspace $WS (also creates storage, key vault, app insights)"
az ml workspace create --name "$WS" --resource-group "$RG" --location "$LOCATION" --output none

echo ">> Compute cluster (scales to 0 when idle)"
az ml compute create --file azureml/compute.yml $AML --output none

echo ">> Data asset"
if [ ! -f data/telco_churn.csv ]; then bash scripts/download_data.sh; fi
az ml data create --file azureml/data.yml $AML --output none

echo ">> Training environment (image build runs on first job)"
az ml environment create --file azureml/environment.yml $AML --output none

echo "Done. Open https://ml.azure.com to see workspace $WS."
