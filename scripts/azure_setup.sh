#!/usr/bin/env bash
# One-time setup of the Azure ML workspace, compute, data asset and environment,
# inside an existing resource group (I have Contributor rights on that group only).
# Usage (Git Bash):  bash scripts/azure_setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

az extension add --name ml --upgrade --only-show-errors

LOCATION=$(az group show --subscription "$SUBSCRIPTION_ID" --name "$RG" --query location --output tsv)
echo ">> Using resource group $RG ($LOCATION) in subscription $SUBSCRIPTION"

STATE=$(az provider show --subscription "$SUBSCRIPTION_ID" --namespace Microsoft.MachineLearningServices \
  --query registrationState --output tsv)
if [ "$STATE" != "Registered" ]; then
  echo "Resource provider Microsoft.MachineLearningServices is '$STATE'; ask the subscription owner to register it."
  exit 1
fi

echo ">> Azure ML workspace $WS (also creates storage, key vault, app insights)"
if ! az ml workspace show --subscription "$SUBSCRIPTION_ID" --resource-group "$RG" --name "$WS" --output none 2>/dev/null; then
  az ml workspace create --subscription "$SUBSCRIPTION_ID" --resource-group "$RG" \
    --name "$WS" --location "$LOCATION" --tags owner=roxana.bruma purpose=mlops-assignment --output none
fi

echo ">> Compute cluster (small VM, scales to 0 when idle)"
az ml compute create --file azureml/compute.yml $AML --output none

echo ">> Data asset"
if [ ! -f data/telco_churn.csv ]; then bash scripts/download_data.sh; fi
az ml data create --file azureml/data.yml $AML --output none

echo ">> Training environment (image build runs on first job)"
az ml environment create --file azureml/environment.yml $AML --output none

echo "Done. Open https://ml.azure.com to see workspace $WS."
