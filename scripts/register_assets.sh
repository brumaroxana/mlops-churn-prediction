#!/usr/bin/env bash
# Register the raw data asset and the training environment in Azure ML, but only create a new
# version when the content really changed. A SHA-256 hash of the files is stored as a tag on
# each version and compared with the latest version.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

file_hash() { cat "$@" | sha256sum | cut -c1-16; }

register_if_changed() {   # $1 = asset kind (data|environment), $2 = name, $3 = yml, $4.. = files to hash
  local kind=$1 name=$2 yml=$3; shift 3
  local hash latest_hash version
  hash=$(file_hash "$@")
  latest_hash=$(az ml "$kind" show --name "$name" --label latest $AML --query "tags.sha256" --output tsv 2>/dev/null || true)
  if [ "$hash" = "$latest_hash" ]; then
    version=$(az ml "$kind" show --name "$name" --label latest $AML --query version --output tsv)
    echo ">> $kind $name unchanged (sha256 $hash), reusing version $version"
  else
    version=$(az ml "$kind" create --file "$yml" $AML --set "tags.sha256=$hash" --query version --output tsv)
    echo ">> $kind $name changed (sha256 $hash), created version $version"
  fi
}

if [ ! -f data/telco_churn.csv ]; then bash scripts/download_data.sh; fi
register_if_changed data telco-churn-raw azureml/data.yml data/telco_churn.csv
register_if_changed environment churn-train-env azureml/environment.yml azureml/environment.yml azureml/conda.yml
