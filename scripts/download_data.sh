#!/usr/bin/env bash
# The Kaggle dataset "blastchar/telco-customer-churn" is IBM's sample data; IBM publishes
# the same CSV on GitHub, so it can be downloaded without a Kaggle account (also in CI).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
curl -sSfL -o data/telco_churn.csv \
  https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
echo "Downloaded $(wc -l < data/telco_churn.csv) lines to data/telco_churn.csv"
