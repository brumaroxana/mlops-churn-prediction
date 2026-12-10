# Shared settings for the Azure scripts. Override any of them with environment variables.
RG="${AZ_RESOURCE_GROUP:-rg-mlops-churn}"
WS="${AZ_WORKSPACE:-mlw-churn}"
LOCATION="${AZ_LOCATION:-westeurope}"
MODEL_NAME="${MODEL_NAME:-churn-model}"
AML="--resource-group $RG --workspace-name $WS"
