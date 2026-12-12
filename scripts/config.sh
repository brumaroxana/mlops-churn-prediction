# Shared settings for the Azure scripts. Override any of them with environment variables.
# Defaults target the shared "MCT STUDENT" subscription: I may only create resources inside the
# existing resource group "mlops-backup", which other students use too, so names are personal.
SUBSCRIPTION="${AZ_SUBSCRIPTION:-MCT STUDENT}"
RG="${AZ_RESOURCE_GROUP:-mlops-backup}"
WS="${AZ_WORKSPACE:-mlw-churn-bruma}"
MODEL_NAME="${MODEL_NAME:-churn-model}"

# The subscription name contains a space, so pass its id to every command instead
SUBSCRIPTION_ID=$(az account show --subscription "$SUBSCRIPTION" --query id --output tsv)
AML="--subscription $SUBSCRIPTION_ID --resource-group $RG --workspace-name $WS"
