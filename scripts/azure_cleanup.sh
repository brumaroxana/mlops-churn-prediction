#!/usr/bin/env bash
# Delete everything this project created in the shared resource group (run after grading).
# Only resources tagged/named for this project are removed; the resource group itself stays.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

echo "This deletes workspace $WS and its storage, key vault, app insights and container registry in $RG."
read -r -p "Type the workspace name to confirm: " answer
[ "$answer" = "$WS" ] || { echo "Cancelled"; exit 1; }

az ml workspace delete --subscription "$SUBSCRIPTION_ID" --resource-group "$RG" --name "$WS" \
  --all-resources --permanently-delete --yes
