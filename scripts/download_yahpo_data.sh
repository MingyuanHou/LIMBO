#!/usr/bin/env bash
set -euo pipefail

TARGET_DIR="${1:-data/yahpo_data}"

if [ -d "$TARGET_DIR" ] && [ -n "$(ls -A "$TARGET_DIR" 2>/dev/null)" ]; then
  echo "YAHPO data directory already exists and is non-empty: $TARGET_DIR"
  exit 0
fi

mkdir -p "$(dirname "$TARGET_DIR")"
echo "Cloning official yahpo_data repository into $TARGET_DIR ..."
git clone --depth 1 https://github.com/slds-lmu/yahpo_data.git "$TARGET_DIR"
echo "Done. Pass --yahpo-data-dir $TARGET_DIR or export LIMBO_YAHPO_DATA_DIR=$TARGET_DIR"
