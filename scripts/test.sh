#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <dataset-json-folder> <checkpoint> [test.py options...]" >&2
  exit 2
fi

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dataset_json_folder="$1"
checkpoint="$2"
shift 2

exec python "$project_root/test.py" \
  --dataset-json-folder "$dataset_json_folder" \
  --weights_path "$checkpoint" \
  "$@"
