#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <dataset-json-folder> [train.py options...]" >&2
  exit 2
fi

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dataset_json_folder="$1"
shift

exec python "$project_root/train.py" --dataset-json-folder "$dataset_json_folder" "$@"
