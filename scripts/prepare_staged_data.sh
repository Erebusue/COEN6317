#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  printf 'Usage: %s {yfcc|laion|youtube8m} DATA_DIR\n' "$0" >&2
  exit 2
fi

cd "$(dirname "$0")/.."
family=$1
data_dir=$2
source_dir="$data_dir/source"
python_bin=${PYTHON:-python}
shard_dir="$source_dir/youtube8m-shards"
output="$data_dir/$family.npz"
if [[ -s "$output" ]]; then exit 0; fi

prepare_public() {
  local family=$1 output=$2 vectors=$3
  shift 3
  if [[ ! -s "$output" ]]; then
    "$python_bin" scripts/prepare_public.py "$family" \
      --vectors "$vectors" --queries 200 --start-row 0 --output "$output" "$@"
  fi
}

download_shard() (
  local filename=$1 output=$2 temporary url
  url="https://storage.googleapis.com/youtube8m-ml/2/video/train/$filename"
  temporary=$(mktemp "$output.part.XXXXXX")
  trap 'rm -f -- "$temporary"' EXIT

  printf 'Downloading YouTube-8M shard %s\n' "$filename"
  if command -v curl >/dev/null 2>&1; then
    curl --fail --location --silent --show-error --retry 2 --output "$temporary" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget --no-verbose --tries=3 --output-document="$temporary" "$url"
  else
    printf 'YouTube-8M shard downloads require curl or wget.\n' >&2
    return 1
  fi
  if [[ ! -s "$temporary" ]]; then
    printf 'Downloaded an empty YouTube-8M shard: %s\n' "$filename" >&2
    return 1
  fi
  mv -- "$temporary" "$output"
)

prepare_youtube8m() {
  local output=$1 vectors=$2 shard_count=$3 shard filename path
  local -a inputs=()
  if [[ -s "$output" ]]; then
    return
  fi
  mkdir -p -- "$shard_dir"
  for ((shard = 0; shard < shard_count; shard++)); do
    printf -v filename 'train%02X.tfrecord' "$shard"
    path="$shard_dir/$filename"
    if [[ ! -s "$path" ]]; then
      download_shard "$filename" "$path"
    fi
    inputs+=("$path")
  done
  "$python_bin" -m filtered_ann.datasets youtube8m --input "${inputs[@]}" \
    --limit "$vectors" --queries 200 --seed 42 --output "$output"
}

prefix="$source_dir/$family-prefix.npz"
candidate="$source_dir/$family-candidate.npz"
case "$family" in
  yfcc)
    prepare_public yfcc "$output" 100000
    exit 0
    ;;
  laion)
    prepare_public laion "$prefix" 30000 --shard 0 --seed 42
    prepare_public laion "$candidate" 100200 --shard 0 --seed 42
    ;;
  youtube8m)
    prepare_youtube8m "$prefix" 15000 16
    prepare_youtube8m "$candidate" 100200 100
    ;;
  *)
    printf 'Unknown dataset: %s\n' "$family" >&2
    exit 2
    ;;
esac
"$python_bin" scripts/match_staged_queries.py "$family" "$prefix" "$candidate" "$output"
