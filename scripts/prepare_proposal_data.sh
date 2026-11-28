#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  printf 'Usage: %s STUDY_DIR PILOT_DATA_DIR\n' "$0" >&2
  exit 2
fi

study_data_dir="$1/data"
pilot_data_dir="$2"
python_bin=${PYTHON:-python}
shard_dir="$pilot_data_dir/youtube8m-shards"
mkdir -p -- "$study_data_dir" "$pilot_data_dir"
if [[ "$study_data_dir" -ef "$pilot_data_dir" ]]; then
  printf 'The study and pilot dataset directories must be different.\n' >&2
  exit 2
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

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

prepare_public yfcc "$pilot_data_dir/yfcc.npz" 30000
prepare_public laion "$pilot_data_dir/laion.npz" 30000 --shard 0 --seed 42
prepare_youtube8m "$pilot_data_dir/youtube8m.npz" 15000 16

prepare_public yfcc "$study_data_dir/yfcc.npz" 100000
if [[ ! -s "$study_data_dir/laion.npz" ]]; then
  prepare_public laion "$study_data_dir/laion-candidate.npz" 100200 --shard 0 --seed 42
fi
if [[ ! -s "$study_data_dir/youtube8m.npz" ]]; then
  prepare_youtube8m "$study_data_dir/youtube8m-candidate.npz" 100200 100
fi
"$python_bin" scripts/match_proposal_queries.py "$study_data_dir" "$pilot_data_dir"
