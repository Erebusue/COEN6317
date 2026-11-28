#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHON="${PYTHON:-python}"

prepare_only=false
if [[ ${1:-} == --prepare-only ]]; then
  prepare_only=true
  shift
fi
if [[ ${1:-} == --help || ${1:-} == -h || $# -gt 2 ]]; then
  printf 'Usage: %s [--prepare-only] [study-directory [pilot-data-directory]]\n' "$0"
  if [[ $# -gt 2 ]]; then exit 2; fi
  exit 0
fi

study_dir=${1:-pilot/reproduced-study}
pilot_data_dir=${2:-pilot/data}

if [[ $prepare_only == false ]]; then
  "$PYTHON" -c 'import matplotlib' || {
    printf 'Install the figure dependencies with: python -m pip install -e ".[public-data,figures]"\n' >&2
    exit 1
  }
fi

bash scripts/prepare_proposal_data.sh "$study_dir" "$pilot_data_dir"
if [[ $prepare_only == true ]]; then exit 0; fi

benchmark() {
  local data=$1 output=$2 overfetch=$3
  printf '\nBenchmarking %s with overfetch %s\n' "$data" "$overfetch"
  "$PYTHON" -m filtered_ann benchmark --data "$data" --output "$output" \
    --nlist 32 64 --nprobe 4 16 --k 10 --overfetch "$overfetch" --bins 32 \
    --target-recall 0.90 --repetitions 3 --queries-per-case 20 --threads 1 --seed 42
}

for family in yfcc youtube8m laion; do
  benchmark "$pilot_data_dir/$family.npz" "$study_dir/results/pilot-size/$family" 10
  benchmark "$study_dir/data/$family.npz" "$study_dir/results/100k/$family" 10
  benchmark "$study_dir/data/$family.npz" "$study_dir/results/100k-overfetch50/$family" 50
done

"$PYTHON" scripts/plot_proposal_results.py "$study_dir"
