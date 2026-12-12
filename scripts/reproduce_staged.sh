#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHON="${PYTHON:-python}"

data_dir=data/staged
output_dir=results/reproduced
families=(yfcc laion youtube8m)
prepare_only=false

usage() {
  cat <<'EOF'
Usage: bash scripts/reproduce_staged.sh [options]

  --dataset yfcc|laion|youtube8m   Run one dataset (default: all three)
  --data-dir PATH                Store or reuse prepared datasets (default: data/staged)
  --output-dir PATH              Write benchmark CSVs and ACM figures (default: results/reproduced)
  --prepare-only                 Download and prepare inputs without benchmarking
  -h, --help                     Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset|--data-dir|--output-dir)
      if [[ -z ${2:-} || $2 == --* ]]; then
        printf 'Missing value for %s\n' "$1" >&2
        exit 2
      fi
      case "$1" in
        --dataset)
          case "$2" in
            yfcc|laion|youtube8m) families=("$2") ;;
            *) printf 'Unknown dataset: %s\n' "$2" >&2; exit 2 ;;
          esac
          ;;
        --data-dir) data_dir=$2 ;;
        --output-dir) output_dir=$2 ;;
      esac
      shift 2
      ;;
    --prepare-only) prepare_only=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

plot=false
if [[ $prepare_only == false && ${#families[@]} -eq 3 ]]; then
  "$PYTHON" -c 'import matplotlib' || {
    printf 'Install Matplotlib with: python -m pip install -e ".[figures]"\n' >&2
    exit 1
  }
  plot=true
fi

benchmark() {
  local data=$1 output=$2 overfetch=$3
  printf '\nBenchmarking %s with overfetch %s\n' "$data" "$overfetch"
  "$PYTHON" -m filtered_ann benchmark --data "$data" --output "$output" \
    --nlist 64 --nprobe 4 16 --k 10 --overfetch "$overfetch" --bins 32 \
    --target-recall 0.90 --staged-recall-floor 0.92 \
    --repetitions 3 --queries-per-case 20 --threads 1 --seed 42
}

for family in "${families[@]}"; do
  dataset="$data_dir/$family.npz"
  if [[ ! -s "$dataset" ]]; then
    bash scripts/prepare_staged_data.sh "$family" "$data_dir"
  fi
  if [[ $prepare_only == false ]]; then
    benchmark "$dataset" "$output_dir/100k/$family" 10
    benchmark "$dataset" "$output_dir/100k-overfetch50/$family" 50
  fi
done

if [[ $plot == true ]]; then
  "$PYTHON" scripts/plot_staged_results.py --results-dir "$output_dir"
fi
