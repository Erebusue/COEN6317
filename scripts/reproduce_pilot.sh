#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ $# -gt 1 ]]; then
  printf 'Usage: %s [data-and-results-directory]\n' "$0" >&2
  exit 2
fi
run_dir=${1:-pilot}
data_dir="$run_dir/data"
result_dir="$run_dir/results"
mkdir -p "$data_dir"

for distribution in correlated independent; do
  data="$data_dir/synthetic-$distribution.npz"
  if [[ ! -f $data ]]; then
    python -m filtered_ann synthetic --distribution "$distribution" \
      --vectors 30000 --queries 200 --output "$data"
  fi
done
for source in yfcc laion; do
  data="$data_dir/$source.npz"
  if [[ ! -f $data ]]; then
    python scripts/prepare_public.py "$source" --vectors 30000 --queries 200 --output "$data"
  fi
done

if [[ ! -f $data_dir/youtube8m.npz ]]; then
  shards="$data_dir/youtube8m-shards"
  mkdir -p "$shards"
  for suffix in {0..9} {A..F}; do
    filename="train0$suffix.tfrecord"
    if [[ ! -f $shards/$filename ]]; then
      curl --fail --location --retry 2 \
        --output "$shards/$filename.part" \
        "https://storage.googleapis.com/youtube8m-ml/2/video/train/$filename"
      mv "$shards/$filename.part" "$shards/$filename"
    fi
  done
  python -m filtered_ann.datasets youtube8m --input "$shards"/train0*.tfrecord \
    --output "$data_dir/youtube8m.npz" --limit 15000 --queries 200 --seed 42
fi

for source in glove cohere; do
  data="$data_dir/$source.npz"
  if [[ ! -f $data ]]; then
    python scripts/prepare_extra.py "$source" --vectors 10000 --queries 140 --output "$data"
  fi
done

for dataset in synthetic-correlated synthetic-independent yfcc youtube8m laion glove cohere; do
  python -m filtered_ann benchmark --data "$data_dir/$dataset.npz" \
    --output "$result_dir/$dataset" --nlist 32 64 --nprobe 4 16 \
    --repetitions 3 --queries-per-case 20 --threads 1 --seed 42
done
