#!/bin/bash
# Download a SUBSET of the Kinetics-400 training set from the CVDF mirror.
#
# Why a subset: the full train split is 242 shards / ~246k clips / ~450GB. The
# K400 retention probe only needs enough train data to fit a linear head on
# frozen features, so we take an evenly-spaced sample of shards instead.
#
# Why shard sampling is a valid class sample: the CVDF tars are sorted by
# youtube_id, NOT by label. Streaming the tar index of part_0 and part_137
# gave 227 and 241 distinct classes per ~400 clips respectively, i.e. each
# shard is already a near-uniform draw over the 400 classes. Taking every
# (242/N)-th shard spreads the draw across the whole id range.
#
# Footprint for N=48: ~80GB of archives + ~80GB extracted (~160GB peak).
# Delete <k400_dir>/train_tars afterwards to halve that.
#
# Usage: bash evaluation/download_k400_train_subset.sh /path/to/k400 [n_shards] [parallelism]

set -euo pipefail

K400_DIR="${1:-}"
N_SHARDS="${2:-48}"
JOBS="${3:-8}"

if [ -z "$K400_DIR" ]; then
  echo "Usage: bash evaluation/download_k400_train_subset.sh /path/to/k400 [n_shards] [parallelism]" >&2
  exit 1
fi

mkdir -p "$K400_DIR/train_tars" "$K400_DIR/train" "$K400_DIR/annotations"

avail_gb=$(df -Pk "$K400_DIR" | awk 'NR==2 {print int($4/1048576)}')
echo "==> Target: $K400_DIR (${avail_gb}GB free), ${N_SHARDS} shards, ${JOBS} streams"

echo "==> Fetching shard list and annotations"
curl -sSfL https://s3.amazonaws.com/kinetics/400/train/k400_train_path.txt \
  -o "$K400_DIR/k400_train_path.txt"
curl -sSfL https://s3.amazonaws.com/kinetics/400/annotations/train.csv \
  -o "$K400_DIR/annotations/train.csv"

TOTAL=$(grep -c . "$K400_DIR/k400_train_path.txt")
echo "    ${TOTAL} shards available, selecting ${N_SHARDS} evenly spaced"

# Evenly-spaced selection, recorded so the exact subset is reproducible and
# citable in the figure caption.
python3 - "$K400_DIR" "$TOTAL" "$N_SHARDS" <<'PY'
import sys
k400_dir, total, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
urls = [l.strip() for l in open(f"{k400_dir}/k400_train_path.txt") if l.strip()]
idx = sorted({round(i * total / n) % total for i in range(n)})
with open(f"{k400_dir}/k400_train_subset_shards.txt", "w") as f:
    for i in idx:
        f.write(urls[i] + "\n")
print(f"    shard indices: {idx[:8]}{' ...' if len(idx) > 8 else ''} ({len(idx)} total)")
PY

echo "==> Downloading (resumable — re-run to continue after a timeout)"
xargs -P "$JOBS" -n 1 wget -q -c -P "$K400_DIR/train_tars" \
  < "$K400_DIR/k400_train_subset_shards.txt"

echo "==> Verifying archives"
bad=0
for tar_file in "$K400_DIR"/train_tars/*.tar.gz; do
  if ! gzip -t "$tar_file" 2>/dev/null; then
    echo "[ERROR] Corrupt or truncated: $(basename "$tar_file")" >&2
    bad=$((bad + 1))
  fi
done
if [ "$bad" -gt 0 ]; then
  echo "[ERROR] $bad archive(s) failed. Delete them and re-run to refetch." >&2
  exit 1
fi

echo "==> Extracting with ${JOBS} parallel streams"
find "$K400_DIR/train_tars" -name '*.tar.gz' -print0 \
  | xargs -0 -P "$JOBS" -I {} tar -xzf {} -C "$K400_DIR/train" --strip-components=1

n_mp4=$(find "$K400_DIR/train" -name '*.mp4' | wc -l)
echo "==> Done: ${n_mp4} clips in $K400_DIR/train"
echo "    Subset manifest: $K400_DIR/k400_train_subset_shards.txt"
echo "    Reclaim space with: rm -rf $K400_DIR/train_tars"
