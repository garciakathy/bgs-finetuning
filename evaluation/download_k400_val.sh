#!/bin/bash
# Download and extract the Kinetics-400 validation set from the CVDF mirror.
#
# Uses direct S3 tars rather than YouTube scraping, so there are no dead links
# and the download is resumable — re-run the script to continue after an
# interruption or a job timeout.
#
# Footprint: 20 shards x ~1.55GB = ~31GB of archives, plus ~31GB extracted.
# Budget ~65GB of free space; the archives can be deleted afterwards.
#
# Usage: bash scripts/download_k400_val.sh /path/to/k400 [parallelism]

set -euo pipefail

K400_DIR="${1:-}"
JOBS="${2:-4}"

if [ -z "$K400_DIR" ]; then
  echo "Usage: bash scripts/download_k400_val.sh /path/to/k400 [parallelism]" >&2
  exit 1
fi

mkdir -p "$K400_DIR/tars" "$K400_DIR/val" "$K400_DIR/annotations"

avail_gb=$(df -Pk "$K400_DIR" | awk 'NR==2 {print int($4/1048576)}')
echo "==> Target: $K400_DIR (${avail_gb}GB free)"
if [ "$avail_gb" -lt 65 ]; then
  echo "[WARN] Less than 65GB free. Extraction may fail partway through." >&2
fi

echo "==> Fetching shard list and annotations"
curl -sSfL https://s3.amazonaws.com/kinetics/400/val/k400_val_path.txt \
  -o "$K400_DIR/k400_val_path.txt"
curl -sSfL https://s3.amazonaws.com/kinetics/400/annotations/val.csv \
  -o "$K400_DIR/annotations/val.csv"
echo "    $(wc -l < "$K400_DIR/k400_val_path.txt") shards to fetch"

echo "==> Downloading with ${JOBS} parallel streams (resumable)"
# -c resumes partial files, so re-running after a timeout costs nothing.
xargs -P "$JOBS" -n 1 wget -q -c -P "$K400_DIR/tars" \
  < "$K400_DIR/k400_val_path.txt"

echo "==> Verifying archives"
bad=0
for tar_file in "$K400_DIR"/tars/*.tar.gz; do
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
# --strip-components=1 flattens the per-shard directory so all clips land in val/.
find "$K400_DIR/tars" -name '*.tar.gz' -print0 \
  | xargs -0 -P "$JOBS" -I {} tar -xzf {} -C "$K400_DIR/val" --strip-components=1

n_clips=$(find "$K400_DIR/val" -name '*.mp4' | wc -l | tr -d ' ')
echo "==> Done: ${n_clips} clips in $K400_DIR/val"
echo "    Annotations: $K400_DIR/annotations/val.csv"
echo "    Expect ~19,000-19,900 clips; well below that means extraction was incomplete."
echo "    Once verified: rm -rf $K400_DIR/tars   # reclaims ~31GB"

