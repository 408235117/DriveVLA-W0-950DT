#!/usr/bin/env bash
# Download OpenScene v1.1 trainval camera shards (the NAVSIM sensor blobs).
#
# After extraction the tree is
#   <out>/openscene-v1.1/sensor_blobs/trainval/<log>/CAM_F0/<frame>.jpg
# so pass <out>/openscene-v1.1/sensor_blobs/trainval as --data_root for
#   <data_root>/<log>/CAM_F0/<frame>.jpg
#
# Usage:
#   bash tools/pickle_gen/download_openscene_camera.sh --out /mnt/sfs_turbo/lmc/navsim_openscene
#   bash tools/pickle_gen/download_openscene_camera.sh --out DIR --start 0 --end 9
#
# Full trainval camera set is 200 shards, ~4.7 GB each (~940 GB total).
set -euo pipefail

OUT=""
START=0
END=199
MIRROR="${HF_ENDPOINT:-https://hf-mirror.com}"

die() { echo "ERROR: $*" >&2; exit 1; }

need_value() {
  local opt="$1"
  shift
  if [ "$#" -lt 1 ] || [ -z "${1:-}" ] || [[ "$1" == --* ]]; then
    die "$opt requires a value"
  fi
}

while [[ $# -gt 0 ]]; do
  _opt="$1"
  shift
  case "$_opt" in
    --out)    need_value "$_opt" "$@"; OUT="$1";    shift ;;
    --start)  need_value "$_opt" "$@"; START="$1";  shift ;;
    --end)    need_value "$_opt" "$@"; END="$1";    shift ;;
    --mirror) need_value "$_opt" "$@"; MIRROR="$1"; shift ;;
    *) die "unknown option: $_opt" ;;
  esac
done

[[ -n "$OUT" ]] || { echo "--out is required" >&2; exit 1; }
mkdir -p "$OUT"

BASE="$MIRROR/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_sensor_trainval_camera"
for i in $(seq "$START" "$END"); do
  TAR="$OUT/openscene_sensor_trainval_camera_${i}.tgz"
  echo "[shard $i] downloading"
  wget -c -q --show-progress "$BASE/openscene_sensor_trainval_camera_${i}.tgz" -O "$TAR"
  echo "[shard $i] extracting"
  tar -xzf "$TAR" -C "$OUT"
  rm -f "$TAR"
done

echo "done: $OUT/openscene-v1.1/sensor_blobs/trainval"
