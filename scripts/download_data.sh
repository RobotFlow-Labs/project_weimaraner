#!/usr/bin/env bash
# Dataset discovery helper for WEIMARANER.
set -euo pipefail

SHARED="${DATASET_DIR:-/Volumes/AIFlowDev/RobotFlowLabs/datasets}"
WAVE_STAGE="${SHARED}/wave10_staging"

required=(
  "visdrone"
  "uavdt"
  "dronevehicle"
  "seadronessee"
  "mega_uav_1p8m"
)

check_one() {
  local key="$1"
  if find "${SHARED}" -maxdepth 5 -type d -iname "*${key}*" | grep -q .; then
    echo "[FOUND] ${key}"
  else
    echo "[MISSING] ${key}"
  fi
}

echo "Checking dataset volume: ${SHARED}"
if [[ ! -d "${SHARED}" ]]; then
  echo "ERROR: dataset volume not mounted: ${SHARED}"
  exit 1
fi

for d in "${required[@]}"; do
  check_one "${d}"
done

echo
echo "Known public sources (manual download/legal review required):"
echo "- VisDrone: https://github.com/VisDrone/VisDrone-Dataset"
echo "- UAVDT: https://github.com/VisDrone/UAVDT"
echo "- DroneVehicle: https://github.com/VisDrone/DroneVehicle"
echo "- SeaDronesSee: https://seadronessee.cs.uni-tuebingen.de/"
echo "- AWMM-100K: not directly published in CAWM repo; request/access required"

echo
echo "No automatic download is performed in stage-0."
