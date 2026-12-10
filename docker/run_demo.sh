#!/bin/bash
# Headless SVN-ICP demo on a KITTI raw drive (needs --gpus all and the data mounted at /data).
#   env: DATA=/data DRIVE=2011_09_26_drive_0001 MAX_SCANS=0 CLASS_TYPE=SVNICP|SVGDICP PARTICLES=30
set -u
DATA=${DATA:-/data}
DRIVE=${DRIVE:-2011_09_26_drive_0001}
MAX_SCANS=${MAX_SCANS:-0}
CLASS_TYPE=${CLASS_TYPE:-SVNICP}
PARTICLES=${PARTICLES:-30}
OUT=${OUT:-/tmp/svnicp_kitti}
mkdir -p "$OUT"

if ! nvidia-smi -L >/dev/null 2>&1; then
  echo "[demo] no NVIDIA GPU visible (run with --gpus all): SVN-ICP hard-codes torch::kCUDA"
  echo "[demo] RESULT: FAIL"; exit 1
fi
nvidia-smi -L
if [ ! -d "$DATA/${DRIVE:0:10}/${DRIVE}_sync/velodyne_points" ]; then
  echo "[demo] $DATA/${DRIVE:0:10}/${DRIVE}_sync not found: run docker/fetch_kitti.sh <data> and mount it at /data"
  echo "[demo] RESULT: FAIL"; exit 1
fi

LR=1.0; [ "$CLASS_TYPE" = "SVGDICP" ] && LR=0.03
PARAMS=/ws/src/SVN-ICP/docker/kitti.yaml
ros2 run svn-icp svnicp_lio_node --ros-args -r __ns:=/svnicp -r __node:=SVNICP \
  --params-file "$PARAMS" -p class_type:=$CLASS_TYPE -p SVNICP_parameters.lr:=$LR \
  -p SVNICP_parameters.particle_size:=$PARTICLES > "$OUT/svnicp_node.log" 2>&1 &
NODE_PID=$!

python3 /ws/src/SVN-ICP/docker/kitti_svnicp_demo.py --data "$DATA" --drive "$DRIVE" \
  --max-scans "$MAX_SCANS" --out "$OUT"
RC=$?
pkill -INT -f svnicp_lio_node 2>/dev/null; for _ in 1 2 3 4 5; do pgrep -f svnicp_lio_node >/dev/null || break; sleep 1; done
{ pkill -9 -f svnicp_lio_node; wait $NODE_PID; } 2>/dev/null
echo "[demo] svnicp_lio_node log (tail):"
grep -E "Particle Count|Align Process Time|error|Error|terminate" "$OUT/svnicp_node.log" | tail -n 5
AT=$(grep -oP "Align Process Time : \K[0-9.e-]+" "$OUT/svnicp_node.log" | awk '{s+=$1;n++} END{if(n) printf "%.1f ms over %d scans", 1000*s/n, n}')
echo "[demo] mean SVN-ICP align time on GPU: $AT"
exit $RC
