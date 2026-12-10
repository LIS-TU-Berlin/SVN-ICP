#!/bin/bash
# Download one KITTI raw drive (synced velodyne + OXTS) and its calibration into <data> (default ./kitti_data).
#   bash docker/fetch_kitti.sh <data> [2011_09_26_drive_0001]
set -e
DATA=${1:-./kitti_data}; DRIVE=${2:-2011_09_26_drive_0001}; DATE=${DRIVE:0:10}
BASE=https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data
mkdir -p "$DATA"; cd "$DATA"
[ -f ${DRIVE}_sync.zip ] || curl -L -o ${DRIVE}_sync.zip $BASE/$DRIVE/${DRIVE}_sync.zip
[ -f ${DATE}_calib.zip ] || curl -L -o ${DATE}_calib.zip $BASE/${DATE}_calib.zip
unzip -n -q ${DRIVE}_sync.zip && unzip -n -q ${DATE}_calib.zip
ls -d $DATE/${DRIVE}_sync/velodyne_points $DATE/calib_imu_to_velo.txt
