---
venue: RAL
year: 2025
repo: LIS-TU-Berlin__SVN-ICP
url: https://github.com/LIS-TU-Berlin/SVN-ICP
commit: c6bd8cf
paper: "SVN-ICP: Uncertainty Estimation of ICP-Based LiDAR Odometry Using Stein Variational Newton"
languages: C++, CUDA, Python (launch)
ros: ROS 2 Humble
upstream_docker: none
replication_files: Dockerfile, docker/entrypoint.sh, docker/run_demo.sh, docker/kitti_svnicp_demo.py, docker/kitti.yaml, docker/fetch_kitti.sh, docker/fastdds.xml
base_image: nvidia/cuda:11.8.0-devel-ubuntu22.04
gpu_required: "yes"
data: downloaded KITTI raw 2011_09_26_drive_0001 (108 Velodyne scans + OXTS, 0.46 GB); authors' SubT-MRS/GEODE ROS 2 bags on Google Drive return 404
demo: svnicp_lio_node (SVN-ICP, 30 particles, LiDAR-only) on a KITTI raw drive streamed scan by scan; per-scan pose + particle std, ATE/RPE against OXTS ground truth
run_command: bash docker/fetch_kitti.sh <data> && docker build -t osrr/lis-tu-berlin__svn-icp:demo . && docker run --rm --gpus all --cpus=3 -e ROS_DOMAIN_ID=54 -v <data>:/data osrr/lis-tu-berlin__svn-icp:demo
result: success
result_detail: "GPU: KITTI raw drive 0001, 108/108 scans aligned, ATE RMSE 0.074 m over 106.9 m (SE3-aligned), RPE 0.052 m/frame, particle std ~(5.5, 3.2, 2.5) cm, (0.04, 0.04, 0.12) deg; ~1 s/scan align with 3 CPU cores"
fixes: robin-map built from source (no jammy package); LibTorch 2.5.0+cu118 via -DTorch_DIR (CMakeLists hard-codes author's libtorch path); install libsvnicp.so/libodom.so that upstream CMake does not install; own KITTI config + player/evaluator since dataset bags are unavailable
image_size: 14.9 GB
build_minutes: 12
work_minutes: 60
date: "2026-12-10"
---

## Summary

SVN-ICP is a ROS 2 LiDAR(-inertial) odometry whose scan-to-map ICP is solved with Stein Variational
Newton over 6-DoF pose particles; the particle spread gives a per-scan pose covariance (optionally fed into
an ESKF with IMU). The core uses LibTorch purely as a GPU tensor library with `torch::kCUDA` hard-coded, plus
a pytorch3d CUDA KNN kernel, so it needs an NVIDIA GPU (no CPU path). No network training is involved.

The package builds in a CUDA 11.8 + ROS 2 Humble + LibTorch 2.5.0 image. The authors' converted ROS 2 bags of
the paper's datasets (SubT-MRS, GEODE) are on a Google Drive folder that now returns HTTP 404, so the demo runs
the node (LiDAR-only, `estimator: ICP`, SVN-ICP, 30 particles as in the paper) on a public KITTI raw drive
(the node has KITTI-specific code paths) and checks against the OXTS ground truth: 108/108 scans, ATE
0.074 m over 107 m, with plausible particle covariances.

## Repository

- `stein_msgs/` (messages), `svn-icp/` (package: `SVNICP.cpp`, `SVGDICP.cpp`, CUDA KNN, `OdometryPipeline.cpp`
  node, ESKF, configs for SubT-MRS and GEODE, launch files that also start RViz).
- Dependencies per README: CUDA, LibTorch (tested 2.5.0+CUDA 12.8), ROS 2 >= Humble, GTSAM, robin-map.
- No tests, no Dockerfile, no bundled data.

## Steps

1. Read README/CMakeLists/node. `CMakeLists.txt` sets `CMAKE_PREFIX_PATH` to `/home/haoming/Desktop/libtorch`;
   passing `-DTorch_DIR=/opt/libtorch/share/cmake/Torch` is enough (find_package checks `Torch_DIR` first).
2. Data: `gdown` and direct requests to the Drive folder `1K3ka9rXKfJ7QkcjnC6uD7CXbaAqxyFg7` return 404
   ("change the permission to Anyone with the link"). The original SubT-MRS/GEODE releases are ROS 1 bags of
   many GB. Chose KITTI raw `2011_09_26_drive_0001_sync` (0.46 GB, direct S3 link) + `2011_09_26_calib`.
3. Dockerfile on the locally available `nvidia/cuda:11.8.0-devel-ubuntu22.04`, ROS 2 Humble from apt,
   `ros-humble-gtsam` (includes gtsam_unstable), LibTorch 2.5.0+cu118 cxx11-ABI, `TORCH_CUDA_ARCH_LIST=8.6`.
   First build: `E: Unable to locate package libtsl-robin-map-dev` (only in Ubuntu >= 24.04) -> robin-map
   v1.3.0 from source. Second build: colcon compiled both packages (2.5 min; only warnings, incl. LibTorch's
   note that `TORCH_CUDA_ARCH_LIST` from env will become an error in future versions).
4. First run: `svnicp_lio_node: error while loading shared libraries: libodom.so` — upstream installs only the
   executable and its RPATH points into the deleted build dir. Fix in Dockerfile: copy `libsvnicp.so` and
   `libodom.so` into `install/svn-icp/lib` and add it to `LD_LIBRARY_PATH`.
5. Demo: `docker/kitti.yaml` (based on `geodeAlpha.yaml`: voxel 1 m, 20 points/map voxel, 30 particles,
   lr 1, min range 5 m, identity extrinsic, `estimator: ICP`, topic `/kitti/velo/pointcloud`).
   `docker/kitti_svnicp_demo.py` publishes each scan as PointCloud2 and waits for the matching
   `/svnicp/body_state` (lock-step, so nothing is dropped regardless of GPU speed), reads the pose and the
   covariance (SVN particle variance), and evaluates against OXTS poses converted to the Velodyne frame.
   20-scan test: PASS (ATE 0.074 m over 24.5 m). Full drive: PASS (below).
6. GPU checks during runs: only our process on the GPU, temperature 34-48 C, up to 5.6 GB memory.

## Result

Final run from the rebuilt image (no mounts other than data):

```
GPU 0: NVIDIA GeForce RTX 3090
[demo] svnicp subscribed: True; streaming 108 scans of 2011_09_26_drive_0001
[demo] scan    1: pts=121151 t=(   1.422,   0.016,  0.017) |gt dist|= 0.020 m  std xyz=(0.0356,0.0289,0.0243) m rpy=(0.028,0.019,0.082) deg [2.85 s]
[demo] scan   50: pts=121799 t=(  60.563,  -4.026,  0.621) |gt dist|= 0.227 m  std xyz=(0.0717,0.0355,0.0262) m rpy=(0.033,0.033,0.134) deg [1.40 s]
[demo] scan  107: pts= 98322 t=( 106.591, -10.590,  0.989) |gt dist|= 0.611 m  std xyz=(0.0494,0.0321,0.0247) m rpy=(0.043,0.043,0.146) deg [1.28 s]
[demo] scans with odometry: 108/108; ground-truth path length 106.9 m
[demo] ATE RMSE (SE3-aligned) = 0.074 m (0.07% of path); unaligned = 0.338 m; frame-to-frame RPE trans RMSE = 0.0517 m
[demo] mean SVN particle std: xyz = [0.0545, 0.0324, 0.0251] m, rpy = [0.043, 0.0364, 0.1171] deg
[demo] RESULT: PASS
[demo] mean SVN-ICP align time on GPU: 988.4 ms over 107 scans
```

The along-track (x) std is the largest, as expected for a mostly straight road; yaw std is the largest rotation
uncertainty. A previous run gave the same ATE (0.074 m) and RPE 0.051 m (particles are random, so values vary
slightly).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/LIS-TU-Berlin__SVN-ICP.git
cd LIS-TU-Berlin__SVN-ICP
bash docker/fetch_kitti.sh <data>        # KITTI raw 2011_09_26_drive_0001 + calib (~0.46 GB)
docker build --progress=plain -t osrr/lis-tu-berlin__svn-icp:demo .
docker run --rm --gpus all -e ROS_DOMAIN_ID=54 -v <data>:/data osrr/lis-tu-berlin__svn-icp:demo
# options: -e MAX_SCANS=20  -e CLASS_TYPE=SVGDICP  -e PARTICLES=10  -e DRIVE=<other raw drive>
```
Requires an NVIDIA GPU with sm_86 (change `TORCH_CUDA_ARCH_LIST`/`CMAKE_CUDA_ARCHITECTURES` for others) and a
driver supporting CUDA 11.8.

## Limitations / notes

- Not the paper's data: the authors' ROS 2 bags (SubT-MRS, GEODE) are no longer downloadable (Drive 404), so
  the paper's ATE/NEES tables were not reproduced; KITTI raw is used as a public substitute with OXTS ground
  truth. The LIO (`estimator: KF`) mode was not exercised (KITTI raw synced OXTS is only 10 Hz).
- GPU required: all tensors are allocated with `torch::kCUDA`; there is no CPU-only path.
- Runtime ~1 s per scan under `--cpus=3`: the container was CPU-saturated (~300%) while GPU utilization was
  mostly 10-45%, so the align time is dominated by CPU-side LibTorch dispatch/preprocessing under the
  3-core cap; not comparable with the paper's runtime figures.
- Image is 14.9 GB (CUDA devel image + LibTorch with bundled CUDA libraries + ROS).
- Upstream launch files also start RViz with a relative config path; the demo starts the node directly.
