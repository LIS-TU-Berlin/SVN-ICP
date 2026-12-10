# SVN-ICP (RA-L 2025): Stein Variational Newton ICP LiDAR odometry with uncertainty, ROS 2 Humble + LibTorch/CUDA.
#
# The Stein ICP core is written against libtorch with torch::kCUDA hard-coded, plus a custom CUDA KNN
# kernel (pytorch3d), so an NVIDIA GPU is REQUIRED at run time (there is no CPU path).
#
# Build:   docker build --progress=plain -t osrr/lis-tu-berlin__svn-icp:demo .
#
# Demo (GPU, headless): stream a KITTI raw drive (velodyne + OXTS ground truth) through svnicp_lio_node,
# record the odometry + per-scan SVN particle covariance, and evaluate against OXTS:
#          bash docker/fetch_kitti.sh <data>         # ~0.45 GB: 2011_09_26_drive_0001 (108 scans) + calib
#          docker run --rm --gpus all --cpus=3 --name osrr_svnicp -e ROS_DOMAIN_ID=54 \
#              -v <data>:/data osrr/lis-tu-berlin__svn-icp:demo
#          (prints per-scan pose/std lines and "[demo] RESULT: PASS|FAIL"; options via env:
#           DRIVE=2011_09_26_drive_0001 MAX_SCANS=0 CLASS_TYPE=SVNICP|SVGDICP)
#
# Paper datasets (SubT-MRS / GEODE ROS 2 bags, if you have them):
#          docker run --rm -it --gpus all -v <bags>:/bags osrr/lis-tu-berlin__svn-icp:demo bash
#          ros2 launch svn-icp subt-mrs.launch.py &  ros2 bag play /bags/<bag>
#          (rviz2 is started by the upstream launch files; needs X11, otherwise ignore its error)

FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8

# ROS 2 Humble (apt) + build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends curl gnupg2 lsb-release ca-certificates unzip \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu jammy main" \
         > /etc/apt/sources.list.d/ros2.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-ros-base ros-humble-pcl-conversions ros-humble-pcl-msgs ros-humble-tf2-ros \
        ros-humble-grid-map-msgs ros-humble-rosidl-default-generators ros-humble-rmw-fastrtps-cpp \
        ros-humble-gtsam ros-humble-ros2bag ros-humble-rosbag2-storage-default-plugins \
        python3-colcon-common-extensions python3-numpy python3-dev \
        build-essential cmake git libpcl-dev libtbb-dev libboost-all-dev libeigen3-dev \
    && rm -rf /var/lib/apt/lists/*

# robin-map (header-only; not packaged for Ubuntu 22.04)
RUN git clone --depth 1 -b v1.3.0 https://github.com/Tessil/robin-map.git /tmp/robin-map \
    && cmake -S /tmp/robin-map -B /tmp/robin-map/build && cmake --install /tmp/robin-map/build && rm -rf /tmp/robin-map

# LibTorch 2.5.0 + CUDA 11.8 (cxx11 ABI, as required by ROS 2); README: tested with LibTorch 2.5.0
RUN curl -sSL -o /tmp/libtorch.zip \
        "https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.5.0%2Bcu118.zip" \
    && unzip -q /tmp/libtorch.zip -d /opt && rm /tmp/libtorch.zip

ENV TORCH_CUDA_ARCH_LIST="8.6" \
    LD_LIBRARY_PATH=/opt/libtorch/lib:/opt/ros/humble/lib:${LD_LIBRARY_PATH} \
    FASTRTPS_DEFAULT_PROFILES_FILE=/ws/src/SVN-ICP/docker/fastdds.xml \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp

COPY . /ws/src/SVN-ICP
WORKDIR /ws

# Upstream CMakeLists hard-codes CMAKE_PREFIX_PATH to the author's libtorch; Torch_DIR overrides it.
RUN . /opt/ros/humble/setup.sh \
    && MAKEFLAGS=-j3 colcon build --executor sequential --cmake-args -DCMAKE_BUILD_TYPE=Release \
         -DTorch_DIR=/opt/libtorch/share/cmake/Torch -DCMAKE_CUDA_ARCHITECTURES=86 \
    && cp build/svn-icp/libsvnicp.so build/svn-icp/libodom.so install/svn-icp/lib/ \
    && rm -rf build log
# upstream CMakeLists installs only the executable, not its shared libraries libsvnicp/libodom
ENV LD_LIBRARY_PATH=/ws/install/svn-icp/lib:${LD_LIBRARY_PATH}

RUN chmod +x /ws/src/SVN-ICP/docker/*.sh
ENTRYPOINT ["/ws/src/SVN-ICP/docker/entrypoint.sh"]
CMD ["/ws/src/SVN-ICP/docker/run_demo.sh"]
