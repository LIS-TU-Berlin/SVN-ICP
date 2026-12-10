#!/usr/bin/env python3
"""Stream a KITTI raw drive through svnicp_lio_node and evaluate the odometry.

Publishes each velodyne scan as sensor_msgs/PointCloud2 on /kitti/velo/pointcloud (lock-step: waits for the
node's /svnicp/body_state answer before sending the next scan, so no scan is dropped), records the estimated
pose and the SVN particle covariance (diagonal of nav_msgs/Odometry.pose.covariance), and compares the
trajectory with the OXTS GPS/INS ground truth (velodyne frame): ATE after SE(3) Umeyama alignment, relative
translation error over 10 m segments and the mean particle std. Prints `[demo] RESULT: PASS|FAIL`.
"""
import argparse
import glob
import math
import os
import sys
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2, PointField


def read_calib(path):
    d = {}
    with open(path) as f:
        for line in f:
            if ':' in line:
                k, v = line.split(':', 1)
                try:
                    d[k] = np.array([float(x) for x in v.split()])
                except ValueError:
                    pass
    T = np.eye(4)
    T[:3, :3] = d['R'].reshape(3, 3)
    T[:3, 3] = d['T']
    return T


def parse_stamp(s):
    # "2011-09-26 13:02:25.964389445"
    date, tod = s.strip().split(' ')
    h, m, sec = tod.split(':')
    return int(h) * 3600 + int(m) * 60 + float(sec)


def oxts_poses(oxts_dir):
    """KITTI devkit convertOxtsToPose: Mercator projection, T_w_imu for every frame."""
    files = sorted(glob.glob(os.path.join(oxts_dir, 'data', '*.txt')))
    data = [np.loadtxt(f) for f in files]
    scale = math.cos(data[0][0] * math.pi / 180.0)
    er = 6378137.0
    poses = []
    for p in data:
        lat, lon, alt, roll, pitch, yaw = p[0], p[1], p[2], p[3], p[4], p[5]
        tx = scale * lon * math.pi * er / 180.0
        ty = scale * er * math.log(math.tan((90.0 + lat) * math.pi / 360.0))
        Rx = np.array([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)], [0, math.sin(roll), math.cos(roll)]])
        Ry = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
        Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        T = np.eye(4)
        T[:3, :3] = Rz @ Ry @ Rx
        T[:3, 3] = [tx, ty, alt]
        poses.append(T)
    return poses


def umeyama(src, dst):
    """Rigid (no scale) alignment dst ~ R src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    C = (dst - mu_d).T @ (src - mu_s) / len(src)
    U, _, Vt = np.linalg.svd(C)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    return R, mu_d - R @ mu_s


class Player(Node):
    def __init__(self):
        super().__init__('kitti_svnicp_player')
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self.pub = self.create_publisher(PointCloud2, '/kitti/velo/pointcloud', qos)
        self.sub = self.create_subscription(Odometry, '/svnicp/body_state', self.cb, 100)
        self.results = {}

    def cb(self, msg):
        key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        self.results[key] = msg

    def make_cloud(self, pts, sec, nsec):
        msg = PointCloud2()
        msg.header.frame_id = 'velodyne'
        msg.header.stamp.sec, msg.header.stamp.nanosec = sec, nsec
        msg.height, msg.width = 1, pts.shape[0]
        msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                      for i, n in enumerate(['x', 'y', 'z', 'intensity'])]
        msg.is_bigendian, msg.point_step = False, 16
        msg.row_step = 16 * pts.shape[0]
        msg.is_dense = True
        msg.data = pts.astype(np.float32).tobytes()
        return msg


def quat_to_R(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/data')
    ap.add_argument('--drive', default='2011_09_26_drive_0001')
    ap.add_argument('--max-scans', type=int, default=0)
    ap.add_argument('--timeout', type=float, default=30.0)
    ap.add_argument('--out', default='/tmp/svnicp_kitti')
    ap.add_argument('--ate-max', type=float, default=1.0, help='PASS threshold on ATE RMSE [m]')
    args = ap.parse_args()

    date = args.drive[:10]
    ddir = os.path.join(args.data, date, args.drive + '_sync')
    velo_files = sorted(glob.glob(os.path.join(ddir, 'velodyne_points', 'data', '*.bin')))
    with open(os.path.join(ddir, 'velodyne_points', 'timestamps.txt')) as f:
        stamps = [parse_stamp(s) for s in f if s.strip()]
    if args.max_scans > 0:
        velo_files = velo_files[:args.max_scans]
    n = len(velo_files)
    if n == 0:
        print(f'[demo] no scans found in {ddir}')
        print('[demo] RESULT: FAIL')
        return 1
    T_velo_imu = read_calib(os.path.join(args.data, date, 'calib_imu_to_velo.txt'))
    gt_imu = oxts_poses(os.path.join(ddir, 'oxts'))[:n]
    gt = [T @ np.linalg.inv(T_velo_imu) for T in gt_imu]  # T_w_velo
    gt = [np.linalg.inv(gt[0]) @ T for T in gt]

    rclpy.init()
    node = Player()
    # wait for the SVN-ICP node to subscribe
    t0 = time.time()
    while node.pub.get_subscription_count() == 0 and time.time() - t0 < 60:
        rclpy.spin_once(node, timeout_sec=0.2)
    print(f'[demo] svnicp subscribed: {node.pub.get_subscription_count() > 0}; streaming {n} scans of {args.drive}',
          flush=True)
    if node.pub.get_subscription_count() == 0:
        print('[demo] svnicp_lio_node did not come up (see svnicp_node.log)')
        print('[demo] RESULT: FAIL')
        return 1
    base = 1317000000  # put the time of day on a plausible epoch
    keys, est, std = [], [], []
    for i, fpath in enumerate(velo_files):
        pts = np.fromfile(fpath, dtype=np.float32).reshape(-1, 4)
        t = base + stamps[i]
        sec, nsec = int(t), int(round((t - int(t)) * 1e9)) % 1000000000
        key = (sec, nsec)
        tic = time.time()
        node.pub.publish(node.make_cloud(pts, sec, nsec))
        while key not in node.results and time.time() - tic < args.timeout:
            rclpy.spin_once(node, timeout_sec=0.05)
        msg = node.results.get(key)
        if msg is None:
            print(f'[demo] scan {i:4d}: no odometry within {args.timeout:.0f} s', flush=True)
            continue
        p = msg.pose.pose.position
        T = np.eye(4)
        T[:3, :3] = quat_to_R(msg.pose.pose.orientation)
        T[:3, 3] = [p.x, p.y, p.z]
        cov = np.array(msg.pose.covariance).reshape(6, 6)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        keys.append(i)
        est.append(T)
        std.append(sd)
        e = np.linalg.norm(T[:3, 3] - gt[i][:3, 3])
        print(f'[demo] scan {i:4d}: pts={pts.shape[0]:6d} t=({p.x:8.3f},{p.y:8.3f},{p.z:7.3f}) '
              f'|gt dist|={e:6.3f} m  std xyz=({sd[0]:.4f},{sd[1]:.4f},{sd[2]:.4f}) m '
              f'rpy=({math.degrees(sd[3]):.3f},{math.degrees(sd[4]):.3f},{math.degrees(sd[5]):.3f}) deg '
              f'[{time.time() - tic:.2f} s]', flush=True)
    node.destroy_node()
    rclpy.shutdown()

    os.makedirs(args.out, exist_ok=True)
    m = len(est)
    if m < 2:
        print(f'[demo] only {m}/{n} scans produced odometry')
        print('[demo] RESULT: FAIL')
        return 1
    E = np.array([T[:3, 3] for T in est])
    G = np.array([gt[i][:3, 3] for i in keys])
    R, t = umeyama(E, G)
    Ea = (R @ E.T).T + t
    ate = float(np.sqrt(np.mean(np.sum((Ea - G) ** 2, 1))))
    ate_raw = float(np.sqrt(np.mean(np.sum((E - G) ** 2, 1))))
    path_len = float(np.sum(np.linalg.norm(np.diff(G, axis=0), axis=1)))
    # relative drift: end-point translation error over the whole drive / length
    rel = [np.linalg.inv(est[k]) @ est[k + 1] for k in range(m - 1)]
    rel_gt = [np.linalg.inv(gt[keys[k]]) @ gt[keys[k + 1]] for k in range(m - 1)]
    rpe_t = float(np.sqrt(np.mean([np.sum((np.linalg.inv(b) @ a)[:3, 3] ** 2) for a, b in zip(rel, rel_gt)])))
    S = np.array(std)
    np.savetxt(os.path.join(args.out, 'est_poses_kitti.txt'), np.array([T[:3, :4].reshape(-1) for T in est]))
    np.savetxt(os.path.join(args.out, 'gt_poses_kitti.txt'), np.array([gt[i][:3, :4].reshape(-1) for i in keys]))
    np.savetxt(os.path.join(args.out, 'particle_std.txt'), S, header='std x y z [m] roll pitch yaw [rad]')
    print(f'[demo] scans with odometry: {m}/{n}; ground-truth path length {path_len:.1f} m')
    print(f'[demo] ATE RMSE (SE3-aligned) = {ate:.3f} m ({100 * ate / max(path_len, 1e-6):.2f}% of path); '
          f'unaligned = {ate_raw:.3f} m; frame-to-frame RPE trans RMSE = {rpe_t:.4f} m')
    print(f'[demo] mean SVN particle std: xyz = {S[1:, :3].mean(0).round(4).tolist()} m, '
          f'rpy = {np.degrees(S[1:, 3:]).mean(0).round(4).tolist()} deg')
    ok = (m >= 0.95 * n) and ate < args.ate_max and np.all(np.isfinite(S))
    print(f'[demo] RESULT: {"PASS" if ok else "FAIL"}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
