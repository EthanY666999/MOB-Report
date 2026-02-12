from geometry_msgs.msg import Pose, PoseArray, Quaternion
from .pf_base import PFLocaliserBase
from .util import rotateQuaternion, getHeading

import math
import random
import numpy as np


class PFLocaliser(PFLocaliserBase):
    def __init__(self, logger, clock):
        super().__init__(logger, clock)

        # ---------------- Motion model noise (proportional, used by base class)
        self.ODOM_ROTATION_NOISE = 0.10
        self.ODOM_TRANSLATION_NOISE = 0.10
        self.ODOM_DRIFT_NOISE = 0.10

        # ---------------- Sensor model
        self.NUMBER_PREDICTED_READINGS = 20

        # ---------------- Particle filter
        self.NUM_PARTICLES = 500

        # Initialisation noise (around given initial pose)
        self.POSITION_NOISE = 0.50            # meters
        self.ORIENTATION_NOISE = math.pi / 6  # rad

        # Resampling jitter (keep diversity)
        self.RESAMPLE_NOISE_POSITION = 0.03       # meters
        self.RESAMPLE_NOISE_ORIENTATION = 0.02    # rad

        # ---------------- Kidnapped robot / global recovery
        # Neff threshold as a fraction of N (lower => weights collapsed / mismatch)
        self.KIDNAP_NEFF_RATIO = 0.15          # e.g. Neff < 0.15N => suspicious
        self.KIDNAP_MAXW_THRESHOLD = 1e-6      # if max weight extremely small
        self.RANDOM_PARTICLE_RATIO = 0.05      # sprinkle random particles each update (also used on kidnap)
        self.KIDNAP_EXTRA_RANDOM_RATIO = 0.20  # extra injection when kidnapped

    # ------------------------------------------------------------
    # 1) INITIALISE
    def initialise_particle_cloud(self, initialpose):
        particle_cloud = PoseArray()

        init_x = initialpose.pose.pose.position.x
        init_y = initialpose.pose.pose.position.y
        init_q = initialpose.pose.pose.orientation  # IMPORTANT: use given quaternion

        for _ in range(self.NUM_PARTICLES):
            p = Pose()
            p.position.x = init_x + random.gauss(0.0, self.POSITION_NOISE)
            p.position.y = init_y + random.gauss(0.0, self.POSITION_NOISE)
            p.position.z = 0.0

            # Add orientation noise around the initial quaternion
            dtheta = random.gauss(0.0, self.ORIENTATION_NOISE)
            p.orientation = rotateQuaternion(init_q, dtheta)

            particle_cloud.poses.append(p)

        return particle_cloud

    # ------------------------------------------------------------
    # 2) UPDATE PARTICLES (sensor update + resample)
    def update_particle_cloud(self, scan):
        if scan is None:
            return
        if self.particlecloud is None or len(self.particlecloud.poses) == 0:
            return

        poses = self.particlecloud.poses
        N = len(poses)

        # ---- Step A: compute raw weights
        raw_w = np.empty(N, dtype=np.float64)
        for i, p in enumerate(poses):
            raw_w[i] = float(self.sensor_model.get_weight(scan, p))

        total = float(raw_w.sum())

        # If total weight is zero => completely lost / invalid (uniform)
        if total <= 0.0 or not np.isfinite(total):
            w = np.full(N, 1.0 / N, dtype=np.float64)
        else:
            w = raw_w / total

        # ---- Step B: kidnapped detection using scale-free metrics
        # Neff = 1 / sum(w^2) in [1, N]
        neff = 1.0 / float(np.sum(np.square(w)))
        maxw = float(np.max(w))

        kidnapped = (neff < self.KIDNAP_NEFF_RATIO * N) or (maxw < self.KIDNAP_MAXW_THRESHOLD)

        # ---- Step C: systematic resampling (low-variance)
        # Build cumulative
        cdf = np.cumsum(w)
        cdf[-1] = 1.0  # guard float error

        step = 1.0 / N
        r0 = random.uniform(0.0, step)
        idx = 0

        new_poses = []
        for j in range(N):
            u = r0 + j * step
            while idx < N - 1 and u > cdf[idx]:
                idx += 1

            src = poses[idx]
            p = Pose()
            p.position.x = src.position.x + random.gauss(0.0, self.RESAMPLE_NOISE_POSITION)
            p.position.y = src.position.y + random.gauss(0.0, self.RESAMPLE_NOISE_POSITION)
            p.position.z = 0.0

            dtheta = random.gauss(0.0, self.RESAMPLE_NOISE_ORIENTATION)
            p.orientation = rotateQuaternion(src.orientation, dtheta)

            new_poses.append(p)

        # ---- Step D: sprinkle random particles (always) + extra on kidnapped
        base_rand = max(1, int(self.RANDOM_PARTICLE_RATIO * N))
        extra_rand = max(1, int(self.KIDNAP_EXTRA_RANDOM_RATIO * N)) if kidnapped else 0
        inject = base_rand + extra_rand

        for _ in range(inject):
            k = random.randint(0, N - 1)
            new_poses[k] = self._generate_random_pose()

        self.particlecloud.poses = new_poses

    # ------------------------------------------------------------
    # 3) ESTIMATE POSE (robust mean using a cluster)
    def estimate_pose(self):
        poses = self.particlecloud.poses
        N = len(poses)
        if N == 0:
            return Pose()

        xs = np.array([p.position.x for p in poses], dtype=np.float64)
        ys = np.array([p.position.y for p in poses], dtype=np.float64)

        # Use median as a robust centre
        mx = float(np.median(xs))
        my = float(np.median(ys))

        d = np.sqrt((xs - mx) ** 2 + (ys - my) ** 2)
        order = np.argsort(d)

        # Keep closest half (robust cluster)
        keep = max(1, N // 2)
        sel = order[:keep]

        est = Pose()
        est.position.x = float(xs[sel].mean())
        est.position.y = float(ys[sel].mean())
        est.position.z = 0.0

        # Quaternion component average + normalise (per notes idea: avoid angle wrap)
        qx = float(np.mean([poses[i].orientation.x for i in sel]))
        qy = float(np.mean([poses[i].orientation.y for i in sel]))
        qz = float(np.mean([poses[i].orientation.z for i in sel]))
        qw = float(np.mean([poses[i].orientation.w for i in sel]))

        norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if norm > 1e-12:
            est.orientation.x = qx / norm
            est.orientation.y = qy / norm
            est.orientation.z = qz / norm
            est.orientation.w = qw / norm
        else:
            est.orientation.w = 1.0

        return est

    # ------------------------------------------------------------
    # helper: random pose in free space
    def _generate_random_pose(self):
        pose = Pose()
        pose.position.z = 0.0

        # If no map yet, fallback to small random around origin
        if self.occupancy_map is None or self.occupancy_map.info is None:
            pose.position.x = random.uniform(-1.0, 1.0)
            pose.position.y = random.uniform(-1.0, 1.0)
            pose.orientation = rotateQuaternion(Quaternion(w=1.0), random.uniform(-math.pi, math.pi))
            return pose

        info = self.occupancy_map.info
        origin_x = info.origin.position.x
        origin_y = info.origin.position.y
        width = int(info.width)
        height = int(info.height)
        res = float(info.resolution)
        data = self.occupancy_map.data

        # Try random free cells
        for _ in range(200):
            gx = random.randint(0, width - 1)
            gy = random.randint(0, height - 1)
            idx = gy * width + gx
            if 0 <= idx < len(data) and data[idx] == 0:
                pose.position.x = origin_x + (gx + 0.5) * res
                pose.position.y = origin_y + (gy + 0.5) * res
                pose.orientation = rotateQuaternion(Quaternion(w=1.0), random.uniform(-math.pi, math.pi))
                return pose

        # Fallback: uniform over map bounds (may land in obstacle occasionally)
        pose.position.x = origin_x + random.uniform(0.0, width * res)
        pose.position.y = origin_y + random.uniform(0.0, height * res)
        pose.orientation = rotateQuaternion(Quaternion(w=1.0), random.uniform(-math.pi, math.pi))
        return pose
