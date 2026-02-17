from geometry_msgs.msg import Pose, PoseArray, Quaternion
from .pf_base import PFLocaliserBase
from .util import rotateQuaternion, getHeading

import math
import random
import numpy as np


class PFLocaliser(PFLocaliserBase):

    def __init__(self, logger, clock):
        super().__init__(logger, clock)

        # ----- Set motion model parameters (small changes only)
        self.ODOM_ROTATION_NOISE = 0.11
        self.ODOM_TRANSLATION_NOISE = 0.09
        self.ODOM_DRIFT_NOISE = 0.09

        # ----- Sensor model parameters
        self.NUMBER_PREDICTED_READINGS = 21

        # ----- Particle filter parameters
        self.NUM_PARTICLES = 500
        self.POSITION_NOISE = 0.48
        self.ORIENTATION_NOISE = math.pi / 6  # keep identical if desired
        self.RESAMPLE_NOISE_POSITION = 0.045
        self.RESAMPLE_NOISE_ORIENTATION = 0.03

        # ----- Kidnapped robot detection parameters
        self.KIDNAP_THRESHOLD = 1.5
        self.RANDOM_PARTICLE_RATIO = 0.06

    # -------------------------------------------------------
    # Initialisation
    # -------------------------------------------------------
    def initialise_particle_cloud(self, initialpose):
        cloud = PoseArray()

        x0 = initialpose.pose.pose.position.x
        y0 = initialpose.pose.pose.position.y
        yaw0 = getHeading(initialpose.pose.pose.orientation)

        for _ in range(self.NUM_PARTICLES):
            p = Pose()
            p.position.x = x0 + random.gauss(0.0, self.POSITION_NOISE)
            p.position.y = y0 + random.gauss(0.0, self.POSITION_NOISE)
            p.position.z = 0.0

            yaw = yaw0 + random.gauss(0.0, self.ORIENTATION_NOISE)
            p.orientation = rotateQuaternion(Quaternion(w=1.0), yaw)

            cloud.poses.append(p)

        return cloud

    # -------------------------------------------------------
    # Update step
    # -------------------------------------------------------
    def update_particle_cloud(self, scan):
        if scan is None:
            return
        if not self.particlecloud.poses:
            return

        poses = self.particlecloud.poses
        N = len(poses)

        weights = self._compute_weights(scan, poses)

        total_w = sum(weights)
        avg_w = total_w / N if N > 0 else 0.0

        weights = self._normalise_weights(weights)

        new_poses = self._systematic_resample(poses, weights)

        self._maybe_recover(new_poses, avg_w)

        self.particlecloud.poses = new_poses

    def _compute_weights(self, scan, poses):
        # separated for clarity / testing
        return [self.sensor_model.get_weight(scan, p) for p in poses]

    def _normalise_weights(self, weights):
        s = sum(weights)
        if s <= 0.0:
            # fallback to uniform if all weights are zero
            n = len(weights)
            return [1.0 / n] * n if n > 0 else []
        return [w / s for w in weights]

    def _systematic_resample(self, poses, weights):
        N = len(poses)
        if N == 0:
            return []

        # cumulative distribution
        cdf = []
        c = 0.0
        for w in weights:
            c += w
            cdf.append(c)
        cdf[-1] = 1.0  # guard against float rounding

        # systematic picks
        start = random.uniform(0.0, 1.0 / N)
        idx = 0

        new_set = []
        for j in range(N):
            u = start + j * (1.0 / N)
            while idx < N - 1 and u > cdf[idx]:
                idx += 1
            new_set.append(self._noisy_copy(poses[idx]))

        return new_set

    def _noisy_copy(self, src):
        p = Pose()

        p.position.x = src.position.x + random.gauss(0.0, self.RESAMPLE_NOISE_POSITION)
        p.position.y = src.position.y + random.gauss(0.0, self.RESAMPLE_NOISE_POSITION)
        p.position.z = 0.0

        # rotate quaternion by small yaw noise
        p.orientation = rotateQuaternion(
            Quaternion(
                x=src.orientation.x,
                y=src.orientation.y,
                z=src.orientation.z,
                w=src.orientation.w,
            ),
            random.gauss(0.0, self.RESAMPLE_NOISE_ORIENTATION),
        )

        return p

    def _maybe_recover(self, poses, avg_weight):
        if avg_weight >= self.KIDNAP_THRESHOLD:
            return

        N = len(poses)
        k = max(1, int(self.RANDOM_PARTICLE_RATIO * N))
        for _ in range(k):
            poses[random.randint(0, N - 1)] = self._generate_random_pose()

    # -------------------------------------------------------
    # Pose estimation
    # -------------------------------------------------------
    def estimate_pose(self):
        poses = self.particlecloud.poses
        N = len(poses)
        if N == 0:
            return Pose()

        xs = np.fromiter((p.position.x for p in poses), dtype=float)
        ys = np.fromiter((p.position.y for p in poses), dtype=float)

        mx = float(np.median(xs))
        my = float(np.median(ys))

        d = np.sqrt((xs - mx) ** 2 + (ys - my) ** 2)
        keep = np.argsort(d)[: max(1, N // 2)]

        cluster = [poses[i] for i in keep]
        return self._average_cluster_pose(cluster)

    def _average_cluster_pose(self, cluster):
        est = Pose()
        n = float(len(cluster))

        est.position.x = sum(p.position.x for p in cluster) / n
        est.position.y = sum(p.position.y for p in cluster) / n
        est.position.z = 0.0

        qx = sum(p.orientation.x for p in cluster) / n
        qy = sum(p.orientation.y for p in cluster) / n
        qz = sum(p.orientation.z for p in cluster) / n
        qw = sum(p.orientation.w for p in cluster) / n

        norm = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
        if norm > 0.0:
            est.orientation.x = qx / norm
            est.orientation.y = qy / norm
            est.orientation.z = qz / norm
            est.orientation.w = qw / norm
        else:
            est.orientation.w = 1.0

        return est

    # -------------------------------------------------------
    # Random pose generation
    # -------------------------------------------------------
    def _generate_random_pose(self):
        map_info = self.occupancy_map.info
        origin_x = map_info.origin.position.x
        origin_y = map_info.origin.position.y
        width = map_info.width
        height = map_info.height
        resolution = map_info.resolution
        map_data = self.occupancy_map.data

        for _ in range(100):
            gx = random.randint(0, width - 1)
            gy = random.randint(0, height - 1)
            idx = gy * width + gx

            if 0 <= idx < len(map_data) and map_data[idx] == 0:
                p = Pose()
                p.position.x = origin_x + (gx + 0.5) * resolution
                p.position.y = origin_y + (gy + 0.5) * resolution
                p.position.z = 0.0
                p.orientation = rotateQuaternion(
                    Quaternion(w=1.0),
                    random.uniform(-math.pi, math.pi),
                )
                return p

        # fallback
        p = Pose()
        p.position.x = origin_x + random.uniform(0.0, width * resolution)
        p.position.y = origin_y + random.uniform(0.0, height * resolution)
        p.position.z = 0.0
        p.orientation = rotateQuaternion(
            Quaternion(w=1.0),
            random.uniform(-math.pi, math.pi),
        )
        return p
