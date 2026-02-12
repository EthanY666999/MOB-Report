from geometry_msgs.msg import Pose, PoseArray, Quaternion, Point
from . pf_base import PFLocaliserBase

from . util import rotateQuaternion, getHeading

import math
import random
import numpy as np


class PFLocaliser(PFLocaliserBase):
       
    def __init__(self, logger, clock):
        # ----- Call the superclass constructor
        super().__init__(logger, clock)
        
        # ----- Set motion model parameters
        # These are multiplied by the actual odometry delta in predict_from_odometry(),
        # so they represent proportional noise. E.g. 0.1 = 10% of the measured change.
        self.ODOM_ROTATION_NOISE = 0.1        # Odometry model rotation noise
        self.ODOM_TRANSLATION_NOISE = 0.1     # Odometry model x axis (forward) noise
        self.ODOM_DRIFT_NOISE = 0.1           # Odometry model y axis (side-to-side) noise

        # ----- Sensor model parameters
        self.NUMBER_PREDICTED_READINGS = 20   # Number of readings to predict

        # ----- Particle filter parameters
        self.NUM_PARTICLES = 500              # Number of particles
        self.POSITION_NOISE = 0.5             # Std dev of position noise for initialisation (m)
        self.ORIENTATION_NOISE = math.pi / 6  # Std dev of orientation noise for initialisation (rad)
        self.RESAMPLE_NOISE_POSITION = 0.05   # Noise added to resampled particles (m)
        self.RESAMPLE_NOISE_ORIENTATION = 0.03  # Noise added to resampled particles (rad)

        # ----- Kidnapped robot detection parameters
        self.KIDNAP_THRESHOLD = 1.5           # If avg weight drops below this, suspect kidnapping
        self.RANDOM_PARTICLE_RATIO = 0.05     # Fraction of particles to randomise each step
        
    def initialise_particle_cloud(self, initialpose):
        """
        Set particle cloud to initialpose plus noise.

        Called whenever an initialpose message is received (to change the
        starting location of the robot), or a new occupancy_map is received.
        
        :Args:
            | initialpose: the initial pose estimate
        :Return:
            | (geometry_msgs.msg.PoseArray) poses of the particles
        """
        particle_cloud = PoseArray()
        
        # Extract initial pose position and orientation
        init_x = initialpose.pose.pose.position.x
        init_y = initialpose.pose.pose.position.y
        init_heading = getHeading(initialpose.pose.pose.orientation)
        
        for _ in range(self.NUM_PARTICLES):
            pose = Pose()
            # Add Gaussian noise to position
            pose.position.x = init_x + random.gauss(0, self.POSITION_NOISE)
            pose.position.y = init_y + random.gauss(0, self.POSITION_NOISE)
            pose.position.z = 0.0
            
            # Add Gaussian noise to orientation via rotateQuaternion
            pose.orientation = rotateQuaternion(
                Quaternion(w=1.0),
                init_heading + random.gauss(0, self.ORIENTATION_NOISE)
            )
            
            particle_cloud.poses.append(pose)
        
        return particle_cloud
    
    def update_particle_cloud(self, scan):
        """
        This should use the supplied laser scan to update the current
        particle cloud. i.e. self.particlecloud should be updated.
        
        :Args:
            | scan (sensor_msgs.msg.LaserScan): laser scan to use for update
        """
        # Guard: scan may be None if odometry arrives before the first laser scan
        if scan is None:
            return
        
        N = len(self.particlecloud.poses)
        if N == 0:
            return
        
        # ----- Step 1: Calculate weights for all particles
        weights = []
        for p in self.particlecloud.poses:
            w = self.sensor_model.get_weight(scan, p)
            weights.append(w)
        
        # ----- Step 2: Kidnapped robot detection
        # Record average weight before normalisation for kidnap detection
        total_weight = sum(weights)
        avg_weight = total_weight / N
        
        # ----- Step 3: Normalise weights for resampling
        if total_weight > 0:
            weights = [w / total_weight for w in weights]
        else:
            # Uniform weights if all zero (all particles in invalid locations)
            weights = [1.0 / N] * N
        
        # ----- Step 4: Systematic resampling (low-variance resampling)
        new_poses = []
        cumulative_weights = []
        cumsum = 0.0
        for w in weights:
            cumsum += w
            cumulative_weights.append(cumsum)
        # Ensure last element is exactly 1.0 to prevent floating-point overflow
        cumulative_weights[-1] = 1.0
        
        # Low-variance resampling: single random offset, equally-spaced picks
        r = random.uniform(0, 1.0 / N)
        idx = 0
        for j in range(N):
            u = r + j * (1.0 / N)
            while idx < N - 1 and u > cumulative_weights[idx]:
                idx += 1
            # Copy the selected particle and add noise to maintain diversity
            p = Pose()
            source = self.particlecloud.poses[idx]
            p.position.x = source.position.x + random.gauss(0, self.RESAMPLE_NOISE_POSITION)
            p.position.y = source.position.y + random.gauss(0, self.RESAMPLE_NOISE_POSITION)
            p.position.z = 0.0
            p.orientation = rotateQuaternion(
                Quaternion(
                    x=source.orientation.x,
                    y=source.orientation.y,
                    z=source.orientation.z,
                    w=source.orientation.w
                ),
                random.gauss(0, self.RESAMPLE_NOISE_ORIENTATION)
            )
            new_poses.append(p)
        
        # ----- Step 5: Handle kidnapped robot
        # If average weight is very low, inject random particles across the map
        if avg_weight < self.KIDNAP_THRESHOLD:
            num_random = max(1, int(self.RANDOM_PARTICLE_RATIO * N))
            for _ in range(num_random):
                rand_idx = random.randint(0, N - 1)
                new_poses[rand_idx] = self._generate_random_pose()
        
        # ----- Update particle cloud
        self.particlecloud.poses = new_poses

    def estimate_pose(self):
        """
        This should calculate and return an updated robot pose estimate based
        on the particle cloud (self.particlecloud).
        
        Uses median-based clustering: take the spatial median, discard the
        furthest 50% of particles (outliers), then average positions and
        quaternion components of the remaining cluster.

        :Return:
            | (geometry_msgs.msg.Pose) robot's estimated pose.
        """
        poses = self.particlecloud.poses
        N = len(poses)
        
        if N == 0:
            return Pose()
        
        # Compute median position to identify the main cluster
        xs = [p.position.x for p in poses]
        ys = [p.position.y for p in poses]
        
        median_x = float(np.median(xs))
        median_y = float(np.median(ys))
        
        # Compute distances from median
        distances = []
        for p in poses:
            d = math.sqrt((p.position.x - median_x)**2 + (p.position.y - median_y)**2)
            distances.append(d)
        
        # Keep only the closest half of particles (remove outliers)
        paired = list(zip(distances, poses))
        paired.sort(key=lambda x: x[0])
        keep_count = max(1, N // 2)
        cluster_poses = [p for _, p in paired[:keep_count]]
        
        count = float(len(cluster_poses))
        
        # Average position of the cluster
        est_pose = Pose()
        est_pose.position.x = sum(p.position.x for p in cluster_poses) / count
        est_pose.position.y = sum(p.position.y for p in cluster_poses) / count
        est_pose.position.z = 0.0
        
        # Average orientation using quaternion component averaging
        # This avoids the angle-wraparound problem described in the notes.
        avg_qx = sum(p.orientation.x for p in cluster_poses) / count
        avg_qy = sum(p.orientation.y for p in cluster_poses) / count
        avg_qz = sum(p.orientation.z for p in cluster_poses) / count
        avg_qw = sum(p.orientation.w for p in cluster_poses) / count
        
        # Normalise the averaged quaternion
        norm = math.sqrt(avg_qx**2 + avg_qy**2 + avg_qz**2 + avg_qw**2)
        if norm > 0:
            est_pose.orientation.x = avg_qx / norm
            est_pose.orientation.y = avg_qy / norm
            est_pose.orientation.z = avg_qz / norm
            est_pose.orientation.w = avg_qw / norm
        else:
            est_pose.orientation.w = 1.0
        
        return est_pose

    def _generate_random_pose(self):
        """
        Generate a random pose within free space of the map.
        Used for kidnapped robot recovery.
        
        :Return:
            | (geometry_msgs.msg.Pose) a random pose in free map space
        """
        map_info = self.occupancy_map.info
        origin_x = map_info.origin.position.x
        origin_y = map_info.origin.position.y
        width = map_info.width
        height = map_info.height
        resolution = map_info.resolution
        map_data = self.occupancy_map.data
        
        # Try to find a free cell (occupancy value == 0 means free)
        for _ in range(100):
            # Random grid cell
            gx = random.randint(0, width - 1)
            gy = random.randint(0, height - 1)
            cell_index = gy * width + gx
            
            if 0 <= cell_index < len(map_data) and map_data[cell_index] == 0:
                pose = Pose()
                pose.position.x = origin_x + (gx + 0.5) * resolution
                pose.position.y = origin_y + (gy + 0.5) * resolution
                pose.position.z = 0.0
                pose.orientation = rotateQuaternion(
                    Quaternion(w=1.0),
                    random.uniform(-math.pi, math.pi)
                )
                return pose
        
        # Fallback: random position across the whole map if no free cell found
        pose = Pose()
        pose.position.x = origin_x + random.uniform(0, width * resolution)
        pose.position.y = origin_y + random.uniform(0, height * resolution)
        pose.position.z = 0.0
        pose.orientation = rotateQuaternion(
            Quaternion(w=1.0),
            random.uniform(-math.pi, math.pi)
        )
        return pose
