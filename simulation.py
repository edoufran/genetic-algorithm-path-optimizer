"""
2D vehicle movement simulation module.

The simulation terrain is a 500x500 unit square.
The vehicle starts at (50, 50) and must reach the target at (450, 450).
Circular obstacles are placed on the terrain to make the task harder.

Each individual (chromosome) in the genetic algorithm is a sequence of
angle deltas. At each step, the vehicle turns by that delta and then moves
forward by a fixed step length. The fitness rewards proximity to the target
and penalizes collisions and excessive path length.
"""

import numpy as np
from typing import List, Tuple, Optional


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
Point = Tuple[float, float]
Obstacle = Tuple[float, float, float]  # (center_x, center_y, radius)


class Simulation:
    """
    2D simulation of a vehicle navigating around obstacles.

    The vehicle moves step by step according to directional angles encoded
    in the genes of a genetic algorithm individual. The fitness function
    evaluates the quality of the produced trajectory.

    Attributes:
        start_pos (Point): Starting coordinates (x, y).
        target_pos (Point): Target coordinates (x, y).
        obstacles (List[Obstacle]): List of circular obstacles (x, y, radius).
        TERRAIN_WIDTH (float): Width of the simulation terrain.
        TERRAIN_HEIGHT (float): Height of the simulation terrain.
        STEP_LENGTH (float): Distance covered per step.
        initial_angle (float): Initial heading of the vehicle (in radians).
    """

    # Fixed terrain dimensions
    TERRAIN_WIDTH: float  = 500.0
    TERRAIN_HEIGHT: float = 500.0

    # Movement parameters
    STEP_LENGTH: float    = 8.0           # Units per step
    MAX_ANGLE_DELTA: float = np.pi / 4    # Max angular change per gene (±45°)

    # Fitness penalty coefficients
    COLLISION_PENALTY: float     = 500.0  # Penalty per point in collision
    OUT_OF_BOUNDS_PENALTY: float = 300.0  # Penalty per point out of bounds
    LENGTH_PENALTY: float        = 0.5    # Penalty per excess length unit

    def __init__(
        self,
        start_pos: Optional[Point] = None,
        target_pos: Optional[Point] = None,
        obstacles: Optional[List[Obstacle]] = None,
    ) -> None:
        """
        Initializes the simulation with positions and obstacles.

        Args:
            start_pos: Start coordinates (x, y). Defaults to (50, 50).
            target_pos: Target coordinates (x, y). Defaults to (450, 450).
            obstacles: List of circular obstacles. If None, no obstacles.
        """
        # Start and target positions
        self.start_pos: Point  = start_pos  if start_pos  else (50.0, 50.0)
        self.target_pos: Point = target_pos if target_pos else (450.0, 450.0)

        # List of circular obstacles
        self.obstacles: List[Obstacle] = obstacles if obstacles is not None else []

        # Reference straight-line distance from start to target (used for normalization)
        self._ref_distance: float = self._distance(self.start_pos, self.target_pos)

        # Initial heading: point toward the target to help early convergence
        dx = self.target_pos[0] - self.start_pos[0]
        dy = self.target_pos[1] - self.start_pos[1]
        self.initial_angle: float = np.arctan2(dy, dx)

    # ------------------------------------------------------------------
    # Trajectory simulation
    # ------------------------------------------------------------------

    def simulate_trajectory(self, genes: np.ndarray) -> List[Point]:
        """
        Simulates the vehicle's movement according to a gene sequence.

        Each gene is an angle delta (directional change in radians) applied
        to the current heading. The vehicle then advances by a fixed step
        in the updated direction.

        Args:
            genes: 1D array of angle deltas (one per movement step).

        Returns:
            List of (x, y) points forming the vehicle's trajectory,
            including the starting point.
        """
        # Initialize position and heading
        x, y = self.start_pos
        current_angle = self.initial_angle

        # Trajectory starts at the departure point
        trajectory: List[Point] = [(x, y)]

        for angle_delta in genes:
            # Clip the angle delta to keep movement realistic
            clipped_delta = np.clip(angle_delta, -self.MAX_ANGLE_DELTA, self.MAX_ANGLE_DELTA)

            # Update heading
            current_angle += clipped_delta

            # Compute next position
            new_x = x + self.STEP_LENGTH * np.cos(current_angle)
            new_y = y + self.STEP_LENGTH * np.sin(current_angle)

            # Update current position
            x, y = new_x, new_y

            # Append new point to trajectory
            trajectory.append((x, y))

            # Early stop if the vehicle is close enough to the target
            if self._distance((x, y), self.target_pos) < self.STEP_LENGTH:
                trajectory.append(self.target_pos)
                break

        return trajectory

    # ------------------------------------------------------------------
    # Fitness calculation
    # ------------------------------------------------------------------

    def compute_fitness(self, trajectory: List[Point]) -> float:
        """
        Evaluates the quality (fitness) of a trajectory.

        The fitness is computed from several criteria:
            1. Final distance to the target (main criterion, to minimize).
            2. Penalties for collisions with obstacles.
            3. Penalty for going out of terrain bounds.
            4. Light penalty on total path length.

        A higher fitness indicates a better trajectory.

        Args:
            trajectory: List of (x, y) points forming the trajectory.

        Returns:
            Fitness score (float). Always non-negative.
        """
        if len(trajectory) < 2:
            return 0.0

        # --- 1. Final distance to target ---
        last_point = trajectory[-1]
        final_dist = self._distance(last_point, self.target_pos)

        # Distance score: inversely proportional to distance, normalized by reference
        distance_score = max(0.0, self._ref_distance - final_dist)

        # Large bonus if the target is reached
        if final_dist < self.STEP_LENGTH * 2:
            distance_score += self._ref_distance * 2

        # --- 2. Penalties for collisions and out-of-bounds ---
        total_penalty = 0.0
        for point in trajectory:
            if self.check_collision(point):
                total_penalty += self.COLLISION_PENALTY
            if self._out_of_bounds(point):
                total_penalty += self.OUT_OF_BOUNDS_PENALTY

        # --- 3. Path length penalty ---
        path_len = self._path_length(trajectory)
        # Only penalize lengths exceeding the straight-line reference distance
        excess_length = max(0.0, path_len - self._ref_distance)
        length_penalty = self.LENGTH_PENALTY * excess_length

        # --- Final score ---
        fitness = distance_score - total_penalty - length_penalty
        return float(fitness)

    # ------------------------------------------------------------------
    # Collision detection
    # ------------------------------------------------------------------

    def check_collision(self, point: Point) -> bool:
        """
        Checks whether a point collides with any obstacle.

        A collision occurs when the distance from the point to an obstacle's
        center is less than or equal to the obstacle's radius.

        Args:
            point: Coordinates (x, y) of the point to test.

        Returns:
            True if the point is in collision, False otherwise.
        """
        for (ox, oy, radius) in self.obstacles:
            dist_to_center = np.sqrt((point[0] - ox) ** 2 + (point[1] - oy) ** 2)
            if dist_to_center <= radius:
                return True
        return False

    # ------------------------------------------------------------------
    # Random obstacle generation
    # ------------------------------------------------------------------

    def generate_obstacles(
        self,
        n: int = 8,
        min_radius: float = 15.0,
        max_radius: float = 35.0,
        safety_margin: float = 60.0,
    ) -> None:
        """
        Generates n random circular obstacles on the terrain.

        Obstacles are placed randomly but cannot be too close to the start
        or target positions (protected zone defined by safety_margin).

        Args:
            n: Number of obstacles to generate.
            min_radius: Minimum obstacle radius (in units).
            max_radius: Maximum obstacle radius (in units).
            safety_margin: Minimum distance between an obstacle and the
                           start / target position.
        """
        self.obstacles = []
        max_attempts = n * 20  # Safety limit to avoid infinite loops
        attempts = 0

        while len(self.obstacles) < n and attempts < max_attempts:
            attempts += 1

            # Randomly draw obstacle parameters
            radius = np.random.uniform(min_radius, max_radius)
            x = np.random.uniform(radius, self.TERRAIN_WIDTH  - radius)
            y = np.random.uniform(radius, self.TERRAIN_HEIGHT - radius)

            candidate: Obstacle = (x, y, radius)

            # Check distance to start
            dist_to_start = self._distance((x, y), self.start_pos)
            if dist_to_start < safety_margin + radius:
                continue  # Too close to start

            # Check distance to target
            dist_to_target = self._distance((x, y), self.target_pos)
            if dist_to_target < safety_margin + radius:
                continue  # Too close to target

            # Check overlap with already placed obstacles
            overlap = False
            for (ox, oy, or_) in self.obstacles:
                if self._distance((x, y), (ox, oy)) < radius + or_ + 10:
                    overlap = True
                    break

            if not overlap:
                self.obstacles.append(candidate)

    # ------------------------------------------------------------------
    # Private utility methods
    # ------------------------------------------------------------------

    @staticmethod
    def _distance(p1: Point, p2: Point) -> float:
        """
        Computes the Euclidean distance between two points.

        Args:
            p1: First point (x, y).
            p2: Second point (x, y).

        Returns:
            Euclidean distance (float, always positive).
        """
        return float(np.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2))

    @staticmethod
    def _path_length(trajectory: List[Point]) -> float:
        """
        Computes the total length of a trajectory.

        Args:
            trajectory: Ordered list of points forming the trajectory.

        Returns:
            Total trajectory length (float).
        """
        length = 0.0
        for i in range(1, len(trajectory)):
            length += np.sqrt(
                (trajectory[i][0] - trajectory[i - 1][0]) ** 2
                + (trajectory[i][1] - trajectory[i - 1][1]) ** 2
            )
        return length

    def _out_of_bounds(self, point: Point) -> bool:
        """
        Checks whether a point is outside the terrain boundaries.

        Args:
            point: Coordinates (x, y) of the point to test.

        Returns:
            True if the point is out of bounds, False otherwise.
        """
        x, y = point
        return (
            x < 0
            or x > self.TERRAIN_WIDTH
            or y < 0
            or y > self.TERRAIN_HEIGHT
        )

    def get_terrain_info(self) -> dict:
        """
        Returns a summary of the simulation terrain parameters.

        Returns:
            Dictionary containing the main simulation parameters.
        """
        return {
            "start_pos":        self.start_pos,
            "target_pos":       self.target_pos,
            "n_obstacles":      len(self.obstacles),
            "straight_dist":    self._ref_distance,
            "terrain_width":    self.TERRAIN_WIDTH,
            "terrain_height":   self.TERRAIN_HEIGHT,
        }
