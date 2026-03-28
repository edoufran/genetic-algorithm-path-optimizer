"""
Real-time visualization module for trajectory optimization.

Provides a simple matplotlib interface to observe how trajectories
evolve over the generations of the genetic algorithm. The window shows:
    - The terrain view with the current trajectories.
    - The fitness evolution curve over generations.
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from typing import List, Optional, Tuple

matplotlib.use("TkAgg") if "TkAgg" in matplotlib.rcsetup.all_backends else None


# Type aliases
Point = Tuple[float, float]
Obstacle = Tuple[float, float, float]


class Visualizer:
    """
    Real-time visualization for trajectory optimization.

    The window has two panels:
        - Left panel:  terrain view (start, target, obstacles, trajectories).
        - Right panel: best fitness curve over generations.

    Attributes:
        terrain_width (float): Terrain width in units.
        terrain_height (float): Terrain height in units.
        fig (plt.Figure): Main matplotlib figure.
        ax_map (plt.Axes): Terrain panel axis.
        ax_fitness (plt.Axes): Fitness curve panel axis.
    """

    def __init__(
        self,
        terrain_width: float = 500.0,
        terrain_height: float = 500.0,
    ) -> None:
        """
        Initializes the visualizer with terrain dimensions.

        Args:
            terrain_width: Terrain width in simulation units.
            terrain_height: Terrain height in simulation units.
        """
        self.terrain_width  = terrain_width
        self.terrain_height = terrain_height

        self.fig: Optional[plt.Figure] = None
        self.ax_map: Optional[plt.Axes] = None
        self.ax_fitness: Optional[plt.Axes] = None

    # ------------------------------------------------------------------
    # Window initialization
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """
        Creates and configures the visualization window with two panels.

        Interactive mode is enabled to allow real-time updates.
        """
        plt.ion()

        self.fig, (self.ax_map, self.ax_fitness) = plt.subplots(
            1, 2,
            figsize=(14, 6),
        )

        # --- Terrain panel setup ---
        self.ax_map.set_xlim(0, self.terrain_width)
        self.ax_map.set_ylim(0, self.terrain_height)
        self.ax_map.set_aspect("equal")
        self.ax_map.set_title("Simulation terrain")
        self.ax_map.set_xlabel("x")
        self.ax_map.set_ylabel("y")

        # --- Fitness panel setup ---
        self.ax_fitness.set_title("Fitness over generations")
        self.ax_fitness.set_xlabel("Generation")
        self.ax_fitness.set_ylabel("Fitness score")

        self.fig.tight_layout(pad=2.0)
        plt.pause(0.1)

    # ------------------------------------------------------------------
    # Display update
    # ------------------------------------------------------------------

    def update(
        self,
        generation: int,
        population: np.ndarray,
        best_individual: np.ndarray,
        fitness_history: List[dict],
        simulation,
    ) -> None:
        """
        Updates both panels of the visualization.

        Called every N generations to refresh the terrain view and the
        fitness curve.

        Args:
            generation: Current generation number.
            population: 2D array of chromosomes for the full population.
            best_individual: Chromosome of the best individual.
            fitness_history: List of fitness stat dicts per generation.
            simulation: Simulation instance used to compute trajectories.
        """
        if self.fig is None:
            self.initialize()

        # --- Compute trajectories to display ---
        # Only show a subset of the population for readability
        n_displayed = min(10, len(population))
        sample_indices = np.random.choice(len(population), n_displayed, replace=False)

        pop_trajectories = [
            simulation.simulate_trajectory(population[i])
            for i in sample_indices
        ]
        best_trajectory = simulation.simulate_trajectory(best_individual)

        # --- Update terrain panel ---
        self.ax_map.clear()
        self.ax_map.set_xlim(0, self.terrain_width)
        self.ax_map.set_ylim(0, self.terrain_height)
        self.ax_map.set_aspect("equal")
        self.ax_map.set_title(f"Simulation terrain — Generation {generation}")
        self.ax_map.set_xlabel("x")
        self.ax_map.set_ylabel("y")

        self.draw_terrain(
            self.ax_map,
            pop_trajectories,
            best_trajectory,
            simulation.obstacles,
            simulation.start_pos,
            simulation.target_pos,
        )

        # --- Update fitness panel ---
        self.ax_fitness.clear()
        self.ax_fitness.set_title("Fitness over generations")
        self.ax_fitness.set_xlabel("Generation")
        self.ax_fitness.set_ylabel("Fitness score")

        self.draw_fitness_curve(self.ax_fitness, fitness_history)

        self.fig.tight_layout(pad=2.0)
        self.fig.canvas.draw()
        plt.pause(0.05)

    # ------------------------------------------------------------------
    # Terrain and trajectory drawing
    # ------------------------------------------------------------------

    def draw_terrain(
        self,
        ax: plt.Axes,
        pop_trajectories: List[List[Point]],
        best_trajectory: List[Point],
        obstacles: List[Obstacle],
        start_pos: Point,
        target_pos: Point,
    ) -> None:
        """
        Draws trajectories, obstacles, start point, and target on an axis.

        Args:
            ax: Matplotlib axis to draw on.
            pop_trajectories: Population trajectories (drawn in light blue).
            best_trajectory: Best individual's trajectory (drawn in red).
            obstacles: List of circular obstacles (x, y, radius).
            start_pos: Start coordinates (x, y).
            target_pos: Target coordinates (x, y).
        """
        # --- Draw obstacles ---
        for (ox, oy, radius) in obstacles:
            circle = plt.Circle((ox, oy), radius, color="tab:orange", alpha=0.5, zorder=2)
            ax.add_patch(circle)

        # --- Draw population trajectories ---
        for trajectory in pop_trajectories:
            if len(trajectory) < 2:
                continue
            xs = [p[0] for p in trajectory]
            ys = [p[1] for p in trajectory]
            ax.plot(xs, ys, color="steelblue", alpha=0.2, linewidth=0.8, zorder=3)

        # --- Draw best trajectory ---
        if len(best_trajectory) >= 2:
            xs_best = [p[0] for p in best_trajectory]
            ys_best = [p[1] for p in best_trajectory]
            ax.plot(xs_best, ys_best, color="red", linewidth=2.0, zorder=5, label="Best trajectory")

            # Draw car icon at the last position of the best trajectory
            current_pos = best_trajectory[-1]
            prev_point  = best_trajectory[-2]
            dx = current_pos[0] - prev_point[0]
            dy = current_pos[1] - prev_point[1]
            car_angle = np.arctan2(dy, dx)
            self.draw_car(ax, position=current_pos, angle_rad=car_angle, size=12, color="red")

        # --- Draw start point ---
        self.draw_car(ax, position=start_pos, angle_rad=np.pi / 4, size=12, color="green")
        ax.text(start_pos[0] + 18, start_pos[1] + 8, "Start", fontsize=9, zorder=9)

        # --- Draw target ---
        ax.plot(target_pos[0], target_pos[1], marker="*", markersize=18,
                color="purple", zorder=7, label="Target")
        ax.text(target_pos[0] + 8, target_pos[1] + 8, "Target", fontsize=9, zorder=9)

        # --- Terrain border ---
        border = patches.Rectangle(
            (0, 0), self.terrain_width, self.terrain_height,
            linewidth=1.5, edgecolor="black", facecolor="none", zorder=1,
        )
        ax.add_patch(border)

        # --- Legend ---
        legend_items = [
            Line2D([0], [0], color="steelblue", linewidth=1.5, alpha=0.6, label="Population"),
            Line2D([0], [0], color="red", linewidth=2.0, label="Best trajectory"),
            patches.Patch(facecolor="green", label="Start"),
            Line2D([0], [0], marker="*", color="w", markerfacecolor="purple", markersize=10, label="Target"),
            patches.Patch(facecolor="tab:orange", alpha=0.5, label="Obstacle"),
        ]
        ax.legend(handles=legend_items, loc="upper left", fontsize=8)

    # ------------------------------------------------------------------
    # Car icon drawing
    # ------------------------------------------------------------------

    def draw_car(
        self,
        ax: plt.Axes,
        position: tuple,
        angle_rad: float,
        size: float = 12,
        color: str = "red",
    ) -> None:
        """
        Draws a small car icon at the given position, rotated to match the heading.

        The icon is built in local coordinates (centered at origin) then
        rotated and translated to the actual position using a 2D rotation matrix.

        Args:
            ax: Matplotlib axis to draw on.
            position: Center coordinates (x, y) of the car.
            angle_rad: Heading angle in radians (0 = pointing right).
            size: Reference size of the car in terrain units.
            color: Car body color.
        """
        x, y = position
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)

        def rot(pts):
            """Apply 2D rotation + translation from local to world coordinates."""
            return [
                (x + px * cos_a - py * sin_a,
                 y + px * sin_a + py * cos_a)
                for px, py in pts
            ]

        w = size * 2.0   # car length
        h = size * 0.9   # car width

        # --- Car body ---
        body_pts = [
            (-w * 0.50,  h * 0.30),
            (-w * 0.50, -h * 0.30),
            (-w * 0.40, -h * 0.50),
            ( w * 0.40, -h * 0.50),
            ( w * 0.50, -h * 0.30),
            ( w * 0.50,  h * 0.30),
            ( w * 0.40,  h * 0.50),
            (-w * 0.40,  h * 0.50),
        ]
        body_poly = patches.Polygon(
            rot(body_pts), closed=True,
            facecolor=color, edgecolor="white", linewidth=1.2, zorder=10,
        )
        ax.add_patch(body_poly)

        # --- Cabin (windshield + roof) ---
        cabin_pts = [
            (-w * 0.05, -h * 0.28),
            ( w * 0.28, -h * 0.28),
            ( w * 0.35,  h * 0.00),
            ( w * 0.28,  h * 0.28),
            (-w * 0.05,  h * 0.28),
            (-w * 0.10,  h * 0.00),
        ]
        cabin_poly = patches.Polygon(
            rot(cabin_pts), closed=True,
            facecolor="#aaddff", edgecolor="white", linewidth=0.8, alpha=0.85, zorder=11,
        )
        ax.add_patch(cabin_poly)

        # --- Four wheels ---
        wheel_r = size * 0.22
        wheel_offsets = [
            (-w * 0.32, -h * 0.50),
            (-w * 0.32,  h * 0.50),
            ( w * 0.30, -h * 0.50),
            ( w * 0.30,  h * 0.50),
        ]
        for px, py in wheel_offsets:
            rx = x + px * cos_a - py * sin_a
            ry = y + px * sin_a + py * cos_a
            ax.add_patch(plt.Circle((rx, ry), wheel_r,       color="#333333", zorder=12))
            ax.add_patch(plt.Circle((rx, ry), wheel_r * 0.5, color="#888888", zorder=13))

        # --- Headlights ---
        for py_h in [-h * 0.30, h * 0.30]:
            rx = x + w * 0.48 * cos_a - py_h * sin_a
            ry = y + w * 0.48 * sin_a + py_h * cos_a
            ax.add_patch(plt.Circle((rx, ry), size * 0.10, color="#ffffaa", zorder=14))

    # ------------------------------------------------------------------
    # Fitness curve drawing
    # ------------------------------------------------------------------

    def draw_fitness_curve(
        self,
        ax: plt.Axes,
        fitness_history: List[dict],
    ) -> None:
        """
        Draws the fitness evolution curve over generations.

        Shows the best fitness and average fitness per recorded generation.

        Args:
            ax: Matplotlib axis to draw on.
            fitness_history: List of dicts with keys 'best' and 'mean'.
        """
        if not fitness_history:
            return

        generations = list(range(1, len(fitness_history) + 1))
        best_vals   = [h["best"] for h in fitness_history]
        mean_vals   = [h["mean"] for h in fitness_history]

        ax.plot(generations, best_vals, color="tab:red", linewidth=2.0, label="Best fitness")
        ax.plot(generations, mean_vals, color="steelblue", linewidth=1.5,
                linestyle="--", label="Average fitness", alpha=0.8)
        ax.legend(fontsize=9, loc="lower right")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    # ------------------------------------------------------------------
    # Final result display
    # ------------------------------------------------------------------

    def show_final_result(
        self,
        best_trajectory: List[Point],
        obstacles: List[Obstacle],
        start_pos: Point,
        target_pos: Point,
        fitness_history: List[dict],
    ) -> None:
        """
        Displays the final result window with the best trajectory found.

        Switches to blocking (non-interactive) mode so the user can
        inspect the result before closing.

        Args:
            best_trajectory: Final trajectory of the best individual.
            obstacles: List of simulation obstacles.
            start_pos: Vehicle start position.
            target_pos: Target position.
            fitness_history: Complete fitness history.
        """
        plt.ioff()

        fig_final, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(14, 6))

        # --- Terrain panel ---
        ax_t.set_xlim(0, self.terrain_width)
        ax_t.set_ylim(0, self.terrain_height)
        ax_t.set_aspect("equal")
        ax_t.set_title("Final result — Best trajectory")
        ax_t.set_xlabel("x")
        ax_t.set_ylabel("y")

        # --- Fitness panel ---
        ax_f.set_title("Complete fitness history")
        ax_f.set_xlabel("Generation")
        ax_f.set_ylabel("Fitness score")

        self.draw_terrain(ax_t, [], best_trajectory, obstacles, start_pos, target_pos)
        self.draw_fitness_curve(ax_f, fitness_history)

        fig_final.suptitle("Trajectory optimization — Genetic Algorithm", fontsize=14, y=1.01)
        fig_final.tight_layout(pad=2.0)
        plt.show()

    def close(self) -> None:
        """Closes all open matplotlib windows."""
        plt.close("all")
