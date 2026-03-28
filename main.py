"""
Main entry point — Trajectory optimization using a genetic algorithm.

Three modes are available:
─────────────────────────────────────────────────────────────────────────────
 STANDARD MODE       (CONVERGENCE_MODE = False)
   The algorithm runs for exactly N_GENERATIONS generations then stops.

 CONVERGENCE MODE    (CONVERGENCE_MODE = True)
   The algorithm runs until the vehicle reaches the target
   (distance < SUCCESS_THRESHOLD) or MAX_CONVERGENCE_GENS is hit.
   Includes stagnation detection: if fitness does not improve for
   STAGNATION_PATIENCE generations, the mutation rate is automatically
   boosted to encourage more exploration.

 REPLAY MODE         (LOAD_MODEL = "path/to/save")
   Loads an existing save and replays the best trajectory.
   If CONTINUE_FROM_SAVE = True, resumes optimization from the
   saved state (warm start: population initialized from the loaded
   chromosome with diversification mutations).
─────────────────────────────────────────────────────────────────────────────

Usage:
    python main.py

Requirements:
    pip install numpy matplotlib
"""

import os
import time
import numpy as np

from simulation import Simulation
from genetic_algorithm import GeneticAlgorithm
from visualization import Visualizer
from save_load import (
    save_model,
    load_model,
    list_saves,
    warm_start_population,
)


# ===========================================================================
# CONFIGURATION PARAMETERS — edit here to change the behavior
# ===========================================================================

# --- Terrain and simulation ---
START_POS   = (50.0, 50.0)    # Start coordinates (x, y)
TARGET_POS  = (450.0, 450.0)  # Target coordinates (x, y)
N_OBSTACLES = 8               # Number of random obstacles to generate

# --- Genetic algorithm ---
N_GENERATIONS   = 100   # Number of generations in STANDARD mode
POPULATION_SIZE = 50    # Individuals per generation
N_GENES         = 60    # Movement steps per trajectory
MUTATION_RATE   = 0.04  # Per-gene mutation probability (4%)
CROSSOVER_RATE  = 0.80  # Crossover probability (80%)

# --- Convergence mode ---
CONVERGENCE_MODE      = True   # True → run until target is reached
MAX_CONVERGENCE_GENS  = 500    # Safety cap to avoid infinite loops
SUCCESS_THRESHOLD     = 16.0   # Max distance to target = success (2 × step = 16 u)
STAGNATION_PATIENCE   = 60     # Generations without improvement → mutation boost

# --- Save / load ---
SAVE_MODEL         = True    # Automatically save at the end
SAVE_DIR           = "saves" # Root folder for saves
LOAD_MODEL         = None    # None  OR  "saves/model_YYYYMMDD_HHMMSS_success"
CONTINUE_FROM_SAVE = False   # True → warm start from the loaded save

# --- Visualization ---
DISPLAY_FREQ  = 5    # Refresh every N generations
PRINT_STATS   = True # Print statistics to the console
SHOW_FINAL    = True # Show final result window (blocking)

# --- Reproducibility ---
RANDOM_SEED = None  # None = random | integer = reproducible results


# ===========================================================================
# UTILITY FUNCTIONS
# ===========================================================================

def print_banner() -> None:
    """Prints the startup banner with the current configuration."""
    mode_label = "CONVERGENCE" if CONVERGENCE_MODE else "STANDARD"
    gen_label  = (
        f"up to {MAX_CONVERGENCE_GENS} max"
        if CONVERGENCE_MODE
        else str(N_GENERATIONS)
    )
    save_label = f"enabled → {SAVE_DIR}/" if SAVE_MODEL else "disabled"

    print("=" * 65)
    print("  Trajectory Optimization — Genetic Algorithm")
    print("=" * 65)
    print(f"  Mode              : {mode_label}")
    print(f"  Generations       : {gen_label}")
    print(f"  Population        : {POPULATION_SIZE} individuals × {N_GENES} genes")
    print(f"  Mutation rate     : {MUTATION_RATE * 100:.1f} %")
    print(f"  Crossover rate    : {CROSSOVER_RATE * 100:.1f} %")
    print(f"  Obstacles         : {N_OBSTACLES}")
    if CONVERGENCE_MODE:
        print(f"  Success threshold : distance < {SUCCESS_THRESHOLD:.0f} units")
        print(f"  Stagnation limit  : {STAGNATION_PATIENCE} generations")
    print(f"  Save              : {save_label}")
    print("=" * 65)


def print_gen_stats(
    gen: int,
    stats: dict,
    elapsed: float,
    stagnation: int = 0,
) -> None:
    """Prints the statistics of a generation to the console."""
    stag_info = f" | Stag: {stagnation:>3d}" if CONVERGENCE_MODE else ""
    print(
        f"  Gen {gen:>5d} | "
        f"Best: {stats['best']:>8.2f} | "
        f"Avg: {stats['mean']:>8.2f} | "
        f"Worst: {stats['worst']:>8.2f} | "
        f"σ: {stats['std_dev']:>6.2f} | "
        f"{elapsed:.1f}s"
        f"{stag_info}"
    )


def evaluate_population(
    simulation: Simulation,
    population: np.ndarray,
) -> np.ndarray:
    """
    Computes the fitness score of every individual in the population.

    For each chromosome, simulates the corresponding trajectory and
    evaluates its quality (distance to target, collisions, path length).

    Returns:
        1D numpy array of scores (one float per individual).
    """
    fitness_scores = np.zeros(len(population))
    for i, individual in enumerate(population):
        trajectory       = simulation.simulate_trajectory(individual)
        fitness_scores[i] = simulation.compute_fitness(trajectory)
    return fitness_scores


# ===========================================================================
# EVOLUTION LOOP — shared between normal and warm-start modes
# ===========================================================================

def _evolution_loop(
    simulation: Simulation,
    ga: GeneticAlgorithm,
    visualizer: Visualizer,
    initial_history: list = None,
    start_gen: int = 1,
) -> None:
    """
    Runs the main evolution loop.

    Handles both modes (standard and convergence), stagnation detection
    with adaptive mutation, final save, and result display.

    Args:
        simulation:      2D simulation instance.
        ga:              Genetic algorithm with its current population.
        visualizer:      Visualizer already initialized (plt.ion() active).
        initial_history: Fitness history to resume from (warm start).
        start_gen:       Number of the first generation to execute.
    """
    # Resume existing history (warm start) or start fresh
    fitness_history: list = list(initial_history) if initial_history else []

    # Maximum number of generations to run in this session
    session_gens = MAX_CONVERGENCE_GENS if CONVERGENCE_MODE else N_GENERATIONS

    # Global best individual (kept even if the population regresses)
    global_best: np.ndarray  = ga.population[0].copy()
    global_best_score: float = -np.inf

    # Stagnation counter
    stagnation_count: int = 0

    success: bool = False
    gen: int      = start_gen - 1  # incremented at the start of the loop
    start_time    = time.time()

    print(f"\n[4/4] Starting evolution...")
    print("-" * 65)

    # ─── Main loop ────────────────────────────────────────────────────────
    while True:
        gen += 1

        # Check generation limit
        gens_done = gen - start_gen + 1
        if gens_done > session_gens:
            if CONVERGENCE_MODE:
                print(
                    f"\n  [LIMIT] {session_gens} generations reached "
                    f"without success. Stopping."
                )
            break

        # ── 1. Evaluate the population ──────────────────────────────────
        fitness_scores = evaluate_population(simulation, ga.population)
        stats          = ga.get_statistics(fitness_scores)
        fitness_history.append(stats)

        # ── 2. Update global best individual ────────────────────────────
        best_idx = int(np.argmax(fitness_scores))
        if fitness_scores[best_idx] > global_best_score + 1e-6:
            global_best_score = float(fitness_scores[best_idx])
            global_best       = ga.population[best_idx].copy()
            stagnation_count  = 0
        else:
            stagnation_count += 1

        # ── 3. Stagnation detection (convergence mode only) ──────────────
        if CONVERGENCE_MODE and stagnation_count >= STAGNATION_PATIENCE:
            old_rate          = ga.mutation_rate
            ga.mutation_rate  = min(0.30, ga.mutation_rate * 2.0)
            print(
                f"  [STAGNATION gen.{gen}] "
                f"Mutation: {old_rate:.2%} → {ga.mutation_rate:.2%}"
            )
            stagnation_count = 0

        # ── 4. Console output ────────────────────────────────────────────
        last_session_gen = start_gen - 1 + session_gens
        if PRINT_STATS and (
            gen % 10 == 0
            or gen == start_gen
            or (not CONVERGENCE_MODE and gen == last_session_gen)
        ):
            elapsed = time.time() - start_time
            print_gen_stats(gen, stats, elapsed, stagnation_count)

        # ── 5. Visualization update ──────────────────────────────────────
        if gen % DISPLAY_FREQ == 0 or gen == start_gen:
            visualizer.update(
                generation      = gen,
                population      = ga.population,
                best_individual = global_best,
                fitness_history = fitness_history,
                simulation      = simulation,
            )

        # ── 6. Convergence check (convergence mode only) ─────────────────
        if CONVERGENCE_MODE:
            current_traj = simulation.simulate_trajectory(global_best)
            last_pt      = current_traj[-1]
            dist_target  = np.sqrt(
                (last_pt[0] - simulation.target_pos[0]) ** 2
                + (last_pt[1] - simulation.target_pos[1]) ** 2
            )
            if dist_target < SUCCESS_THRESHOLD:
                success = True
                print(
                    f"\n  *** SUCCESS *** Target reached at generation {gen}!"
                    f"  Final distance: {dist_target:.2f} u"
                )
                # Final refresh before showing result
                visualizer.update(
                    generation      = gen,
                    population      = ga.population,
                    best_individual = global_best,
                    fitness_history = fitness_history,
                    simulation      = simulation,
                )
                break

        # ── 7. Evolve the population ─────────────────────────────────────
        ga.evolve(fitness_scores)

    # ─── Final results ────────────────────────────────────────────────────
    total_time = time.time() - start_time
    print("-" * 65)
    print(f"\n  Evolution completed in {total_time:.2f} seconds.")
    print(f"  Generations run     : {gen - start_gen + 1}")
    print(f"  Best fitness score  : {global_best_score:.2f}")
    print(f"  Final mutation rate : {ga.mutation_rate:.2%}")

    best_trajectory = simulation.simulate_trajectory(global_best)
    last_pt         = best_trajectory[-1]
    final_dist      = np.sqrt(
        (last_pt[0] - simulation.target_pos[0]) ** 2
        + (last_pt[1] - simulation.target_pos[1]) ** 2
    )
    n_collisions = sum(
        1 for pt in best_trajectory if simulation.check_collision(pt)
    )
    print(f"  Final distance to target : {final_dist:.2f} units")
    print(f"  Collision points         : {n_collisions}")

    if success or final_dist < Simulation.STEP_LENGTH * 2:
        print("\n  [SUCCESS] Target reached!")
        success = True
    else:
        print(f"\n  [INFO] Target not reached (distance: {final_dist:.1f} u).")
        if not CONVERGENCE_MODE:
            print("         Try setting CONVERGENCE_MODE = True to keep running automatically.")
        else:
            print("         Try increasing MAX_CONVERGENCE_GENS or POPULATION_SIZE.")

    print("=" * 65)

    # ─── Save ─────────────────────────────────────────────────────────────
    if SAVE_MODEL:
        save_path = save_model(
            save_dir         = SAVE_DIR,
            best_individual  = global_best,
            obstacles        = simulation.obstacles,
            start_pos        = simulation.start_pos,
            target_pos       = simulation.target_pos,
            fitness_history  = fitness_history,
            final_generation = gen,
            best_score       = global_best_score,
            success          = success,
        )
        print(f"\n  Model saved: {save_path}")

    # ─── Final display ────────────────────────────────────────────────────
    if SHOW_FINAL:
        print("\n  Displaying final result... (close the window to exit)")
        visualizer.show_final_result(
            best_trajectory = best_trajectory,
            obstacles       = simulation.obstacles,
            start_pos       = simulation.start_pos,
            target_pos      = simulation.target_pos,
            fitness_history = fitness_history,
        )
    else:
        visualizer.close()

    print("\n  Done.")


# ===========================================================================
# REPLAY MODE — replay or continue from a saved state
# ===========================================================================

def replay_model(save_path: str) -> None:
    """
    Loads a save and replays the best trajectory.

    If CONTINUE_FROM_SAVE = True, resumes optimization
    from the saved state (warm start).

    Args:
        save_path: Path to the save folder.
    """
    print(f"\n  Loading: {save_path}")
    model = load_model(save_path)
    meta  = model["meta"]

    print(f"  Date              : {meta['date']}")
    print(f"  Generations       : {meta['final_generation']}")
    print(f"  Best score        : {meta['best_score']:.2f}")
    print(f"  Success           : {'Yes' if meta['success'] else 'No'}")
    print(f"  Obstacles         : {meta['n_obstacles']}")

    # Reconstruct the saved terrain
    simulation = Simulation(
        start_pos  = model["start_pos"],
        target_pos = model["target_pos"],
        obstacles  = model["obstacles"],
    )

    visualizer = Visualizer(
        terrain_width  = Simulation.TERRAIN_WIDTH,
        terrain_height = Simulation.TERRAIN_HEIGHT,
    )

    if not CONTINUE_FROM_SAVE:
        # ── Simple replay: show the saved trajectory ─────────────────────
        best_traj = simulation.simulate_trajectory(model["chromosome"])
        visualizer.show_final_result(
            best_trajectory = best_traj,
            obstacles       = simulation.obstacles,
            start_pos       = simulation.start_pos,
            target_pos      = simulation.target_pos,
            fitness_history = model["history"],
        )
        return

    # ── Warm start: resume optimization from the saved state ─────────────
    print("\n  [WARM START] Resuming optimization from saved state...")
    print(f"  Population of {POPULATION_SIZE} individuals initialized from the loaded chromosome.")

    ga = GeneticAlgorithm(
        population_size = POPULATION_SIZE,
        n_genes         = len(model["chromosome"]),
        mutation_rate   = MUTATION_RATE,
        crossover_rate  = CROSSOVER_RATE,
    )
    # Replace the random population with diversified copies of the best chromosome
    ga.population = warm_start_population(
        chromosome      = model["chromosome"],
        population_size = POPULATION_SIZE,
        diversity_rate  = MUTATION_RATE * 3,
    )

    visualizer.initialize()

    # Resume the loop from the next generation, with the existing history
    _evolution_loop(
        simulation      = simulation,
        ga              = ga,
        visualizer      = visualizer,
        initial_history = model["history"],
        start_gen       = meta["final_generation"] + 1,
    )


# ===========================================================================
# MAIN FUNCTION (standard / convergence mode on a new terrain)
# ===========================================================================

def main() -> None:
    """Orchestrates a new optimization run on a randomly generated terrain."""

    if RANDOM_SEED is not None:
        np.random.seed(RANDOM_SEED)

    print_banner()

    # ── 1. Simulation ────────────────────────────────────────────────────
    print("\n[1/4] Initializing simulation...")
    simulation = Simulation(
        start_pos  = START_POS,
        target_pos = TARGET_POS,
    )
    simulation.generate_obstacles(n=N_OBSTACLES)
    info = simulation.get_terrain_info()
    print(f"      Terrain          : {info['terrain_width']:.0f} × {info['terrain_height']:.0f} u")
    print(f"      Start → Target   : {info['start_pos']} → {info['target_pos']}")
    print(f"      Straight-line    : {info['straight_dist']:.1f} u")
    print(f"      Obstacles        : {info['n_obstacles']}")

    # ── 2. Genetic algorithm ─────────────────────────────────────────────
    print("\n[2/4] Initializing genetic algorithm...")
    ga = GeneticAlgorithm(
        population_size = POPULATION_SIZE,
        n_genes         = N_GENES,
        mutation_rate   = MUTATION_RATE,
        crossover_rate  = CROSSOVER_RATE,
    )
    print(f"      {POPULATION_SIZE} individuals × {N_GENES} genes")

    # ── 3. Visualizer ────────────────────────────────────────────────────
    print("\n[3/4] Initializing visualization...")
    visualizer = Visualizer(
        terrain_width  = Simulation.TERRAIN_WIDTH,
        terrain_height = Simulation.TERRAIN_HEIGHT,
    )
    visualizer.initialize()
    print("      Graphical window opened.")

    # ── 4. Evolution loop ─────────────────────────────────────────────────
    _evolution_loop(
        simulation = simulation,
        ga         = ga,
        visualizer = visualizer,
    )


# ===========================================================================
# ENTRY POINT
# ===========================================================================

if __name__ == "__main__":

    # List available saves at startup
    if os.path.isdir(SAVE_DIR):
        saves = list_saves(SAVE_DIR)
        if saves:
            print(f"\n  Available saves in '{SAVE_DIR}/':")
            for s in saves[:5]:
                ok    = "OK " if s.get("success") else "---"
                score = s.get("best_score", 0)
                gen   = s.get("final_generation", 0)
                print(f"    [{ok}] {s['name']}  (score: {score:.1f}, gen: {gen})")
            if len(saves) > 5:
                print(f"    ... and {len(saves) - 5} more.")
            print(
                "\n  To replay a save:\n"
                "    LOAD_MODEL = 'saves/folder_name'\n"
                "  To resume optimization from a save:\n"
                "    LOAD_MODEL = '...'  +  CONTINUE_FROM_SAVE = True\n"
            )

    # Choose mode
    if LOAD_MODEL:
        replay_model(LOAD_MODEL)
    else:
        main()
