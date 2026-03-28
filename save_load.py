"""
Module for saving and loading optimized solutions.

Unlike a classical ML model, what is saved here is ONE specific solution
(chromosome) for ONE specific terrain. This module allows:
    - Persisting the best chromosome + terrain configuration
    - Reloading and replaying an existing solution
    - Resuming optimization from an already advanced state (warm start)

Save folder structure:
    saves/
      model_20240115_143022_success/
        chromosome.npy      → numpy array of the best individual (60 genes)
        terrain.json        → obstacles, start, target
        history.json        → fitness stats per generation
        meta.json           → date, score, generation count, success flag
"""

import json
import os
import numpy as np
from datetime import datetime
from typing import List, Tuple


# Type aliases
Point    = Tuple[float, float]
Obstacle = Tuple[float, float, float]  # (x, y, radius)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_model(
    save_dir: str,
    best_individual: np.ndarray,
    obstacles: List[Obstacle],
    start_pos: Point,
    target_pos: Point,
    fitness_history: List[dict],
    final_generation: int,
    best_score: float,
    success: bool,
) -> str:
    """
    Persists the result of an optimization run into a timestamped folder.

    Args:
        save_dir:         Root save folder (created if missing).
        best_individual:  1D numpy array of the best individual's genes.
        obstacles:        List of obstacles (x, y, radius).
        start_pos:        Start coordinates (x, y).
        target_pos:       Target coordinates (x, y).
        fitness_history:  List of dicts {best, mean, worst, std_dev}.
        final_generation: Last generation that was executed.
        best_score:       Best fitness score obtained.
        success:          True if the target was reached.

    Returns:
        Absolute path of the created save folder.
    """
    # Create a unique timestamped folder
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    status      = "success" if success else "failure"
    folder_name = f"model_{timestamp}_{status}"
    save_path   = os.path.join(save_dir, folder_name)
    os.makedirs(save_path, exist_ok=True)

    # 1 — Chromosome (best individual) as a binary numpy file
    np.save(os.path.join(save_path, "chromosome.npy"), best_individual)

    # 2 — Terrain configuration as JSON
    terrain_config = {
        "start_pos": list(start_pos),
        "target_pos": list(target_pos),
        "obstacles": [list(obs) for obs in obstacles],
    }
    with open(os.path.join(save_path, "terrain.json"), "w", encoding="utf-8") as f:
        json.dump(terrain_config, f, indent=2, ensure_ascii=False)

    # 3 — Fitness history as JSON
    with open(os.path.join(save_path, "history.json"), "w", encoding="utf-8") as f:
        json.dump(fitness_history, f, indent=2)

    # 4 — Metadata as JSON
    straight_dist = float(np.sqrt(
        (target_pos[0] - start_pos[0]) ** 2
        + (target_pos[1] - start_pos[1]) ** 2
    ))
    meta = {
        "date":             datetime.now().isoformat(),
        "final_generation": final_generation,
        "best_score":       float(best_score),
        "success":          success,
        "n_obstacles":      len(obstacles),
        "n_genes":          int(len(best_individual)),
        "straight_dist":    straight_dist,
    }
    with open(os.path.join(save_path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return save_path


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_model(path: str) -> dict:
    """
    Loads a previously saved model.

    Args:
        path: Path to the save folder.

    Returns:
        Dictionary containing:
            chromosome  → np.ndarray 1D (genes)
            obstacles   → List[Tuple[float, float, float]]
            start_pos   → Tuple[float, float]
            target_pos  → Tuple[float, float]
            history     → List[dict] of per-generation stats
            meta        → dict of metadata

    Raises:
        FileNotFoundError: If the folder or a required file is missing.
    """
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Save folder not found: {path}")

    # Chromosome
    chrom_path = os.path.join(path, "chromosome.npy")
    if not os.path.exists(chrom_path):
        raise FileNotFoundError(f"chromosome.npy not found in {path}")
    chromosome = np.load(chrom_path)

    # Terrain
    with open(os.path.join(path, "terrain.json"), "r", encoding="utf-8") as f:
        terrain_data = json.load(f)
    obstacles  = [tuple(obs) for obs in terrain_data["obstacles"]]
    start_pos  = tuple(terrain_data["start_pos"])
    target_pos = tuple(terrain_data["target_pos"])

    # Fitness history
    with open(os.path.join(path, "history.json"), "r", encoding="utf-8") as f:
        history = json.load(f)

    # Metadata
    with open(os.path.join(path, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    return {
        "chromosome": chromosome,
        "obstacles":  obstacles,
        "start_pos":  start_pos,
        "target_pos": target_pos,
        "history":    history,
        "meta":       meta,
    }


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def list_saves(save_dir: str) -> List[dict]:
    """
    Lists all available saves, from most recent to oldest.

    Args:
        save_dir: Root save folder.

    Returns:
        List of dicts (path, name + fields from meta.json).
        Empty list if the folder does not exist.
    """
    saves = []
    if not os.path.isdir(save_dir):
        return saves

    for name in sorted(os.listdir(save_dir), reverse=True):
        full_path = os.path.join(save_dir, name)
        meta_path = os.path.join(full_path, "meta.json")
        if os.path.isdir(full_path) and os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            saves.append({"path": full_path, "name": name, **meta})

    return saves


def warm_start_population(
    chromosome: np.ndarray,
    population_size: int,
    diversity_rate: float = 0.12,
) -> np.ndarray:
    """
    Creates an initial population from a loaded chromosome.

    The first individual is an exact copy of the saved chromosome
    (immediate elitism). The others are diversified copies produced by
    mutation, allowing the algorithm to continue without starting from
    scratch while still exploring variants close to the best known solution.

    Args:
        chromosome:       Best saved chromosome.
        population_size:  Number of individuals to generate.
        diversity_rate:   Mutation rate for diversification (3× normal rate).

    Returns:
        Numpy array of shape (population_size × n_genes).
    """
    n_genes    = len(chromosome)
    population = np.empty((population_size, n_genes))

    # Elite: exact copy
    population[0] = chromosome.copy()

    # Rest: diversified copies
    for i in range(1, population_size):
        ind_copy = chromosome.copy()
        mask     = np.random.random(n_genes) < diversity_rate
        ind_copy[mask] = np.random.uniform(-np.pi, np.pi, int(np.sum(mask)))
        population[i]  = ind_copy

    return population
