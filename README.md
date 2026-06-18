# Genetic Algorithm Path Optimizer

A Python project for optimizing the trajectory of a 2D vehicle navigating through
a field of circular obstacles, using a genetic algorithm. Real-time visualization
allows observing how trajectories evolve generation by generation.

This project was initially developed as part of a class project and was then enhanced with additional features, improvements, and refinements to extend its functionality and overall quality.

---

## Overview — What problem are we solving?

A vehicle must travel from point A (50, 50) to point B (450, 450) on a 500×500
terrain while avoiding circular obstacles. This is a hard optimization problem:
the search space is enormous (infinitely many possible paths), and brute-force
enumeration is impossible.

The chosen approach is a **genetic algorithm** — an optimization method inspired
by biological evolution (Darwin). The algorithm maintains a population of candidate
trajectories and iteratively improves them through selection, crossover, and mutation.

---

## Project architecture

Four files, four responsibilities:

| File                   | Role                                                     |
|------------------------|----------------------------------------------------------|
| `main.py`              | Orchestrates everything (entry point, evolution loop)    |
| `genetic_algorithm.py` | Evolutionary logic (selection, crossover, mutation)      |
| `simulation.py`        | Vehicle physics + fitness calculation                    |
| `visualization.py`     | Real-time matplotlib display                             |

---

## Installation

**Requirements:** Python 3.8+

```bash
cd genetic-algorithm-path-optimizer
pip install -r requirements.txt
```

---

## Usage

```bash
python main.py
```

The graphical window opens automatically and refreshes every 5 generations.
Statistics (best score, average score, etc.) are printed to the console every
10 generations.

At the end of the run, a final result window displays the best trajectory found
and the complete fitness history.

---

## Configuration

All parameters are grouped at the top of `main.py`:

| Parameter              | Default | Description                                    |
|------------------------|---------|------------------------------------------------|
| `NB_GENERATIONS`       | 100     | Number of generations (standard mode)          |
| `TAILLE_POPULATION`    | 50      | Individuals per generation                     |
| `NB_GENES`             | 60      | Movement steps per trajectory                  |
| `TAUX_MUTATION`        | 0.04    | Per-gene mutation probability (4%)             |
| `TAUX_CROISEMENT`      | 0.80    | Crossover probability (80%)                    |
| `NB_OBSTACLES`         | 8       | Number of obstacles on the terrain             |
| `MODE_CONVERGENCE`     | True    | Run until target is reached (vs fixed gens)    |
| `FREQUENCE_AFFICHAGE`  | 5       | Visualization refresh every N generations      |
| `GRAINE_ALEATOIRE`     | None    | NumPy seed (None = non-reproducible)           |

---

## Algorithm explained

### Individual encoding (chromosome)

Each individual is a NumPy array of `NB_GENES = 60` real values:

```
individual = [δ₁, δ₂, δ₃, ..., δ₆₀]
```

Each gene `δᵢ` is an **angle delta** (directional change in radians) applied
to the vehicle's current heading at step `i`. The vehicle then advances by a
fixed step length (`LONGUEUR_PAS = 8` units).

Angle deltas are used instead of direct coordinates because they naturally
model a real vehicle with continuous kinematics (the heading evolves smoothly),
and the clipping to ±45° per step simulates a realistic turning constraint.

### Initial population

```python
population = np.random.uniform(-π, π, shape=(50, 60))
```

50 individuals are generated randomly — 50 completely random trajectories.
None will be good at first, but they form the starting diversity pool.

### Tournament selection (k = 3)

To pick a parent:
1. Randomly draw 3 individuals from the population.
2. Keep the one with the highest fitness.

Tournament selection is preferred over roulette-wheel selection because it
preserves more genetic diversity: it does not over-favor the best individuals
as aggressively, which reduces the risk of premature convergence.

### Single-point crossover (rate = 80%)

```
Parent1 : [A₁ A₂ A₃ | B₄ B₅ B₆]
Parent2 : [C₁ C₂ C₃ | D₄ D₅ D₆]
                   ↑ random cut point

Child1  : [A₁ A₂ A₃ | D₄ D₅ D₆]   ← start of P1 + end of P2
Child2  : [C₁ C₂ C₃ | B₄ B₅ B₆]   ← start of P2 + end of P1
```

The intuition: if Parent 1 navigates the first part of the path well (avoids
early obstacles) and Parent 2 finishes well (reaches the target), the child
inherits both good behaviors.

### Mutation (rate = 4% per gene)

```python
mask = np.random.random(60) < 0.04   # ~2–3 genes mutate on average
individual[mask] = np.random.uniform(-π, π, nb_mutations)
```

Mutation introduces new genetic material that was not present in the current
population. Without it, the algorithm converges too quickly toward a local
optimum and gets stuck. The 4% rate balances exploration (trying new paths)
against exploitation (refining known good paths).

### Elitism

```python
new_population.append(best_individual.copy())  # guaranteed first slot
```

The best individual from each generation is copied directly into the next one
without crossover or mutation. This guarantees that the best fitness score
never decreases between generations.

### Stagnation detection (convergence mode)

If the best fitness does not improve for `PATIENCE_STAGNATION = 60`
consecutive generations, the mutation rate is automatically doubled (up to
a maximum of 30%). This "mutation boost" encourages the algorithm to escape
local optima by exploring a wider region of the search space.

---

## Fitness function

The fitness of a trajectory combines several objectives into a single scalar:

```
fitness = score_distance − penalty_collision − penalty_out_of_bounds − penalty_length
```

| Component              | Formula                              | Role                                      |
|------------------------|--------------------------------------|-------------------------------------------|
| `score_distance`       | `dist_ref − dist_final`              | Rewards proximity to the target           |
| Target reached bonus   | `+2 × dist_ref`                      | Strong reward for reaching the target     |
| Collision penalty      | `−500 × nb_collision_points`         | Discourages passing through obstacles     |
| Out-of-bounds penalty  | `−300 × nb_out_of_bounds_points`     | Discourages leaving the terrain           |
| Length penalty         | `−0.5 × excess_length`               | Slightly penalizes unnecessarily long paths |

A single composite fitness is necessary because the objectives are contradictory:
reaching the target quickly versus avoiding obstacles. Without the collision
penalty, the vehicle would simply drive straight through obstacles.

---

## Vehicle simulation

At each step, the vehicle's state is updated as follows:

```python
angle_current += clip(delta_angle, -π/4, +π/4)   # max 45° turn per step
x += 8 * cos(angle_current)
y += 8 * sin(angle_current)
```

Key design choices:
- The **initial heading** points toward the target (`arctan2`) to help early
  generations find a roughly correct direction quickly.
- The **±45° clip** prevents abrupt turns, simulating realistic vehicle kinematics.
- **Early stopping**: if the vehicle gets within one step of the target, the
  simulation stops and the target point is appended — this saves computation
  and ensures the fitness bonus is awarded correctly.

---

## Save / Load system

Optimized solutions can be saved and reloaded:

```python
# In main.py
SAUVEGARDER_MODELE = True        # save automatically at the end
CHARGER_MODELE = "saves/..."     # replay a previous result
CONTINUER_DEPUIS_SAUVEGARDE = True  # warm-start from a saved solution
```

Each save is stored in a timestamped subfolder:

```
saves/
  modele_20240115_143022_succes/
    chromosome.npy      # best individual's genes (numpy binary)
    terrain.json        # obstacles, start, target positions
    historique.json     # fitness stats per generation
    meta.json           # date, score, generation count, success flag
```

**Warm start**: when resuming from a save, the population is initialized with
diversified copies of the saved chromosome (the elite copy + mutations at 3×
the normal rate). This avoids starting from scratch while still exploring
variants near the best known solution.

---

## Real-time visualization

The display window has two panels updated every `FREQUENCE_AFFICHAGE` generations:

- **Left panel**: terrain view showing a sample of population trajectories
  (light blue, semi-transparent) and the current best trajectory (red), with
  an animated car icon at its final position.
- **Right panel**: best fitness and average fitness curves over generations.

The car icon is drawn using 2D rotation matrices applied to a set of local
polygon coordinates (body, cabin, wheels, headlights).

---

## Example console output

```
=================================================================
  Trajectory Optimization — Genetic Algorithm
=================================================================
  Mode              : CONVERGENCE
  Generations       : up to 500 max
  Population        : 50 individuals × 60 genes
  Mutation rate     : 4.0 %
  Crossover rate    : 80.0 %
  Obstacles         : 8
  Success threshold : distance < 16 units
  Stagnation limit  : 60 generations
=================================================================

[1/4] Initializing simulation...
      Terrain        : 500 × 500 u
      Start → Target : (50.0, 50.0) → (450.0, 450.0)
      Straight-line  : 565.7 u
      Obstacles      : 8

[2/4] Initializing genetic algorithm...
[3/4] Initializing visualization...
[4/4] Starting evolution...
-----------------------------------------------------------------
  Gen     1 | Best:   312.45 | Avg:   198.12 | ...
  Gen    10 | Best:   421.80 | Avg:   350.67 | ...
  Gen    60 | Best:   510.33 | Avg:   470.21 | ...
  *** SUCCESS *** Target reached at generation 87!
-----------------------------------------------------------------
  [SUCCESS] Target reached!
=================================================================
```

---

## Optimization tips

- Increase `NB_GENERATIONS` (200–500) for more complex terrains.
- Increase `TAILLE_POPULATION` (100+) for better genetic diversity.
- Lower `TAUX_MUTATION` (0.01–0.02) to favor exploitation over exploration.
- Increase `NB_GENES` if the terrain is large or has many obstacles.
- Set `GRAINE_ALEATOIRE` to an integer to reproduce a specific run exactly.

---

## Dependencies

| Library      | Usage                                      |
|--------------|--------------------------------------------|
| `numpy`      | Vectorized computation, random generation  |
| `matplotlib` | Real-time visualization, plots             |
