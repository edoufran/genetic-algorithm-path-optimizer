"""
Genetic algorithm module for path optimization.

This module implements a genetic algorithm that evolves a population
of individuals (trajectories) toward increasingly better solutions,
based on a fitness score provided externally.
"""

import numpy as np
from typing import List, Tuple


class GeneticAlgorithm:
    """
    Genetic algorithm implementation for trajectory optimization.

    Each individual in the population is a sequence of genes representing
    directional angle deltas (in radians) applied at each movement step
    of the vehicle.

    Attributes:
        population_size (int): Number of individuals in the population.
        n_genes (int): Number of genes per individual (= number of movement steps).
        mutation_rate (float): Probability of mutating a gene (between 0 and 1).
        crossover_rate (float): Probability of performing crossover (between 0 and 1).
        population (np.ndarray): 2D array holding the current population.
    """

    def __init__(
        self,
        population_size: int = 50,
        n_genes: int = 60,
        mutation_rate: float = 0.05,
        crossover_rate: float = 0.8,
    ) -> None:
        """
        Initializes the genetic algorithm parameters.

        Args:
            population_size: Number of individuals in the population.
            n_genes: Chromosome length (number of movement steps).
            mutation_rate: Per-gene probability of undergoing mutation.
            crossover_rate: Probability that crossover occurs between two parents.
        """
        self.population_size = population_size
        self.n_genes = n_genes
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate

        # Initialize the population on startup
        self.population: np.ndarray = self.initialize_population()

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def initialize_population(self) -> np.ndarray:
        """
        Creates a random initial population.

        Each gene is an angle delta in radians drawn uniformly from [-π, π],
        allowing the vehicle to freely change direction at each step.

        Returns:
            NumPy array of shape (population_size, n_genes).
        """
        # Each gene represents an angle change in radians
        population = np.random.uniform(
            low=-np.pi,
            high=np.pi,
            size=(self.population_size, self.n_genes),
        )
        return population

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def tournament_selection(
        self, fitness_scores: np.ndarray, k: int = 3
    ) -> np.ndarray:
        """
        Selects an individual via tournament selection.

        k individuals are randomly sampled from the population, and the one
        with the highest fitness score is returned.

        Args:
            fitness_scores: 1D array of fitness scores for the current population.
            k: Tournament size (number of randomly sampled candidates).

        Returns:
            The winning chromosome as a 1D array.
        """
        # Random selection of k candidate indices without replacement
        candidate_indices = np.random.choice(
            self.population_size,
            size=min(k, self.population_size),
            replace=False,
        )

        # Retrieve scores for the candidates
        candidate_scores = fitness_scores[candidate_indices]

        # Local index of the best candidate (highest fitness)
        local_best_idx = np.argmax(candidate_scores)

        # Return the corresponding individual
        global_best_idx = candidate_indices[local_best_idx]
        return self.population[global_best_idx].copy()

    # ------------------------------------------------------------------
    # Crossover
    # ------------------------------------------------------------------

    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Performs single-point crossover between two parents.

        A random cut point is chosen. Genes before the cut come from the
        first parent, genes after come from the second (and vice versa for
        child 2). If the crossover rate is not met, parents are returned as-is.

        Args:
            parent1: Chromosome of the first parent (1D array).
            parent2: Chromosome of the second parent (1D array).

        Returns:
            Tuple (child1, child2) produced by the crossover.
        """
        child1 = parent1.copy()
        child2 = parent2.copy()

        # Decide whether crossover occurs based on the configured rate
        if np.random.random() < self.crossover_rate:
            # Random cut point (at least 1, at most n_genes-1)
            cut_point = np.random.randint(1, self.n_genes)

            # Swap gene segments after the cut point
            child1[cut_point:] = parent2[cut_point:]
            child2[cut_point:] = parent1[cut_point:]

        return child1, child2

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def mutate(self, individual: np.ndarray) -> np.ndarray:
        """
        Applies random mutation to the genes of an individual.

        For each gene, if a random number falls below the mutation rate,
        the gene is replaced by a new random value in [-π, π]. This helps
        explore new regions of the search space and avoids premature convergence.

        Args:
            individual: Chromosome to mutate (1D array).

        Returns:
            Mutated chromosome (a modified copy of the individual).
        """
        mutated = individual.copy()

        # Boolean mask indicating which genes should mutate
        mutation_mask = np.random.random(self.n_genes) < self.mutation_rate

        # Replace selected genes with new random values
        n_mutations = np.sum(mutation_mask)
        if n_mutations > 0:
            mutated[mutation_mask] = np.random.uniform(
                low=-np.pi,
                high=np.pi,
                size=n_mutations,
            )

        return mutated

    # ------------------------------------------------------------------
    # Generation evolution
    # ------------------------------------------------------------------

    def evolve(self, fitness_scores: np.ndarray) -> np.ndarray:
        """
        Evolves the population by one generation.

        Steps:
            1. Elitism: the best individual is carried over directly.
            2. Reproduction loop: tournament selection, crossover, and
               mutation until the new population is full.
            3. The new population replaces the old one.

        Args:
            fitness_scores: 1D array of fitness scores for the current
                            population (one score per individual).

        Returns:
            The best individual from the current generation (before evolution),
            as a 1D array.
        """
        # --- Identify the best individual (elitism) ---
        best_idx = np.argmax(fitness_scores)
        best_individual = self.population[best_idx].copy()

        # --- Build the new population ---
        new_population: List[np.ndarray] = []

        # Elitism: carry the best individual forward unchanged
        new_population.append(best_individual.copy())

        # Fill the rest of the population via reproduction
        while len(new_population) < self.population_size:
            # Select two parents via tournament
            parent1 = self.tournament_selection(fitness_scores, k=3)
            parent2 = self.tournament_selection(fitness_scores, k=3)

            # Crossover
            child1, child2 = self.crossover(parent1, parent2)

            # Mutation
            child1 = self.mutate(child1)
            child2 = self.mutate(child2)

            # Add offspring to the new population
            new_population.append(child1)
            if len(new_population) < self.population_size:
                new_population.append(child2)

        # --- Replace the current population ---
        self.population = np.array(new_population)

        return best_individual

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_statistics(self, fitness_scores: np.ndarray) -> dict:
        """
        Computes descriptive statistics on the fitness scores.

        Args:
            fitness_scores: 1D array of fitness scores.

        Returns:
            Dictionary containing: best, mean, worst, std_dev.
        """
        return {
            "best":    float(np.max(fitness_scores)),
            "mean":    float(np.mean(fitness_scores)),
            "worst":   float(np.min(fitness_scores)),
            "std_dev": float(np.std(fitness_scores)),
        }
