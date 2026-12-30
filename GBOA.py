import numpy as np
import time


# Boundary Control
def boundary_check(position, lb, ub):
    return np.clip(position, lb, ub)


# GBOA Algorithm
def GBOA(population, func, lb, ub, max_iter):

    start_time = time.time()

    pop_size, dim = population.shape
    lb = np.array(lb)
    ub = np.array(ub)

    # Initial fitness
    fitness = np.array([func(ind) for ind in population])
    best_idx = np.argmin(fitness)
    best_position = population[best_idx].copy()
    best_value = fitness[best_idx]

    convergence_curve = np.zeros(max_iter)

    # Main Loop
    for iteration in range(max_iter):

        alpha = 2 * (1 - iteration / max_iter)   # Neck contraction
        beta = np.random.rand()                 # Colony weight

        for i in range(pop_size):

            r = np.random.rand()

            #  Larval Drift (Exploration)
            if r < 0.33:
                new_position = population[i] + np.random.uniform(-1, 1, dim) * (ub - lb)

            # Flexible Neck Search (Exploitation)
            elif r < 0.66:
                new_position = population[i] + alpha * (best_position - population[i])

            # 3️ Colony Attachment (Cooperation)
            else:
                new_position = beta * population[i] + (1 - beta) * best_position

            # Boundary control
            new_position = boundary_check(new_position, lb, ub)

            # Evaluate
            new_fitness = func(new_position)

            # Greedy selection
            if new_fitness < fitness[i]:
                population[i] = new_position
                fitness[i] = new_fitness

                # Update global best
                if new_fitness < best_value:
                    best_value = new_fitness
                    best_position = new_position.copy()

        convergence_curve[iteration] = best_value

    execution_time = time.time() - start_time

    return best_value, convergence_curve, best_position, execution_time
