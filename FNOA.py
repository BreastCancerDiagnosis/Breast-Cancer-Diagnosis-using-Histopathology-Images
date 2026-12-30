import numpy as np
import time


# Radius Update (Dynamic Shrinking)
def update_radius(iteration, max_iter):
    return 0.5 * (1 - abs((2 * iteration / max_iter) - 1))


# Far Exploration (Valley Generation)
def create_valleys(center, radius, dim, num_valleys=8):
    points = []
    for m in range(1, (dim // 2) + 1):
        for k in range(num_valleys):
            angle = 2 * np.pi * k / num_valleys
            new_point = center.copy()
            new_point[2 * m - 2] += radius * np.cos(angle)
            new_point[2 * m - 1] += radius * np.sin(angle)
            points.append(new_point)
    return np.array(points)


# Near Exploitation (Quarter Random Search)
def create_quarter_points(center, radius, dim):
    points = []
    for a in np.linspace(0, 1, 4):
        new_point = center + radius * np.random.uniform(-1, 1, dim) * (1 - a)
        points.append(new_point)
    return np.array(points)


# Flow Movement Toward Best
def flow_step(point, center):
    flow_speed = 0.033 * np.random.uniform(0, 1)
    direction = np.sign(center - point)
    return point + direction * flow_speed


# Boundary Control
def boundary_check(position, lb, ub):
    return np.clip(position, lb, ub)


# Far and Near Optimization Algorithm (FNOA)
def FNOA(population, func, lb, ub, max_iter):

    start_time = time.time()

    pop_size, dim = population.shape
    lb = np.array(lb)
    ub = np.array(ub)

    # Initial fitness
    fitness = np.array([func(ind) for ind in population])
    best_idx = np.argmin(fitness)

    center = population[best_idx].copy()
    best_value = fitness[best_idx]
    best_position = center.copy()

    Convergence_curve = np.zeros(max_iter)

    # Main Loop
    for iteration in range(max_iter):

        radius = update_radius(iteration + 1, max_iter)

        # -------- FAR SEARCH --------
        far_points = create_valleys(center, radius, dim)

        # -------- NEAR SEARCH --------
        near_points = create_quarter_points(center, radius, dim)

        candidate_points = np.vstack((far_points, near_points))

        # Boundary Control
        candidate_points = boundary_check(candidate_points, lb, ub)

        # Evaluate candidates
        candidate_fitness = np.array([func(ind) for ind in candidate_points])

        # Select best 4
        sorted_idx = np.argsort(candidate_fitness)
        best_candidates = candidate_points[sorted_idx[:4]]

        # -------- Flow Refinement --------
        for i in range(len(best_candidates)):
            new_point = flow_step(best_candidates[i], center)
            new_point = boundary_check(new_point, lb, ub)

            new_value = func(new_point)

            if new_value < func(best_candidates[i]):
                best_candidates[i] = new_point

        # Update center
        center = best_candidates[0]
        center_value = func(center)

        if center_value < best_value:
            best_value = center_value
            best_position = center.copy()

        Convergence_curve[iteration] = best_value

    execution_time = time.time() - start_time

    return best_value, Convergence_curve, best_position, execution_time
