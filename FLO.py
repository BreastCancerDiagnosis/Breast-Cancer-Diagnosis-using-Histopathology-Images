import numpy as np
import time
import math
import matplotlib.pyplot as plt


def levy_flight(beta=1.5, dim=10):
    sigma_u = (math.gamma(1 + beta) * np.sin(np.pi * beta / 2) /
               (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = np.random.randn(dim) * sigma_u
    v = np.random.randn(dim)
    return u / (np.abs(v) ** (1 / beta))


def FLO(pop, fitness_func, VRmin, VRmax, Max_iter):

    N, D = pop.shape
    lb = VRmin[0, :]
    ub = VRmax[0, :]

    # Initial fitness evaluation
    fitness = np.array([fitness_func(ind) for ind in pop])
    best_idx = np.argmin(fitness)
    Best_pos = pop[best_idx].copy()
    Best_fit = fitness[best_idx]

    Curve = np.zeros((Max_iter, 1))
    start_time = time.time()

    for t in range(Max_iter):
        a = 2 - 2 * t / Max_iter
        A = np.exp(-t / Max_iter)
        chaos = 4 * np.random.rand() * (1 - np.random.rand())

        for i in range(N):
            r1, r2, r3, r4 = np.random.rand(4)
            Xi = pop[i].copy()
            if r1 < 0.5:
                X_new = Xi + r2 * (Best_pos - np.abs(Xi))
            else:
                X_new = Xi - r2 * (Best_pos - np.abs(Xi))

            rand_idx = np.random.randint(N)
            X_rand = pop[rand_idx]
            X_new = X_new + a * r2 * (X_rand - X_new)
            if r3 < 0.5:
                X_new = X_new + a * r3 * (Best_pos - X_new) * np.tanh(r3 * t)
            else:
                X_new = X_new - a * r3 * (Best_pos - X_new) * np.cos(2 * np.pi * r3)
            if r4 < 0.33:
                X_new = X_new + A * np.sin(2 * np.pi * r4) * (Best_pos - Xi)
            elif r4 < 0.66:
                X_new = X_new + a * np.cos(2 * np.pi * r4) * (X_rand - Xi)
            else:
                X_new = X_new + chaos * np.sin(r4 * t) * (lb + np.random.rand(D) * (ub - lb))
            acc = Best_pos - Xi
            X_new = X_new + (a * r1 * (acc ** 2)) / (np.abs(acc) + 1e-8)
            if np.random.rand() < 0.2:
                X_new = X_new + 0.01 * levy_flight(1.5, D) * X_new
            if np.random.rand() < 0.3:
                theta = np.random.uniform(-1, 1, D)
                rot = np.cos(theta) * X_new - np.sin(theta) * X_new[::-1]
                X_new = rot
            X_new = np.clip(X_new, lb, ub)

            new_fit = fitness_func(X_new)
            if new_fit < fitness[i]:
                pop[i] = X_new.copy()
                fitness[i] = new_fit
                if new_fit < Best_fit:
                    Best_fit = new_fit
                    Best_pos = X_new.copy()

        Curve[t] = Best_fit

    TimeTaken = time.time() - start_time
    return Curve, Best_fit, Best_pos,TimeTaken

