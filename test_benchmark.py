from garwoa import garwoa
import numpy as np
from benchmark import (
    sphere,
    schwefel_2_22,
    schwefel_1_2,
    schwefel_2_21,
    rosenbrock,
    step,
    quartic,
    rastrigin,
    ackley,
    penalized
)

times = 50
list_val = []
optimizer = garwoa(
    sphere,
    dim=30,
    lb=-100,
    ub=100,
    pop_size=100,
    max_iter_ga=500,
    max_iter_rwoa=500
)

for _ in range(times):
    best_score, best_pos = optimizer.run()
    list_val.append(best_score)

mean_val = np.mean(list_val)
std_val = np.std(list_val)
min_val = np.min(list_val)
max_val = np.max(list_val)

print(f"Mean value: {mean_val:.4e}")
print(f"Standard deviation: {std_val:.4e}")
print(f"Minimum value: {min_val:.4e}")
print(f"Maximum value: {max_val:.4e}")