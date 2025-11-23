import numpy as np

# sphere function
def sphere(x):
    return np.sum(x**2)

# Schwefel's problem 2.22
def schwefel_2_22(x):
    return np.sum(np.abs(x)) + np.prod(np.abs(x))

# Schwefel's problem 1.2
def schwefel_1_2( x):
    dim = len(x)
    total = 0
    for i in range(dim):
        inner_sum = np.sum(x[:i+1])
        total += inner_sum**2
    return total

# Schwefel's problem 2.21
def schwefel_2_21(x):
    return np.max(np.abs(x))

# Generalized Rosenbrock's Function
def rosenbrock(x):
    sum_val = 0
    for i in range(len(x) - 1):
        sum_val += 100 * (x[i+1] - x[i]**2)**2 + (x[i] - 1)**2
    return sum_val

# Step function
def step(x):
    return np.sum(np.floor(x + 0.5)**2)

# Quartic Function
def quartic(x):
    dim = len(x)
    indices = np.arange(1, dim + 1)
    return np.sum(indices * (x**4)) + np.random.random()

# Generalized Rastrigin's Function
def rastrigin(x):
    return np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10)

# Ackley's Function
def ackley(x):
    dim = len(x)
    sum_sq = np.sum(x**2)
    sum_cos = np.sum(np.cos(2 * np.pi * x))

    term1 = -20 * np.exp(-0.2 * np.sqrt(sum_sq / dim))
    term2 = -np.exp(sum_cos / dim)

    return term1 + term2 + 20 + np.e

# Generalized Penalized Function
def penalized(x):
    dim = len(x)

    y = 1 + (x + 1) / 4

    term1 = 10 * np.sin(np.pi * y[0])**2
    term2 = np.sum((y[:-1] - 1)**2 * (1 + 10 * np.sin(np.pi * y[1:])**2))
    term3 = (y[-1] - 1)**2

    main_term = (np.pi / dim) * (term1 + term2 + term3)

    a = 10
    k = 100
    m = 4

    penalty_sum = 0
    for val in x:
        if val > a:
            penalty_sum += k * (val - a)**m
        elif val < -a:
            penalty_sum += k * (-val - a)**m

    return main_term + penalty_sum